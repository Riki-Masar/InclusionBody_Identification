import os
import json
import math
import shutil
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm
from PIL import Image

import cv2
from ultralytics import YOLO


# =====================================================================
# CONFIG (EDIT THESE)
# =====================================================================

# Root folder that contains the date folders (9.1.25, 9.2.25, etc.)
BASE_CONFOCAL = Path(r"D:\LAB\IB_Project\Images for IB training")

# Date subfolders you want to use for training (MUST match folder names)
DATE_FOLDERS = [
    "9.1.25",
    "9.2.25",
    "11.2.25",
    "11.3.25",
    "24.4.25",
]

# Where to build the YOLO dataset (will be deleted & recreated)
DATASET_ROOT = Path(r"D:\LAB\IB_Project\agg_yolo_multi_v1")

# Where to save analysis results (CSVs + annotated predictions)
ANALYSIS_OUT_DIR = Path(r"D:\LAB\IB_Project\agg_analysis_outputs")

# Train/Val split for annotated images (GLOBAL, across all dates)
VAL_FRACTION = 0.25
RANDOM_SEED = 42

# Segmentation label sanity
MIN_POLY_VERTS = 3
ELLIPSE_N = 32
CIRCLE_N = 32

# Optional sanity check: expected total number of annotated IB images
EXPECTED_ANNOTATED = None  # e.g. 52

# Pixel size (microns per pixel) – used only to convert areas to µm²
PIXEL_SIZE_UM = 1.0

# Device for YOLO: "cpu" or "0" for first GPU
DEVICE = "cpu"

# How to extract frame number from filename (digits at end of stem)
FRAME_NUMBER_PATTERN = re.compile(r"(\d+)$")

# Allowed image extensions
IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


# =====================================================================
# HELPERS: SHAPES & LABELS
# =====================================================================

def circle_to_polygon(cx, cy, r, n=CIRCLE_N):
    return [(cx + r * math.cos(2 * math.pi * i / n),
             cy + r * math.sin(2 * math.pi * i / n)) for i in range(n)]


def ellipse_to_polygon(cx, cy, rx, ry, n=ELLIPSE_N):
    return [(cx + rx * math.cos(2 * math.pi * i / n),
             cy + ry * math.sin(2 * math.pi * i / n)) for i in range(n)]


def normalize_points(points, w, h):
    out = []
    for x, y in points:
        xn = max(0, min(1, x / w))
        yn = max(0, min(1, y / h))
        out.append((xn, yn))
    return out


def parse_via_shape(shape_json):
    """Return list-of-(x,y) in pixel coords for supported shapes, or None."""
    try:
        shape = json.loads(str(shape_json))
    except Exception:
        return None

    name = str(shape.get("name", "")).lower().strip()
    if name == "polygon":
        xs = shape.get("all_points_x", [])
        ys = shape.get("all_points_y", [])
        if isinstance(xs, list) and isinstance(ys, list) and len(xs) >= 3 and len(xs) == len(ys):
            return list(zip(xs, ys))
        return None

    if name == "circle":
        try:
            cx = float(shape.get("cx"))
            cy = float(shape.get("cy"))
            r = float(shape.get("r"))
            if r > 0:
                return circle_to_polygon(cx, cy, r)
        except Exception:
            return None

    if name == "ellipse":
        try:
            cx = float(shape.get("cx"))
            cy = float(shape.get("cy"))
            rx = float(shape.get("rx"))
            ry = float(shape.get("ry"))
            if rx > 0 and ry > 0:
                return ellipse_to_polygon(cx, cy, rx, ry)
        except Exception:
            return None

    return None


def write_yolo_label(out_txt, polygons_norm):
    """
    Write YOLOv8 polygon-seg label txt (class 0 = aggregate).
    polygons_norm: list of lists of (x_norm, y_norm)
    """
    os.makedirs(Path(out_txt).parent, exist_ok=True)
    lines = []
    for pts in polygons_norm:
        if len(pts) < MIN_POLY_VERTS:
            continue
        flat = " ".join(f"{x:.6f} {y:.6f}" for x, y in pts)
        lines.append(f"0 {flat}")
    with open(out_txt, "w") as f:
        f.write("\n".join(lines))
    return len(lines)


# =====================================================================
# HELPERS: CHANNEL NAME LOGIC
# =====================================================================

def split_base_and_channel(stem: str):
    """
    Take a filename stem like:
      'Image0001_01.oib_IB'       -> ('Image0001_01.oib', 'IB')
      'Image0001_01.oib_b_IB'     -> ('Image0001_01.oib_b', 'IB')
      'Image0001_01.oib_b_nuc'    -> ('Image0001_01.oib_b', 'nuc')
    so we just treat the LAST underscore-part as the channel.
    """
    parts = stem.split("_")
    if len(parts) < 2:
        return stem, ""
    last = parts[-1]
    last_lower = last.lower()
    if last_lower in {"ib", "nuc", "bright", "vm"}:
        base = "_".join(parts[:-1])
        return base, last
    # if we don't recognise it, just treat whole as base
    return stem, ""


def find_ib_image_path(date_root: Path, ib_filename: str) -> Path:
    """
    Try to locate the IB training image for this filename.
    Priority: 'IB training' subfolder, then directly under jpeg saved.
    """
    ib_train_dir = date_root / "IB training"
    cand1 = ib_train_dir / ib_filename
    cand2 = date_root / ib_filename
    if cand1.exists():
        return cand1
    if cand2.exists():
        return cand2
    raise FileNotFoundError(f"IB image not found for filename '{ib_filename}' in {date_root}")


def load_channel(path: Path | None, target_size=None):
    """
    Load one channel as float32 [0..1]. If target_size=(W,H) is given,
    resize to match that.
    """
    if path is None or not path.exists():
        return None
    img = Image.open(path).convert("L")
    if target_size is not None and img.size != target_size:
        img = img.resize(target_size, resample=Image.BILINEAR)
    arr = np.array(img, dtype=np.float32)
    if arr.max() > 0:
        arr = arr / arr.max()
    return arr


def make_composite_image(ib_filename: str, date_root: Path, out_path: Path):
    """
    Build a 3-channel RGB composite for one frame, using ALL channels
    from the 'jpeg saved' folder for that date.

    Channel mapping:
      G = IB
      R = nuclei (if exists) else IB
      B = vm (if exists) else bright (if exists) else IB
    """
    # 1) Find IB image (training copy preferred).
    ib_path = find_ib_image_path(date_root, ib_filename)

    ib_img_pil = Image.open(ib_path).convert("L")
    W, H = ib_img_pil.size
    ib_arr = np.array(ib_img_pil, dtype=np.float32)
    if ib_arr.max() > 0:
        ib_arr = ib_arr / ib_arr.max()

    # 2) Infer base name and suffix, then look for other channels in jpeg saved root.
    stem = Path(ib_filename).stem
    suffix = Path(ib_filename).suffix
    base_stem, _ = split_base_and_channel(stem)

    jpeg_root = date_root  # 'jpeg saved'
    nuc_path = jpeg_root / f"{base_stem}_nuc{suffix}"
    bright_path = jpeg_root / f"{base_stem}_bright{suffix}"
    vm_path = jpeg_root / f"{base_stem}_vm{suffix}"

    nuc_arr = load_channel(nuc_path, target_size=(W, H))
    bright_arr = load_channel(bright_path, target_size=(W, H))
    vm_arr = load_channel(vm_path, target_size=(W, H))

    G = ib_arr
    R = nuc_arr if nuc_arr is not None else ib_arr
    B = vm_arr if vm_arr is not None else (bright_arr if bright_arr is not None else ib_arr)

    rgb = np.stack([R, G, B], axis=-1)
    rgb = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(out_path)
    return W, H


# =====================================================================
# BUILD DATASET + TRAIN YOLO
# =====================================================================

def build_dataset_and_train():
    # ----------------- reset dataset root -----------------
    if DATASET_ROOT.exists():
        shutil.rmtree(DATASET_ROOT)

    (DATASET_ROOT / "images" / "train").mkdir(parents=True, exist_ok=True)
    (DATASET_ROOT / "images" / "val").mkdir(parents=True, exist_ok=True)
    (DATASET_ROOT / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (DATASET_ROOT / "labels" / "val").mkdir(parents=True, exist_ok=True)

    # Collect all annotated items across dates
    all_items = []       # list of (date_name, ib_filename)
    grouped_dict = {}    # key: (date_name, ib_filename) -> df_sub

    for date_name in DATE_FOLDERS:
        date_root = BASE_CONFOCAL / date_name / "jpeg saved"
        csv_path = date_root / f"{date_name}_csv.csv"

        print(f"\n=== Processing date folder: {date_name} ===")
        print("  CSV:", csv_path)

        if not csv_path.exists():
            print(f"  ⚠️ CSV not found for {date_name}, skipping.")
            continue

        df = pd.read_csv(csv_path)
        if "filename" not in df.columns or "region_shape_attributes" not in df.columns:
            raise ValueError(f"{csv_path} must contain 'filename' and "
                             f"'region_shape_attributes' columns.")

        grouped = df.groupby("filename")

        annotated_files = []
        for filename, sub in grouped:
            has_any = False
            for _, row in sub.iterrows():
                pts = parse_via_shape(row["region_shape_attributes"])
                if pts is not None and len(pts) >= MIN_POLY_VERTS:
                    has_any = True
                    break
            if has_any:
                annotated_files.append(filename)
                grouped_dict[(date_name, filename)] = sub.copy()

        annotated_files = sorted(set(annotated_files))
        print(f"  Found {len(annotated_files)} annotated IB files in {date_name}.")
        for fn in annotated_files:
            all_items.append((date_name, fn))

    print("\nTotal annotated IB files across all dates:", len(all_items))
    if EXPECTED_ANNOTATED and len(all_items) != EXPECTED_ANNOTATED:
        print(f"⚠️ Expected {EXPECTED_ANNOTATED}, got {len(all_items)}")

    if len(all_items) == 0:
        raise RuntimeError("No annotated files found; check DATE_FOLDERS and CSV paths.")

    # ------------- global train/val split -------------
    random.seed(RANDOM_SEED)
    random.shuffle(all_items)
    n_val = max(1, int(len(all_items) * VAL_FRACTION))
    val_items = set(all_items[:n_val])
    train_items = set(all_items[n_val:])

    print(f"\nTrain items: {len(train_items)},  Val items: {len(val_items)}")

    missing_channels = []
    wrote_train = wrote_val = 0
    train_instances = val_instances = 0

    for split_name, item_set in [("train", train_items), ("val", val_items)]:
        for (date_name, ib_fname) in tqdm(sorted(item_set), desc=f"Preparing {split_name}"):
            date_root = BASE_CONFOCAL / date_name / "jpeg saved"

            global_base = f"{date_name}_{Path(ib_fname).stem}"
            img_out = DATASET_ROOT / "images" / split_name / f"{global_base}.png"

            try:
                W, H = make_composite_image(ib_fname, date_root, img_out)
            except FileNotFoundError as e:
                print("  Missing channel for", date_name, ib_fname, "->", e)
                missing_channels.append((split_name, date_name, ib_fname))
                continue

            df_sub = grouped_dict[(date_name, ib_fname)]
            polys_norm = []
            for _, row in df_sub.iterrows():
                pts = parse_via_shape(row["region_shape_attributes"])
                if pts is None or len(pts) < MIN_POLY_VERTS:
                    continue
                ptsn = normalize_points(pts, W, H)
                polys_norm.append(ptsn)

            label_out = DATASET_ROOT / "labels" / split_name / f"{global_base}.txt"
            n_masks = write_yolo_label(label_out, polys_norm)

            if n_masks == 0:
                img_out.unlink(missing_ok=True)
                label_out.unlink(missing_ok=True)
                continue

            if split_name == "train":
                wrote_train += 1
                train_instances += n_masks
            else:
                wrote_val += 1
                val_instances += n_masks

    print("\n=== Dataset summary (after filtering) ===")
    print(f"Train images: {wrote_train}  | Train masks: {train_instances}")
    print(f"Val images:   {wrote_val}    | Val masks:   {val_instances}")

    if missing_channels:
        print("\n⚠️ Frames skipped because some channels were missing:")
        for split, date_name, ib_fname in missing_channels:
            print(f"  [{split}] {date_name}  {ib_fname}")

    # ------------- write data.yaml -------------
    yaml_text = f"""\
path: {DATASET_ROOT.as_posix()}
train: images/train
val: images/val
names:
  0: aggregate
"""
    data_yaml_path = DATASET_ROOT / "data.yaml"
    with open(data_yaml_path, "w") as f:
        f.write(yaml_text)
    print("\nWrote data.yaml at:", data_yaml_path)

    # ------------- train YOLOv8-seg -------------
    print("\nStarting YOLO training...")
    model = YOLO("yolov8n-seg.pt")  # downloads if not present

    EPOCHS = 200
    PATIENCE = 20
    BATCH = 4
    IMGSZ = 768
    WORKERS = 0
    PROJECT_NAME = "train_multi"

    results = model.train(
        data=str(data_yaml_path),
        imgsz=IMGSZ,
        epochs=EPOCHS,
        patience=PATIENCE,
        batch=BATCH,
        device=DEVICE,
        workers=WORKERS,
        project="runs/segment",
        name=PROJECT_NAME,
        optimizer="auto",
        verbose=True,
        deterministic=True,
        mosaic=0.0,
        mixup=0.0,
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
        close_mosaic=10,
    )

    save_dir = Path(results.save_dir)
    best_weights = save_dir / "weights" / "best.pt"
    print("\n✅ Training finished.")
    print("Run dir:     ", save_dir)
    print("Best weights:", best_weights)

    return best_weights


# =====================================================================
# ANALYSIS: RUN MODEL ON IB CHECKING / VALIDATING FOLDERS
# =====================================================================

def load_image_as_rgb(path: Path):
    """
    Load image and ensure it's RGB.
    If grayscale (e.g. single IB channel), repeat into 3 channels.
    """
    img = Image.open(path)
    if img.mode == "RGB":
        return np.array(img)
    img = img.convert("L")
    arr = np.array(img)
    rgb = np.stack([arr, arr, arr], axis=-1)
    return rgb


def get_frame_number(p: Path, fallback_idx: int) -> int:
    m = FRAME_NUMBER_PATTERN.search(p.stem)
    if m:
        return int(m.group(1))
    return int(fallback_idx)


def collect_test_images():
    """
    Look inside ALL date folders and collect images from:
      - 'jpeg saved/IB checking'
      - 'jpeg saved/IB validating'
    Returns list of (date_name, Path).
    """
    entries = []
    for date_name in DATE_FOLDERS:
        base = BASE_CONFOCAL / date_name / "jpeg saved"
        for sub in ["IB checking", "IB validating"]:
            test_dir = base / sub
            if not test_dir.exists():
                continue
            for p in sorted(test_dir.iterdir()):
                if p.suffix.lower() in IMG_EXTS and p.is_file():
                    entries.append((date_name, p))
    return entries


def analyze_test_folders(best_model_path: Path):
    entries = collect_test_images()
    if not entries:
        print("\n⚠️ No 'IB checking' or 'IB validating' folders found in any date.")
        print("   Skipping analysis step.")
        return

    ANALYSIS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    annot_dir = ANALYSIS_OUT_DIR / "annotated"
    annot_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(best_model_path))

    print(f"\nAnalyzing {len(entries)} IB test images from all dates...")

    frame_rows = []
    aggregate_rows = []

    for idx, (date_name, img_path) in enumerate(entries, start=1):
        rgb = load_image_as_rgb(img_path)
        H, W = rgb.shape[:2]

        pred = model.predict(
            source=rgb,
            imgsz=768,
            conf=0.25,
            iou=0.5,
            save=False,
            verbose=False
        )[0]

        n_aggs = 0
        agg_areas_pix = []
        agg_centroids = []

        if pred.masks is not None:
            masks = pred.masks.data.cpu().numpy()
            for m in masks:
                m_bin = (m > 0.5).astype(np.uint8)
                if m_bin.shape != (H, W):
                    m_bin = cv2.resize(m_bin, (W, H), interpolation=cv2.INTER_NEAREST)

                area_px = int(m_bin.sum())
                if area_px <= 0:
                    continue

                M = cv2.moments(m_bin)
                if M["m00"] > 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                else:
                    cx, cy = -1, -1

                agg_areas_pix.append(area_px)
                agg_centroids.append((cx, cy))

            n_aggs = len(agg_areas_pix)

        if agg_areas_pix:
            areas_um2 = np.array(agg_areas_pix) * (PIXEL_SIZE_UM ** 2)
            mean_area_um2 = float(areas_um2.mean())
            median_area_um2 = float(np.median(areas_um2))
        else:
            mean_area_um2 = 0.0
            median_area_um2 = 0.0

        frame_id = f"{date_name}/{img_path.name}"
        frame_number = get_frame_number(img_path, fallback_idx=idx)

        frame_rows.append({
            "date": date_name,
            "frame_id": frame_id,
            "frame_number": frame_number,
            "n_aggregates": int(n_aggs),
            "mean_area_um2": mean_area_um2,
            "median_area_um2": median_area_um2
        })

        for agg_idx, (area_px, (cx, cy)) in enumerate(zip(agg_areas_pix, agg_centroids), start=1):
            aggregate_rows.append({
                "date": date_name,
                "frame_id": frame_id,
                "frame_number": frame_number,
                "agg_idx": agg_idx,
                "area_px": int(area_px),
                "area_um2": float(area_px * (PIXEL_SIZE_UM ** 2)),
                "cx": cx,
                "cy": cy
            })

        # Annotated image with blue circles
        rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        for (cx, cy) in agg_centroids:
            if cx >= 0 and cy >= 0:
                cv2.circle(rgb_bgr, (cx, cy), 6, (255, 0, 0), -1)
                cv2.circle(rgb_bgr, (cx, cy), 6, (255, 0, 0), 2)

        annotated_rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
        annot_name = f"{date_name}_{img_path.stem}_annotated.png"
        annot_path = annot_dir / annot_name
        Image.fromarray(annotated_rgb).save(annot_path)

        print(f"Processed [{date_name}] {img_path.name}: {n_aggs} aggregates")

    frame_df = pd.DataFrame(frame_rows)
    agg_df = pd.DataFrame(aggregate_rows)

    frame_csv = ANALYSIS_OUT_DIR / "per_frame_summary.csv"
    agg_csv = ANALYSIS_OUT_DIR / "per_aggregate.csv"

    frame_df.to_csv(frame_csv, index=False)
    agg_df.to_csv(agg_csv, index=False)

    print("\n✅ Analysis complete.")
    print("Per-frame summary CSV:", frame_csv)
    print("Per-aggregate CSV:    ", agg_csv)
    print("Annotated images in:  ", annot_dir)
# =====================================================================
# WRAPPER: RUN ANALYSIS WITH CUSTOM CONFIG
# =====================================================================

def run_aggregate_analysis(
    base_confocal_dir: str,
    date_folders: list[str],
    best_model_path: str,
    analysis_out_dir: str,
):
    """
    Convenience wrapper for lab users:
    - base_confocal_dir: root that contains the date folders (with 'jpeg saved')
    - date_folders: list of date folder names (e.g. ["9.1.25", "9.2.25"])
    - best_model_path: path to YOLO weights .pt
    - analysis_out_dir: where to write CSVs + annotated images

    Returns:
        (frame_csv_path, agg_csv_path) as strings
    """
    base_conf = Path(base_confocal_dir)
    out_dir = Path(analysis_out_dir)
    weights = Path(best_model_path)

    # Reuse your existing logic, but temporarily override globals:
    global BASE_CONFOCAL, DATE_FOLDERS, ANALYSIS_OUT_DIR
    old_base = BASE_CONFOCAL
    old_dates = DATE_FOLDERS
    old_out = ANALYSIS_OUT_DIR

    try:
        BASE_CONFOCAL = base_conf
        DATE_FOLDERS = date_folders
        ANALYSIS_OUT_DIR = out_dir

        analyze_test_folders(weights)

        frame_csv = ANALYSIS_OUT_DIR / "per_frame_summary.csv"
        agg_csv = ANALYSIS_OUT_DIR / "per_aggregate.csv"
        return str(frame_csv), str(agg_csv)

    finally:
        # restore old globals so training etc. still behave as before
        BASE_CONFOCAL = old_base
        DATE_FOLDERS = old_dates
        ANALYSIS_OUT_DIR = old_out


# =====================================================================
# MAIN
# =====================================================================

#if __name__ == "__main__":
    # 1) Build dataset & train YOLO
 #   best_weights_path = build_dataset_and_train()

    # 2) Analyze all 'IB checking' / 'IB validating' folders across dates
  #  analyze_test_folders(best_weights_path)
