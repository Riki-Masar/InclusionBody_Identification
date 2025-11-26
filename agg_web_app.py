import re
from pathlib import Path

import gradio as gr

from YOLO_Model import run_aggregate_analysis

APP_ROOT = Path(__file__).parent
DEFAULT_WEIGHTS = (APP_ROOT / "model_weights" / "best.pt").as_posix()
DEFAULT_OUTPUT = (APP_ROOT / "agg_analysis_outputs").as_posix()

def parse_date_folders(text: str):
    """
    Turn user input like:
    '9.1.25, 9.2.25  11.2.25'
    into ['9.1.25', '9.2.25', '11.2.25']
    """
    parts = re.split(r"[,\s]+", text.strip())
    return [p for p in parts if p]


def run_app(base_dir, date_folders_text, weights_path, output_dir):
    # Basic sanity checks
    base = Path(base_dir)
    if not base.exists():
        return f"❌ BASE_CONFOCAL path does not exist:\n{base_dir}"

    weights = Path(weights_path)
    if not weights.exists():
        return f"❌ YOLO weights not found at:\n{weights_path}"

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    date_folders = parse_date_folders(date_folders_text)
    if not date_folders:
        return "❌ Please enter at least one date folder name."

    # Run your pipeline
    frame_csv, agg_csv = run_aggregate_analysis(
        base_confocal_dir=base_dir,
        date_folders=date_folders,
        best_model_path=weights_path,
        analysis_out_dir=output_dir,
    )

    msg = (
        "✅ Done!\n\n"
        f"Base confocal folder: {base_dir}\n"
        f"Date folders: {', '.join(date_folders)}\n"
        f"YOLO weights: {weights_path}\n"
        f"Output directory: {output_dir}\n\n"
        f"Per-frame summary CSV: {frame_csv}\n"
        f"Per-aggregate CSV: {agg_csv}\n"
        f"Annotated images are in: {out / 'annotated'}"
    )
    return msg


# ------------------ Gradio UI definition ------------------ #

with gr.Blocks() as demo:
    gr.Markdown("## 🧪 IB Aggregate Detector\n"
                "Run YOLO segmentation on your IB images and get CSV summaries.")

    base_dir = gr.Textbox(
        label="BASE_CONFOCAL (root with date folders)",
        value=r"D:\LAB\IB_Project\Images for IB training",
    )

    date_folders = gr.Textbox(
        label="Date folder names (comma or space separated)",
        value="9.1.25 9.2.25 11.2.25 11.3.25 24.4.25",
    )

    weights_path = gr.Textbox(
    label="YOLO best weights (.pt)",
    value=DEFAULT_WEIGHTS,
    )

    output_dir = gr.Textbox(
    label="Output directory (will be created if missing)",
    value=DEFAULT_OUTPUT,
    )


    run_btn = gr.Button("🚀 Run analysis")
    output_status = gr.Textbox(
        label="Status / log",
        lines=10,
    )

    run_btn.click(
        fn=run_app,
        inputs=[base_dir, date_folders, weights_path, output_dir],
        outputs=output_status,
    )


if __name__ == "__main__":
    demo.launch()
