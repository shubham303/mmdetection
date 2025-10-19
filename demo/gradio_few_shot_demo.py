# Copyright (c) OpenMMLab. All rights reserved.
"""Gradio Demo for Few-Shot Grounding DINO with BBox Annotator.

User draws full bboxes, but output shows only center points for clean visualization.
"""

import gradio as gr
from gradio_bbox_annotator import BBoxAnnotator
import cv2
from typing import Tuple
import numpy as np
from PIL import Image

from mmdet.apis import init_detector, inference_detector
from mmdet.datasets.transforms import (
    LoadManualFewShotExemplars,
    AppendVisualTokensToText,
    AddTextPrompt
)
from mmengine.config import Config
from mmdet.utils import register_all_modules


# Global model variable
model = None
config_path = None
checkpoint_path = None


def load_model(config: str, checkpoint: str, device: str = 'cuda:0'):
    """Load the model."""
    global model, config_path, checkpoint_path

    if config_path == config and checkpoint_path == checkpoint and model is not None:
        return "Model already loaded"

    register_all_modules()
    cfg = Config.fromfile(config)
    model = init_detector(cfg, checkpoint, device=device)
    config_path = config
    checkpoint_path = checkpoint

    return f"Model loaded successfully from {checkpoint}"


def inject_few_shot_transforms(exemplar_bboxes: dict, class_name: str):
    """Inject few-shot transforms into model pipeline."""
    global model

    if model is None:
        raise ValueError("Model not loaded")

    # Get test pipeline
    pipeline = model.cfg.test_dataloader.dataset.pipeline

    # Remove existing few-shot transforms if any
    pipeline = [t for t in pipeline if t['type'] not in [
        'LoadManualFewShotExemplars', 'AppendVisualTokensToText', 'AddTextPrompt'
    ]]

    # Find PackDetInputs index
    pack_idx = -1
    for i, t in enumerate(pipeline):
        if t['type'] == 'PackDetInputs':
            pack_idx = i
            break

    if pack_idx == -1:
        raise ValueError("PackDetInputs not found in pipeline")

    # Insert transforms before PackDetInputs
    pipeline.insert(pack_idx, dict(
        type='AddTextPrompt',
        text=(class_name,)
    ))
    pipeline.insert(pack_idx + 1, dict(
        type='LoadManualFewShotExemplars',
        exemplars=exemplar_bboxes
    ))
    pipeline.insert(pack_idx + 2, dict(
        type='AppendVisualTokensToText'
    ))

    # Update config
    model.cfg.test_dataloader.dataset.pipeline = pipeline


def bbox_to_center(bbox):
    """Convert bbox [x1, y1, x2, y2] to center point (cx, cy)."""
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    return (int(cx), int(cy))


def detect_objects(
    annotated_data,
    class_name: str,
    config: str,
    checkpoint: str,
    score_threshold: float = 0.3,
    device: str = 'cuda:0'
) -> Tuple:
    """Run few-shot detection.

    Args:
        annotated_data: Tuple of (image_path, list_of_annotations)
            where each annotation is (left, top, right, bottom, label)
        class_name: Name of the class to detect
        config: Path to config file
        checkpoint: Path to checkpoint file
        score_threshold: Detection score threshold
        device: Device to use

    Returns:
        Tuple of (detection results image with center dots, status message)
    """
    try:
        if annotated_data is None:
            return None, "Error: Please upload an image and draw bounding boxes"

        image_path, annotations = annotated_data

        if not annotations or len(annotations) == 0:
            return None, "Error: Please draw at least one exemplar bounding box"

        if not class_name or class_name.strip() == '':
            return None, "Error: Please provide a class name"

        # Load model if needed
        load_status = load_model(config, checkpoint, device)

        class_name = class_name.strip()

        # Convert annotations to our format
        # BBoxAnnotator returns: (left, top, right, bottom, label)
        exemplar_bboxes_list = []
        for left, top, right, bottom, label in annotations:
            # Convert to [x1, y1, x2, y2] format
            exemplar_bboxes_list.append([left, top, right, bottom])

        # Load image
        if isinstance(image_path, str):
            image = cv2.imread(image_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            # If it's already a PIL Image or numpy array
            image = np.array(Image.open(image_path)) if hasattr(image_path, 'read') else np.array(image_path)

        # Create exemplar dict (use only the class_name, ignore labels from annotator)
        exemplar_bboxes = {class_name: exemplar_bboxes_list}

        # Inject transforms
        inject_few_shot_transforms(exemplar_bboxes, class_name)

        # Convert image to RGB if needed
        if len(image.shape) == 2:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 4:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
        else:
            image_rgb = image.copy()

        # Run inference
        result = inference_detector(model, image_rgb)

        # Visualize results
        pred_instances = result.pred_instances
        pred_instances = pred_instances[pred_instances.scores > score_threshold]

        # Draw results on image - ONLY CENTER POINTS, NO BBOXES
        output_image = image_rgb.copy()

        # Draw exemplar centers in BLUE
        for bbox in exemplar_bboxes_list:
            cx, cy = bbox_to_center(bbox)
            cv2.circle(output_image, (cx, cy), 8, (255, 0, 0), -1)  # Blue filled
            cv2.circle(output_image, (cx, cy), 9, (255, 255, 255), 2)  # White border

        # Draw detection centers in GREEN (no bboxes, no labels)
        for bbox, score in zip(pred_instances.bboxes, pred_instances.scores):
            bbox_coords = bbox.cpu().numpy()
            cx, cy = bbox_to_center(bbox_coords)

            # Draw center dot
            cv2.circle(output_image, (cx, cy), 7, (0, 255, 0), -1)  # Green filled
            cv2.circle(output_image, (cx, cy), 8, (255, 255, 255), 2)  # White border

        num_detections = len(pred_instances)
        status = f"✓ Detected {num_detections} instance(s) of '{class_name}' using {len(exemplar_bboxes_list)} exemplar(s)\n\n"
        status += f"📍 Blue dots = Exemplars ({len(exemplar_bboxes_list)})\n"
        status += f"📍 Green dots = Detections ({num_detections})\n\n"
        status += f"Detection scores:\n"
        for i, score in enumerate(pred_instances.scores):
            status += f"  Detection {i+1}: {score:.3f}\n"

        return output_image, status

    except Exception as e:
        import traceback
        error_msg = f"Error: {str(e)}\n\nTraceback:\n{traceback.format_exc()}"
        return None, error_msg


def create_demo():
    """Create Gradio interface."""

    with gr.Blocks(title="Few-Shot Object Detection Demo") as demo:
        gr.Markdown("""
        # 🎯 Few-Shot Grounding DINO Demo (Center Point Visualization)

        Detect objects using visual exemplars! Draw bboxes around examples, results shown as center points.

        ## Instructions:
        1. **Upload an image** 📸 in the annotator below
        2. **Draw bounding box(es)** around example object(s)
        3. **Enter the class name** (e.g., "pipe", "cat", "person")
        4. **Click "Detect Objects"** 🔍
        5. **Results show as dots**: Blue = exemplars, Green = detections

        💡 **Why center points?** Clean visualization for dense object detection - no overlapping boxes!
        """)

        with gr.Row():
            with gr.Column(scale=1):
                # BBoxAnnotator for drawing boxes
                annotator = BBoxAnnotator(
                    label="📸 Upload Image & Draw Exemplar Bounding Boxes",
                    categories=["exemplar"],
                    value=None,
                    interactive=True,
                    show_download_button=False
                )

                class_name_input = gr.Textbox(
                    label="🏷️ Class Name",
                    placeholder="e.g., pipe, cat, person",
                    value="pipe",
                    info="What object do you want to detect?"
                )

                with gr.Accordion("⚙️ Model Settings", open=False):
                    config_input = gr.Textbox(
                        label="Config Path",
                        value="configs/few_shot_grounding_dino/few_shot_grounding_dino_swin-t_finetune_8xb4_20e_pipe_counting.py"
                    )

                    checkpoint_input = gr.Textbox(
                        label="Checkpoint Path",
                        value="work_dirs/pipe_counting/best_coco_bbox_mAP_epoch_9.pth"
                    )

                    score_threshold = gr.Slider(
                        minimum=0.1,
                        maximum=0.9,
                        value=0.3,
                        step=0.05,
                        label="Detection Score Threshold"
                    )

                    device_input = gr.Dropdown(
                        choices=['cuda:0', 'cuda:1', 'cpu'],
                        value='cuda:0',
                        label="Device"
                    )

                detect_btn = gr.Button("🔍 Detect Objects", variant="primary", size="lg")

            with gr.Column(scale=1):
                output_image = gr.Image(label="✨ Detection Results (Center Points Only)", type="numpy")
                status_text = gr.Textbox(label="📊 Status", lines=8)

        # Examples
        with gr.Accordion("📚 How to Use", open=False):
            gr.Markdown("""
            ### Drawing Bounding Boxes:
            1. Click "Upload Image" in the annotator
            2. Draw tight boxes around example objects (click and drag)
            3. You can draw multiple exemplar boxes
            4. Click "Detect Objects"

            ### Output Visualization:
            - **Blue dots** 🔵 = Exemplar centers (your examples)
            - **Green dots** 🟢 = Detection centers (found objects)
            - **No bboxes or labels** = Clean visualization for dense scenes

            ### Tips:
            - **Tight boxes**: Draw boxes that fit the object closely
            - **Multiple exemplars**: Draw 2-3 boxes for different views/instances
            - **Dense scenes**: Center point view prevents bbox clutter
            - **Score threshold**: Lower to find more objects, higher for precision
            """)

        # Connect button
        detect_btn.click(
            fn=detect_objects,
            inputs=[
                annotator,
                class_name_input,
                config_input,
                checkpoint_input,
                score_threshold,
                device_input
            ],
            outputs=[output_image, status_text]
        )

    return demo


if __name__ == "__main__":
    register_all_modules()
    demo = create_demo()
    demo.launch(share=True, server_name="0.0.0.0")
