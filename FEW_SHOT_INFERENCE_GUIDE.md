# Few-Shot Inference Guide

## Overview

Few-Shot Grounding DINO allows you to provide visual exemplars (example bounding boxes) to help the model detect similar objects.

## Two Inference Modes

### Mode 1: Without Manual Exemplars (Uses Ground Truth)
For validation/testing with ground truth annotations:

```bash
python tools/test.py \
    configs/few_shot_grounding_dino/few_shot_grounding_dino_swin-t_finetune_8xb4_20e_pipe_counting.py \
    --work-dir work_dirs/pipe_counting
```

The pipeline automatically:
1. Loads ground truth bboxes
2. Selects exemplars from GT using `PrepareFewShotExemplars`
3. Appends `*` tokens using `AppendVisualTokensToText`
4. Model uses visual features from exemplar regions

### Mode 2: With Manual Exemplars (Production Inference)
For real-world inference where you provide example bboxes:

```bash
python demo/image_demo_few_shot.py \
    images/my_image.jpg \
    configs/few_shot_grounding_dino/few_shot_grounding_dino_swin-t_finetune_8xb4_20e_pipe_counting.py \
    --weights work_dirs/pipe_counting/best_coco_bbox_mAP_epoch_9.pth \
    --texts 'pipe.' \
    --exemplar-bboxes 'pipe:455,407,587,527'
```

## Command Line Arguments

### Basic Arguments
- `inputs`: Path to image file or folder
- `model`: Config file path
- `--weights`: Checkpoint file path
- `--texts`: Text prompts for classes (e.g., `'pipe.'` or `'cat . dog .'`)

### Few-Shot Arguments
- `--exemplar-bboxes`: Manual exemplar bounding boxes (see format below)

### Display Arguments
- `--show`: Display image in popup window
- `--out-dir`: Output directory (default: `outputs`)
- `--pred-score-thr`: Confidence threshold (default: 0.3)

## Exemplar Bbox Format

### Format Specification
```
'class1:x1,y1,x2,y2;x1,y1,x2,y2 . class2:x1,y1,x2,y2'
```

**Components:**
- Classes separated by ` . ` (space dot space)
- Multiple bboxes per class separated by `;`
- Bbox coordinates: `x1,y1,x2,y2` (top-left and bottom-right)
- Coordinates are in **absolute pixel values**

### Examples

#### Single Class, One Exemplar
```bash
--texts 'pipe.' \
--exemplar-bboxes 'pipe:455,407,587,527'
```

#### Single Class, Multiple Exemplars
```bash
--texts 'pipe.' \
--exemplar-bboxes 'pipe:455,407,587,527;100,100,200,200;300,300,400,400'
```

#### Multiple Classes
```bash
--texts 'cat . dog .' \
--exemplar-bboxes 'cat:10,20,50,60;100,120,150,180 . dog:200,210,250,260'
```

#### Complex Example
```bash
--texts 'person . car . bicycle .' \
--exemplar-bboxes 'person:50,50,150,200;300,100,400,250 . car:500,300,700,450 . bicycle:100,400,250,550;350,450,500,600'
```

## Complete Usage Examples

### Example 1: Pipe Detection (Your Use Case)
```bash
python demo/image_demo_few_shot.py \
    images/00117_jpg.rf.8798573a81155fb4c5b96b1bbfb9d300.jpg \
    configs/few_shot_grounding_dino/few_shot_grounding_dino_swin-t_finetune_8xb4_20e_pipe_counting.py \
    --weights /mnt/d/shubham/codes/mmdetection/work_dirs/pipe_counting/best_coco_bbox_mAP_epoch_9.pth \
    --texts 'pipe.' \
    --exemplar-bboxes 'pipe:455,407,587,527' \
    --show \
    --pred-score-thr 0.5
```

### Example 2: Multi-Class Detection
```bash
python demo/image_demo_few_shot.py \
    demo/demo.jpg \
    configs/few_shot_grounding_dino/few_shot_grounding_dino.py \
    --weights checkpoint.pth \
    --texts 'cat . dog .' \
    --exemplar-bboxes 'cat:10,20,50,60 . dog:200,210,250,260' \
    --show \
    --out-dir outputs/multi_class
```

### Example 3: Batch Processing
```bash
# Process all images in a folder
python demo/image_demo_few_shot.py \
    images/ \
    configs/few_shot_grounding_dino/few_shot_grounding_dino_swin-t_finetune_8xb4_20e_pipe_counting.py \
    --weights work_dirs/pipe_counting/best_coco_bbox_mAP_epoch_9.pth \
    --texts 'pipe.' \
    --exemplar-bboxes 'pipe:455,407,587,527' \
    --out-dir outputs/batch_results
```

## How It Works

### Pipeline with Manual Exemplars

```
LoadImageFromFile
    ↓
FixScaleResize
    ↓
LoadManualFewShotExemplars  ← Injected with your bboxes
    ↓
AppendVisualTokensToText  ← Adds * tokens
    ↓
PackDetInputs
    ↓
Model Forward
    ↓
Results
```

### What Happens Internally

1. **LoadManualFewShotExemplars**:
   ```python
   # Converts your input:
   exemplars = {'pipe': [[455, 407, 587, 527]]}

   # To internal format:
   few_shot_exemplars = {
       'bboxes': HorizontalBoxes([[455, 407, 587, 527]]),
       'labels': np.array([0]),  # 0 = pipe
       'label_to_count': {0: 1}
   }
   ```

2. **AppendVisualTokensToText**:
   ```python
   # text = ('pipe',) → ('pipe*',)
   # One * for each exemplar
   ```

3. **Model extracts visual features from bbox [455, 407, 587, 527]**

4. **Model replaces * embedding with visual features**

5. **Model detects similar objects**

## Tips & Best Practices

### Selecting Good Exemplars
1. **Clear, unoccluded examples**: Choose bboxes with clear views
2. **Representative samples**: Pick typical instances, not edge cases
3. **Multiple viewpoints**: If objects appear at different angles, provide multiple exemplars
4. **Correct size**: Make bbox tight around the object

### Performance Tips
1. **Start with 1-3 exemplars per class**: More isn't always better
2. **Adjust `--pred-score-thr`**: Lower for more detections, higher for precision
3. **Check bbox coordinates**: Use tools like CVAT or LabelImg to get accurate coords

### Troubleshooting

#### No detections
- Lower `--pred-score-thr` (try 0.1-0.2)
- Check bbox coordinates are correct (not swapped)
- Try different exemplar regions

#### Too many false positives
- Raise `--pred-score-thr` (try 0.5-0.7)
- Use multiple, specific exemplars
- Ensure exemplars are representative

#### Wrong class detected
- Verify class name in `--texts` matches `--exemplar-bboxes`
- Check if classes are separated by ` . ` (with spaces)

## Comparison with Original Demo

### Old Command (No Few-Shot)
```bash
python demo/image_demo.py \
    images/demo.jpg \
    grounding_dino_config.py \
    --weights checkpoint.pth \
    --texts 'pipe.'
```
→ Uses text-only grounding

### New Command (Few-Shot)
```bash
python demo/image_demo_few_shot.py \
    images/demo.jpg \
    few_shot_grounding_dino_config.py \
    --weights checkpoint.pth \
    --texts 'pipe.' \
    --exemplar-bboxes 'pipe:455,407,587,527'
```
→ Uses text + visual exemplars for better detection

## Advanced: Programmatic Usage

If you need more control, use the API directly:

```python
from mmdet.apis import init_detector, inference_detector
from mmdet.datasets.transforms import (
    LoadManualFewShotExemplars,
    AppendVisualTokensToText
)

# Initialize model
config = 'configs/few_shot_grounding_dino/config.py'
checkpoint = 'work_dirs/checkpoint.pth'
model = init_detector(config, checkpoint, device='cuda:0')

# Modify pipeline
exemplars = {'pipe': [[455, 407, 587, 527]]}

# Insert transforms before PackDetInputs
pipeline = model.cfg.test_dataloader.dataset.pipeline
pack_idx = -1
for i, t in enumerate(pipeline):
    if t['type'] == 'PackDetInputs':
        pack_idx = i
        break

pipeline.insert(pack_idx, dict(
    type='LoadManualFewShotExemplars',
    exemplars=exemplars
))
pipeline.insert(pack_idx + 1, dict(
    type='AppendVisualTokensToText'
))

# Run inference
img = 'images/demo.jpg'
result = inference_detector(model, img)
```

## Next Steps

1. **Try the demo**: Run with your image and bbox
2. **Experiment**: Try different exemplars and thresholds
3. **Batch process**: Apply to multiple images
4. **Integrate**: Add to your application

For questions or issues, check the [implementation guide](FEW_SHOT_REFACTORING_SUMMARY.md).
