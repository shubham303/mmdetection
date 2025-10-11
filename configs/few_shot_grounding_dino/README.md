# FewShotGroundingDINO Configurations

This directory contains configuration files for the FewShotGroundingDINO model, which extends GroundingDINO with visual exemplar integration.

## Model Overview

FewShotGroundingDINO enhances the standard GroundingDINO model by:
- Integrating visual exemplar features during training
- Randomly sampling bounding box exemplars for each object class
- Combining text and visual features for improved grounding performance

## Configuration Files

### 1. `few_shot_grounding_dino_swin-t_pretrain_obj365.py`
- **Purpose**: Pre-training configuration on Objects365 dataset
- **Base Model**: Swin-Tiny backbone
- **Dataset**: Objects365v1
- **Training Epochs**: 30
- **Use Case**: Pre-training from scratch or continuing pre-training

### 2. `few_shot_grounding_dino_swin-t_finetune_8xb4_20e_coco_128.py`
- **Purpose**: Fine-tuning configuration on COCO-128 dataset
- **Base Model**: Pre-trained GroundingDINO weights
- **Dataset**: COCO-128 (72 classes)
- **Training Epochs**: 20
- **Use Case**: Fine-tuning for specific downstream tasks
- **Features**:
  - Frozen backbone and language model
  - Only trains visual exemplar components

### 3. `few_shot_grounding_dino_swin-t_simple_test.py`
- **Purpose**: Quick testing configuration
- **Base**: Inherits from fine-tuning config
- **Training Epochs**: 5
- **Batch Size**: 2
- **Use Case**: Testing implementation and debugging

## Key Parameters

### Visual Exemplar Parameters
- `max_exemplars_per_object`: Maximum number of exemplars per object class (default: 10)
- `sampling_rate`: Rate for sampling exemplars during training (default: 0.3)
- `roi_size`: Output size for ROIAlign operation (default: 7)
- `visual_embed_dim`: Dimension of visual embeddings (default: 256)
- `num_outs`: Number of FPN output levels to combine (default: 4)

## Training

### Fine-tuning on COCO-128
```bash
python tools/train.py \
    configs/few_shot_grounding_dino/few_shot_grounding_dino_swin-t_finetune_8xb4_20e_coco_128.py \
    --work-dir work_dirs/few_shot_grounding_dino_coco128
```

### Pre-training on Objects365
```bash
python tools/train.py \
    configs/few_shot_grounding_dino/few_shot_grounding_dino_swin-t_pretrain_obj365.py \
    --work-dir work_dirs/few_shot_grounding_dino_obj365
```

### Quick Test
```bash
python tools/train.py \
    configs/few_shot_grounding_dino/few_shot_grounding_dino_swin-t_simple_test.py \
    --work-dir work_dirs/few_shot_grounding_dino_test
```

## Inference

During inference, the model uses only text prompts (no visual exemplars), falling back to standard GroundingDINO behavior:

```bash
python tools/test.py \
    configs/few_shot_grounding_dino/few_shot_grounding_dino_swin-t_finetune_8xb4_20e_coco_128.py \
    path/to/checkpoint.pth \
    --work-dir work_dirs/few_shot_grounding_dino_test_results
```

## Notes

1. **Visual Exemplars**: Only used during training. Inference uses text-only grounding.
2. **Memory Requirements**: Visual exemplar processing increases memory usage. Adjust batch size if needed.
3. **Pre-trained Weights**: The configurations load pre-trained GroundingDINO weights by default.
4. **Learning Rates**: Visual exemplar components use full learning rate while backbone and language model can be frozen or use reduced learning rates.

## Customization

To customize the model for your dataset:

1. Update `class_name` with your dataset's classes
2. Adjust `data_root` and annotation paths
3. Modify `max_exemplars_per_object` and `sampling_rate` based on your dataset characteristics
4. Tune learning rates and training epochs as needed