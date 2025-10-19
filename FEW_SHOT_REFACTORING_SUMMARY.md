# Few-Shot Grounding DINO Refactoring Summary

## Overview
Refactored Few-Shot Grounding DINO to prepare visual exemplars at **data loading time** instead of during the model forward pass. This improves performance, reproducibility, and maintains clean separation of concerns.

## Key Changes

### 1. New Transforms (`mmdet/datasets/transforms/few_shot_transforms.py`)

#### `PrepareFewShotExemplars`
- **Purpose**: Selects exemplars from ground truth at data loading time
- **Input**: `gt_bboxes` (BaseBoxes), `gt_bboxes_labels` (np.ndarray)
- **Output**: `few_shot_exemplars` dict with:
  - `bboxes`: BaseBoxes (same type as `gt_bboxes`)
  - `labels`: np.ndarray
  - `label_to_count`: dict mapping label_id → count
- **Behavior**:
  - Training mode: Random sampling
  - Validation/test mode: Deterministic sampling

#### `AppendVisualTokensToText`
- **Purpose**: Appends `*` tokens to text prompts based on exemplar counts
- **Input**: `text` tuple, `few_shot_exemplars['label_to_count']`
- **Output**: Modified `text` with `*` tokens appended
- **Example**: `('cat', 'dog')` → `('cat**', 'dog*')` if cat has 2 exemplars, dog has 1

#### `LoadManualFewShotExemplars`
- **Purpose**: For inference with user-provided exemplars
- **Input**: `exemplars` dict mapping class_name → list of bboxes
- **Output**: `few_shot_exemplars` in same format

### 2. Updated `PackDetInputs` (`mmdet/datasets/transforms/formatting.py`)

- Now packs `few_shot_exemplars` into `data_sample.few_shot_exemplars`
- **Type Consistency**: Handles bboxes the same way as `gt_bboxes`:
  - If `BaseBoxes` → keeps as `BaseBoxes`
  - If numpy array → converts to tensor
  - Labels → always converted to tensor

### 3. Refactored Model (`mmdet/models/detectors/few_shot_grounding_dino.py`)

#### Removed Methods (moved to dataset):
- ❌ `determine_number_of_exemplar_tokens_to_use()`
- ❌ `append_visual_token_placeholders_to_text_prompts()`

#### Simplified Methods:
- ✅ `loss()`: Now expects pre-computed exemplars from dataset
- ✅ `predict()`: Now expects pre-computed exemplars from dataset
- ✅ `extract_exemplar_tokens()`:
  - Simplified to work with pre-selected exemplars
  - Handles `BaseBoxes` type conversion automatically

### 4. Updated Config (`configs/few_shot_grounding_dino/few_shot_grounding_dino_swin-t_finetune_8xb4_20e_pipe_counting.py`)

#### Training Pipeline:
```python
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomFlip', prob=0.5),
    # ... augmentations ...
    dict(
        type='PrepareFewShotExemplars',
        max_exemplars_per_object=5,
        sampling_rate=0.3,
        training=True,  # Random
        min_exemplars=1),
    dict(type='AppendVisualTokensToText'),
    dict(type='PackDetInputs', meta_keys=(...)),
]
```

#### Test/Validation Pipeline:
```python
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='FixScaleResize', ...),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PrepareFewShotExemplars',
        max_exemplars_per_object=5,
        sampling_rate=0.3,
        training=False,  # Deterministic
        min_exemplars=1),
    dict(type='AppendVisualTokensToText'),
    dict(type='PackDetInputs', meta_keys=(...)),
]
```

## Data Flow

### Type Consistency Through Pipeline:

```
LoadAnnotations
    ↓
gt_bboxes: BaseBoxes
gt_bboxes_labels: np.ndarray
    ↓
PrepareFewShotExemplars
    ↓
few_shot_exemplars.bboxes: BaseBoxes (same type as gt_bboxes)
few_shot_exemplars.labels: np.ndarray
    ↓
PackDetInputs
    ↓
data_sample.gt_instances.bboxes: BaseBoxes
data_sample.gt_instances.labels: Tensor
data_sample.few_shot_exemplars.bboxes: BaseBoxes
data_sample.few_shot_exemplars.labels: Tensor
data_sample.label_to_count: dict (in metainfo)
    ↓
Model (extract_exemplar_tokens)
    ↓
Converts BaseBoxes → Tensor when needed
Extracts ROI features
    ↓
Replaces * tokens with visual embeddings
```

### Training Flow:
1. **DataLoader Worker**: Loads image, annotations
2. **PrepareFewShotExemplars**: Randomly samples exemplars from GT
3. **AppendVisualTokensToText**: Adds `*` tokens to text
4. **PackDetInputs**: Packs everything into batch
5. **Model**: Extracts features from pre-selected exemplar bboxes
6. **Model**: Replaces `*` embeddings with visual features

### Validation/Test Flow:
Same as training, but `PrepareFewShotExemplars` uses deterministic selection

### Inference Flow (with manual exemplars):
1. **LoadManualFewShotExemplars**: User provides exemplar bboxes
2. **AppendVisualTokensToText**: Adds `*` tokens
3. **PackDetInputs**: Packs data
4. **Model**: Processes as usual

## Benefits

✅ **Separation of Concerns**: Dataset handles data, model handles features
✅ **Type Consistency**: `few_shot_exemplars` has same types as `gt_instances`
✅ **Performance**: Exemplar selection happens once, not on every forward pass
✅ **Reproducibility**: Deterministic with fixed random seed
✅ **Parallelism**: Works seamlessly with DataLoader workers
✅ **Flexibility**: Easy to switch between training/val/inference modes
✅ **Debuggability**: Can inspect exemplars before model forward pass

## Migration Guide

### For Existing Code:
No changes needed to training scripts. Just update the config file to include the new transforms.

### For Custom Datasets:
1. Ensure `return_classes=True` in dataset config
2. Add `PrepareFewShotExemplars` and `AppendVisualTokensToText` to pipeline
3. That's it! The model automatically detects and uses pre-computed exemplars

### For Inference:
Use `LoadManualFewShotExemplars` if you want to provide custom exemplars:
```python
inference_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='LoadManualFewShotExemplars',
        exemplars={
            'cat': [[10, 20, 50, 60], [100, 120, 150, 180]],
            'dog': [[200, 210, 250, 260]],
        }),
    dict(type='AppendVisualTokensToText'),
    dict(type='PackDetInputs', ...),
]
```

## Testing

Run the existing training/validation pipeline - it should work without any code changes (just config updates).

The refactoring maintains backward compatibility through fallback logic in the model that detects if exemplars are pre-computed or not.
