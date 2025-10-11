# Visual Token Replacement Explanation

## Overview

The `replace_visual_token_placeholders_with_exemplar_embeddings()` function replaces `*` character embeddings in text prompts with visual exemplar embeddings extracted from the image.

## Purpose

In few-shot GroundingDINO, we want to enhance text-based object detection with visual examples. Instead of just using text like "cat", we can use "cat**" where the two `*` characters are replaced with embeddings from 2 actual cat instances in the image.

## Function Signature

```python
def replace_visual_token_placeholders_with_exemplar_embeddings(
    text_dict: dict,
    batch_exemplars: list,
    text_prompts: list
) -> dict
```

## Parameters

### 1. `text_dict` (dict)
Dictionary from the language model containing:
- `'embedded'`: Tensor of shape `(batch_size, num_tokens, embed_dim)` - Text token embeddings
- `'visual_token_mask'`: Tensor of shape `(batch_size, num_tokens)` - Boolean mask where `True` indicates a `*` token
- Other keys like `'masks'`, `'position_ids'`, etc.

### 2. `batch_exemplars` (list)
List of dictionaries (one per sample in batch), where each dict maps:
```python
{
    label_id: {
        'bboxes': Tensor of shape (num_exemplars, 4),
        'embedding': Tensor of shape (num_exemplars, embed_dim)
    }
}
```

Example:
```python
batch_exemplars[0] = {
    0: {  # Label 0 (e.g., "cat")
        'bboxes': torch.tensor([[100, 50, 200, 150], [300, 100, 400, 200]]),  # 2 cat boxes
        'embedding': torch.tensor([[...], [...]])  # 2 embeddings from ROI pooling
    },
    1: {  # Label 1 (e.g., "dog")
        'bboxes': torch.tensor([[150, 200, 250, 300]]),  # 1 dog box
        'embedding': torch.tensor([[...]])  # 1 embedding
    }
}
```

### 3. `text_prompts` (list)
List of tuples (one per sample), where each tuple contains class names with `*` placeholders:
```python
text_prompts = [
    ('cat**', 'dog*', 'person'),  # Sample 0: cat has 2 exemplars, dog has 1
    ('cat*', 'dog***', 'person')  # Sample 1: cat has 1 exemplar, dog has 3
]
```

## Returns

Modified `text_dict` with the same structure, but with `'embedded'` tensor updated where `*` tokens are replaced by visual exemplar embeddings.

## How It Works

### Step 1: Identify Visual Token Positions

For each sample in the batch, find where `*` tokens appear using `visual_token_mask`:

```python
# If visual_token_mask[0] = [False, True, True, False, True, False, ...]
# Then visual_positions = [1, 2, 4]  # Indices of * tokens
```

### Step 2: Map Visual Tokens to Labels

Parse the text prompts to determine which `*` tokens belong to which label:

```python
text_prompt = ('cat**', 'dog*', 'person')

# Processing:
# - 'cat**' (label 0): 2 stars → positions [1, 2]
# - 'dog*' (label 1): 1 star → position [4]
# - 'person' (label 2): 0 stars → no positions

label_to_visual_positions = {
    0: [1, 2],  # Label 0 uses token positions 1 and 2
    1: [4]      # Label 1 uses token position 4
}
```

### Step 3: Replace Embeddings

For each label, replace the `*` token embeddings with corresponding exemplar embeddings:

```python
# For label 0 (cat):
exemplar_embeddings = batch_exemplars[0][0]['embedding']  # Shape: (2, 256)

embedded[0, 1] = exemplar_embeddings[0]  # Replace 1st * with 1st cat embedding
embedded[0, 2] = exemplar_embeddings[1]  # Replace 2nd * with 2nd cat embedding

# For label 1 (dog):
exemplar_embeddings = batch_exemplars[0][1]['embedding']  # Shape: (1, 256)

embedded[0, 4] = exemplar_embeddings[0]  # Replace * with dog embedding
```

## Example Workflow

### Initial Setup

```python
# Original text: "cat dog person"
# Tokenized: [CLS] cat dog person [SEP]
# Token IDs: [101, 2368, 3899, 2711, 102]

# After adding placeholders: "cat** dog* person"
# Tokenized: [CLS] cat * * dog * person [SEP]
# Token IDs: [101, 2368, 1008, 1008, 3899, 1008, 2711, 102]
#                      ^cat  ^*   ^*   ^dog  ^*   ^person
```

### Visual Token Mask

```python
visual_token_mask[0] = [
    False,  # [CLS]
    False,  # cat
    True,   # * (position 2)
    True,   # * (position 3)
    False,  # dog
    True,   # * (position 5)
    False,  # person
    False   # [SEP]
]

visual_positions = [2, 3, 5]
```

### Label Mapping

```python
text_prompts[0] = ('cat**', 'dog*', 'person')

# Label 0 (cat): 2 stars → positions [2, 3]
# Label 1 (dog): 1 star → position [5]
# Label 2 (person): 0 stars → no positions

label_to_visual_positions = {
    0: [2, 3],
    1: [5]
}
```

### Replacement

```python
# Original embeddings at positions 2, 3, 5 are from BERT for token '*'
# Shape: (256,) each

# After replacement:
embedded[0, 2] = cat_exemplar_1_embedding  # From ROI pooling of 1st cat box
embedded[0, 3] = cat_exemplar_2_embedding  # From ROI pooling of 2nd cat box
embedded[0, 5] = dog_exemplar_1_embedding  # From ROI pooling of 1st dog box
```

## Complete Pipeline

```python
# 1. Determine how many exemplars to use
batch_exemplar_counts = determine_number_of_exemplar_tokens_to_use(batch_data_samples)
# [{0: 2, 1: 1}, ...]  # Sample 0: 2 cats, 1 dog

# 2. Extract visual exemplar embeddings
batch_exemplars = extract_exemplar_tokens(visual_features, batch_data_samples, batch_exemplar_counts)

# 3. Create text prompts with * placeholders
text_prompts = [('cat**', 'dog*', 'person'), ...]

# 4. Get text embeddings from language model
text_dict = language_model(text_prompts)
# text_dict['embedded']: (bs, num_tokens, 256)
# text_dict['visual_token_mask']: (bs, num_tokens) - True for *

# 5. Replace * embeddings with visual exemplar embeddings
modified_text_dict = replace_visual_token_placeholders_with_exemplar_embeddings(
    text_dict, batch_exemplars, text_prompts
)

# Now modified_text_dict['embedded'] contains visual exemplar embeddings
# at positions where * appeared
```

## Benefits

1. **Visual Grounding**: Text tokens are enhanced with actual visual features from the image
2. **Few-Shot Learning**: Model can leverage visual examples to detect objects
3. **Flexible**: Can use different numbers of exemplars per class
4. **Consistent**: Works with existing GroundingDINO architecture

## Notes

- The number of `*` in text prompts must match the number of exemplars for that label
- If there are fewer exemplars than `*` tokens, only available exemplars are used
- The function creates a copy of `text_dict` to avoid modifying the original
- Visual token embeddings come from ROI pooling on the feature map, so they have the same dimension as text embeddings (typically 256)
