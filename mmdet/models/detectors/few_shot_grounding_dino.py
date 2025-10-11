# Copyright (c) OpenMMLab. All rights reserved.
from collections import defaultdict
from typing import Union

import torch
from torch import Tensor
from torch import nn

from mmdet.registry import MODELS
from mmdet.structures import SampleList
from .grounding_dino import GroundingDINO
from .glip import create_positive_map


@MODELS.register_module()
class FewShotGroundingDINO(GroundingDINO):
    """Few-Shot Grounding DINO with visual exemplar support.

    This class extends GroundingDINO to support few-shot detection by using
    visual exemplars. Visual exemplars are extracted from ground truth boxes
    and their embeddings replace placeholder tokens (*) in the text prompts.

    For example, if text is "cat**", the two * tokens are replaced with
    embeddings from 2 actual cat instances in the image.
    """

    def __init__(self,
                 *args,
                 max_exemplars_per_label: int = 10,
                 **kwargs) -> None:
        """
        Args:
            max_exemplars_per_label: Maximum number of exemplars to use per label
            *args, **kwargs: Arguments passed to parent GroundingDINO class
        """
        super().__init__(*args, **kwargs)
        self.max_exemplars_per_label = max_exemplars_per_label

        # Projection layer to combine multi-level features
        self.feature_map_proj = nn.Conv2d(
            256 * 4,
            256,
            kernel_size=1
        )

    def loss(self,
             batch_inputs: Tensor,
             batch_data_samples: SampleList) -> Union[dict, list]:
        """Compute losses with visual exemplar support.

        Args:
            batch_inputs: Input images (B, C, H, W)
            batch_data_samples: List of data samples containing GT and text prompts

        Returns:
            Dictionary of losses
        """
        text_prompts = [
            data_samples.text for data_samples in batch_data_samples
        ]

         # Determine how many exemplars to use per label
        batch_exemplar_counts = self.determine_number_of_exemplar_tokens_to_use(
            batch_data_samples, self.max_exemplars_per_label
        )

        # Append * placeholders to text prompts BEFORE computing positive maps
        text_prompts = self.append_visual_token_placeholders_to_text_prompts(
            text_prompts, batch_exemplar_counts
        )

        gt_labels = [
            data_samples.gt_instances.labels
            for data_samples in batch_data_samples
        ]

        # Process text prompts and create positive maps (now with * tokens included)
        # Store tokens_positive_list for visual token replacement
        tokens_positive_list = []
        tokenized_list = []

        if 'tokens_positive' in batch_data_samples[0]:
            tokens_positive = [
                data_samples.tokens_positive
                for data_samples in batch_data_samples
            ]
            positive_maps = []
            for token_positive, text_prompt, gt_label in zip(
                    tokens_positive, text_prompts, gt_labels):
                tokenized = self.language_model.tokenizer(
                    [text_prompt],
                    padding='max_length'
                    if self.language_model.pad_to_max else 'longest',
                    return_tensors='pt')
                new_tokens_positive = [
                    token_positive[label.item()] for label in gt_label
                ]
                _, positive_map = self.get_positive_map(
                    tokenized, new_tokens_positive)
                positive_maps.append(positive_map)
                tokens_positive_list.append(token_positive)
                tokenized_list.append(tokenized)
            new_text_prompts = text_prompts
        else:
            new_text_prompts = []
            positive_maps = []
            # Skip len(set(text_prompts)) == 1 check as text_prompts
            # will always be different due to * tokens in few-shot case
            for text_prompt, gt_label in zip(text_prompts, gt_labels):
                tokenized, caption_string, tokens_positive, _ = \
                    self.get_tokens_and_prompts(text_prompt, True)
                new_tokens_positive = [
                    tokens_positive[label] for label in gt_label
                ]
                _, positive_map = self.get_positive_map(
                    tokenized, new_tokens_positive)
                positive_maps.append(positive_map)
                new_text_prompts.append(caption_string)
                tokens_positive_list.append(tokens_positive)
                tokenized_list.append(tokenized)

        # Get text embeddings
        text_dict = self.language_model(new_text_prompts)
        if self.text_feat_map is not None:
            text_dict['embedded'] = self.text_feat_map(text_dict['embedded'])


         # Extract visual features
        if self.use_autocast:
            from mmengine.runner.amp import autocast
            with autocast(enabled=True):
                visual_features = self.extract_feat(batch_inputs)
        else:
            visual_features = self.extract_feat(batch_inputs)

        # Combine multi-level features
        combined_feature = self.combine_features(visual_features)

        # Extract visual exemplar embeddings using ROI pooling
        batch_exemplars = self.extract_exemplar_tokens(
            combined_feature, batch_data_samples, batch_exemplar_counts
        )


        # Replace * token embeddings with visual exemplar embeddings
        text_dict = self.replace_visual_token_placeholders_with_exemplar_embeddings(
            text_dict, batch_exemplars, text_prompts, tokens_positive_list, tokenized_list
        )

        # Assign positive maps to data samples
        for i, data_samples in enumerate(batch_data_samples):
            positive_map = positive_maps[i].to(
                batch_inputs.device).bool().float()
            text_token_mask = text_dict['text_token_mask'][i]
            data_samples.gt_instances.positive_maps = positive_map
            data_samples.gt_instances.text_token_mask = \
                text_token_mask.unsqueeze(0).repeat(
                    len(positive_map), 1)

        # Forward through transformer and compute losses
        head_inputs_dict = self.forward_transformer(
            visual_features, text_dict, batch_data_samples
        )

        losses = self.bbox_head.loss(
            **head_inputs_dict, batch_data_samples=batch_data_samples
        )

        return losses

    # =========================================================================
    # Few-Shot Specific Methods
    # =========================================================================

    def combine_features(self, mlvl_feats: list[Tensor]) -> Tensor:
        """Combine multi-level features into a unified feature map.

        Args:
            mlvl_feats: List of multi-level feature tensors from FPN

        Returns:
            Combined feature map of shape (B, C, H, W)
        """
        # Use the first level's spatial dimensions as reference
        h, w = mlvl_feats[0].shape[2:]

        # Interpolate all features to the same spatial size and concatenate
        from torch.nn import functional as F
        combined_feats = torch.cat([
            F.interpolate(feat, size=(h, w), mode='bilinear', align_corners=True)
            for feat in mlvl_feats
        ], dim=1)

        # Project to target dimension
        combined_feats = self.feature_map_proj(combined_feats)

        return combined_feats

    def replace_visual_token_placeholders_with_exemplar_embeddings(
        self,
        text_dict: dict,
        batch_exemplars: list,
        text_prompts: list,
        tokens_positive_list: list,
        tokenized_list: list
    ) -> dict:
        """
        Replace * token embeddings in text_dict with visual exemplar embeddings.

        Args:
            text_dict: Dictionary containing text embeddings and masks from language model
                      Keys: 'embedded' (bs, num_tokens, embed_dim), 'visual_token_mask' (bs, num_tokens)
            batch_exemplars: List of dicts (one per sample), each dict maps label -> {'bboxes', 'embedding'}
            text_prompts: List of text prompt tuples, one per sample. e.g., [('cat**', 'dog*', ...), ...]
            tokens_positive_list: List of tokens_positive for each sample (char ranges for each label)
            tokenized_list: List of tokenized objects for each sample (for char_to_token mapping)

        Returns:
            Modified text_dict with * embeddings replaced by visual exemplar embeddings
        """
        # Clone the text dict to avoid modifying the original
        new_text_dict = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in text_dict.items()}

        embedded = new_text_dict['embedded']  # (bs, num_tokens, embed_dim)
        visual_token_mask = text_dict['visual_token_mask']  # (bs, num_tokens) - True for * tokens

        batch_size = embedded.size(0)

        # For each sample in the batch
        for batch_idx in range(batch_size):
            text_prompt = text_prompts[batch_idx]  # Tuple: ('cat**', 'dog*', ...)
            tokens_positive = tokens_positive_list[batch_idx]  # Char ranges for each label
            exemplars = batch_exemplars[batch_idx]  # Dict: label -> {'bboxes', 'embedding'}
            tokenized = tokenized_list[batch_idx]  # Tokenized object for this sample

            # For each label in the text prompt
            for label_idx, label_text in enumerate(text_prompt):
                # Count how many * are in this label
                num_stars = label_text.count('*')

                if num_stars == 0:
                    continue  # No visual tokens for this label

                # Get the char range for this label (including *)
                char_range = tokens_positive[label_idx][0]  # [[start, end]]
                char_start, char_end = char_range[0], char_range[1]

                # Find the base label text (without *)
                base_label = label_text.replace('*', '')

                # The * tokens come after the base label in the char sequence
                # e.g., "cat**" -> chars [0:3] for "cat", [3:5] for "**"
                stars_char_start = char_start + len(base_label)

                # Find token positions for each * using char_to_token
                visual_token_positions = []
                for star_idx in range(num_stars):
                    # Each * is one character
                    char_pos = stars_char_start + star_idx
                    # Get the token index for this character position
                    # Note: tokenized is for single sample, so we use batch_index=0
                    token_idx = tokenized.char_to_token(0, char_pos)
                    if token_idx is not None:
                        visual_token_positions.append(token_idx)

                # Replace * token embeddings with visual exemplar embeddings
                if label_idx in exemplars and len(visual_token_positions) > 0:
                    exemplar_embeddings = exemplars[label_idx]['embedding']  # (num_exemplars, embed_dim)

                    for i, token_pos in enumerate(visual_token_positions):
                        if i < exemplar_embeddings.size(0):
                            embedded[batch_idx, token_pos] = exemplar_embeddings[i]

        new_text_dict['embedded'] = embedded
        return new_text_dict

    def roi_align(self, combined_features, exemplars: list[Tensor], spatial_scale=1/8):
        """
        Args:
            combined_features: (B, C, H, W) - combined feature map from FPN
            exemplars: list of length B, each element is a tensor of shape (num_exemplars, 4)
                    representing bounding boxes in (x1, y1, x2, y2) format.
            spatial_scale: scale factor to map original image coordinates to feature map coordinates.
                        here feature map is 1/8th of original image.

        Returns:
            exemplar_features: Tensor of shape (B, num_exemplars, C)

        Note:
            This function assumes:
            1) for each image in batch, the number of exemplars is equal.
            2) exemplars are in (x1, y1, x2, y2) format.
            3) the bboxes are absolute coordinates w.r.t original image size.
        """
        from torchvision.ops import roi_align
        exemplar_features = roi_align(
            combined_features,
            boxes=exemplars,
            output_size=(1, 1),
            spatial_scale=spatial_scale,
            aligned=True
        ).squeeze()  # (batch_size, num_exemplars, C)

        return exemplar_features

    def extract_exemplar_tokens(self, visual_features, batch_data_samples: SampleList, batch_exemplar_counts: list[dict]):
        """
        Use roi_align to extract exemplar tokens from visual features.

        Args:
            visual_features: (B, C, H, W) - feature map from backbone/FPN
            batch_data_samples: List of data samples containing ground truth instances
            batch_exemplar_counts: List of dicts (one per sample), each dict maps label -> num_tokens_to_use

        Returns:
            batch_exemplars: List of dicts containing bboxes, labels, and embeddings for each sample
                            Each dict has tensors: bboxes (N, 4), labels (N,), embedding (N, 256)
        """
        batch_exemplars = []
        all_bboxes = []  # Will contain bboxes for roi_align
        num_exemplars_per_sample = []  # Track how many exemplars each sample has

        # First pass: collect all bboxes and build exemplar structure
        for sample_idx, data_sample in enumerate(batch_data_samples):
            bboxes_per_label_used = defaultdict(int)
            sample_bboxes = []
            sample_labels = []

            bboxes = data_sample.gt_instances.bboxes
            labels = data_sample.gt_instances.labels
            label_to_count = batch_exemplar_counts[sample_idx]

            for bbox, label in zip(bboxes, labels):
                label_item = label.item()
                max_for_this_label = label_to_count.get(label_item, 0)
                if bboxes_per_label_used[label_item] < max_for_this_label:
                    sample_bboxes.append(bbox)
                    sample_labels.append(label)
                    bboxes_per_label_used[label_item] += 1

            # Stack bboxes for this sample
            if len(sample_bboxes) > 0:
                sample_bboxes_tensor = torch.stack(sample_bboxes)  # (num_exemplars_in_sample, 4)
                all_bboxes.append(sample_bboxes_tensor)
            else:
                sample_bboxes_tensor = torch.empty((0, 4), device=visual_features.device)
                all_bboxes.append(sample_bboxes_tensor)

            # Initialize exemplars dict with label-indexed structure
            exemplars = {}
            for bbox, label in zip(sample_bboxes, sample_labels):
                label_item = label.item()
                if label_item not in exemplars:
                    exemplars[label_item] = {
                        'bboxes': [],
                        'embedding': []
                    }
                exemplars[label_item]['bboxes'].append(bbox)

            num_exemplars_per_sample.append(len(sample_bboxes))
            batch_exemplars.append(exemplars)

        # Perform ROI align if there are any exemplars
        total_exemplars = sum(num_exemplars_per_sample)
        if total_exemplars > 0:
            # Get exemplar features using roi_align
            exemplar_list = all_bboxes  # List of tensors, one per sample
            exemplar_features = self.roi_align(
                visual_features, exemplar_list, spatial_scale=1/8
            )
            # exemplar_features shape: (total_num_bboxes, 256)

            # Distribute embeddings back to batch_exemplars
            feature_idx = 0
            for sample_idx in range(len(batch_data_samples)):
                num_exemplars = num_exemplars_per_sample[sample_idx]
                if num_exemplars > 0:
                    # Get the labels and embeddings for this sample
                    bboxes = batch_data_samples[sample_idx].gt_instances.bboxes
                    labels = batch_data_samples[sample_idx].gt_instances.labels
                    label_to_count = batch_exemplar_counts[sample_idx]
                    bboxes_per_label_used = defaultdict(int)

                    # Iterate through bboxes in the same order as before
                    local_idx = 0
                    for bbox, label in zip(bboxes, labels):
                        label_item = label.item()
                        max_for_this_label = label_to_count.get(label_item, 0)
                        if bboxes_per_label_used[label_item] < max_for_this_label:
                            # This bbox was included, so add its embedding
                            batch_exemplars[sample_idx][label_item]['embedding'].append(
                                exemplar_features[feature_idx + local_idx]
                            )
                            bboxes_per_label_used[label_item] += 1
                            local_idx += 1

                    feature_idx += num_exemplars

            # Convert lists to tensors for each label
            for exemplars in batch_exemplars:
                for label in exemplars:
                    exemplars[label]['bboxes'] = torch.stack(exemplars[label]['bboxes'])
                    if exemplars[label]['embedding']:
                        exemplars[label]['embedding'] = torch.stack(exemplars[label]['embedding'])
                    else:
                        exemplars[label]['embedding'] = torch.empty(
                            (0, visual_features.shape[1]), device=visual_features.device
                        )

        return batch_exemplars

    def determine_number_of_exemplar_tokens_to_use(self, batch_data_samples, max_exemplars_per_label=10):
        """
        Determine how many exemplar tokens to use for each label in each sample.

        Args:
            batch_data_samples: List of data samples
            max_exemplars_per_label: Maximum number of exemplars per label

        Returns:
            List of dicts mapping label -> num_exemplars for each sample
        """
        batch_exemplar_counts = []

        for data_sample in batch_data_samples:
            labels = data_sample.gt_instances.labels
            label_to_count = {}

            if len(labels) > 0:
                unique_labels, counts = labels.unique(return_counts=True)

                for label, count in zip(unique_labels, counts):
                    label_item = label.item()
                    # Use min(max_exemplars_per_label, count) exemplars
                    max_tokens = min(max_exemplars_per_label, count.item())
                    num_tokens = max_tokens
                    label_to_count[label_item] = num_tokens

            batch_exemplar_counts.append(label_to_count)

        return batch_exemplar_counts

    def append_visual_token_placeholders_to_text_prompts(self, text_prompts, num_visual_exemplar_tokens_per_label):
        """
        Append visual token placeholders (*) to text prompts based on the number of exemplar tokens per label.

        Args:
            text_prompts: List of text prompts (tuples of strings), one per sample in batch
            num_visual_exemplar_tokens_per_label: List of dicts (one per sample), each dict maps label -> num_tokens

        Returns:
            new_text_prompts: List of text prompts with * appended to labels that have visual exemplar tokens
        """
        new_text_prompts = []
        for i, text_prompt in enumerate(text_prompts):
            text_prompt = list(text_prompt)
            for label, num_tokens in num_visual_exemplar_tokens_per_label[i].items():
                for _ in range(num_tokens):
                    text_prompt[label] = text_prompt[label] + '*'
            new_text_prompts.append(tuple(text_prompt))

        return new_text_prompts


# =========================================================================
# Standalone utility functions for testing/debugging
# =========================================================================

def load_data():
    """Load test data from pickle file."""
    import pickle
    with open('/mnt/d/shubham/codes/mmdetection/data.pkl', 'rb') as f:
        data = pickle.load(f)

    visual_features = data['visual_features']
    text_dict = data['text_dict']
    batch_data_samples = data['batch_data_samples']
    return visual_features, text_dict, batch_data_samples


def main():
    """Test the few-shot functionality with sample data."""
    visual_features, text_dict, batch_data_samples = load_data()
    print("Visual Features Shape:", visual_features.shape)
    print("Text Dict Keys:", text_dict.keys())
    print("Batch Data Samples Length:", len(batch_data_samples))

    # Step 1: Determine how many exemplar tokens to use per label
    batch_exemplar_counts = FewShotGroundingDINO.determine_number_of_exemplar_tokens_to_use(
        batch_data_samples
    )
    print("\nBatch Exemplar Counts:", batch_exemplar_counts)

    # Step 2: Extract exemplar embeddings from visual features
    batch_exemplars = FewShotGroundingDINO.extract_exemplar_tokens(
        visual_features, batch_data_samples, batch_exemplar_counts
    )
    print("\nBatch Exemplars extracted")
    for idx, exemplars in enumerate(batch_exemplars):
        print(f"  Sample {idx}: {len(exemplars)} labels with exemplars")
        for label, data in exemplars.items():
            print(f"    Label {label}: {data['embedding'].shape[0]} exemplars")

    # Step 3: Create text prompts with * placeholders
    text_prompts = []
    for sample_idx, exemplar_counts in enumerate(batch_exemplar_counts):
        # Get class names from data_sample
        num_classes = len(batch_data_samples[sample_idx].gt_instances.labels.unique())
        prompt = []
        for label_idx in range(num_classes):
            class_name = f"class{label_idx}"
            num_stars = exemplar_counts.get(label_idx, 0)
            prompt.append(class_name + '*' * num_stars)
        text_prompts.append(tuple(prompt))

    print("\nText Prompts with * placeholders:")
    for idx, prompt in enumerate(text_prompts):
        print(f"  Sample {idx}: {prompt}")

    # Step 4: Replace * token embeddings with visual exemplar embeddings
    modified_text_dict = FewShotGroundingDINO.replace_visual_token_placeholders_with_exemplar_embeddings(
        text_dict, batch_exemplars, text_prompts
    )

    print("\nOriginal text_dict['embedded'] shape:", text_dict['embedded'].shape)
    print("Modified text_dict['embedded'] shape:", modified_text_dict['embedded'].shape)
    print("\nVisual token positions replaced with exemplar embeddings!")

    # Check which positions were modified
    print("\nVisual token mask (True = * token):")
    print(text_dict['visual_token_mask'])


if __name__ == "__main__":
    main()
