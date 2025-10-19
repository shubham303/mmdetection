# Copyright (c) OpenMMLab. All rights reserved.
from collections import defaultdict
from typing import Union

import torch
from torch import Tensor
from torch import nn
import random
from mmdet.registry import MODELS
from mmdet.structures import SampleList
from .grounding_dino import GroundingDINO
from .glip import (create_positive_map_label_to_token,
                   run_ner)



def create_positive_map(tokenized,
                        tokens_positive: list,
                        max_num_entities: int = 256) -> Tensor:
    """construct a map such that positive_map[i,j] = True
    if box i is associated to token j

    Args:
        tokenized: The tokenized input.
        tokens_positive (list): A list of token ranges
            associated with positive boxes.
        max_num_entities (int, optional): The maximum number of entities.
            Defaults to 256.

    Returns:
        torch.Tensor: The positive map.

    Raises:
        Exception: If an error occurs during token-to-char mapping.

    Note:
        This function is same as function in glip.py but, it does not normalize each row to sum to 1.
        Argument is , we are using sigmoid for classification, so no need to normalize.
    """
    positive_map = torch.zeros((len(tokens_positive), max_num_entities),
                               dtype=torch.float)

    for j, tok_list in enumerate(tokens_positive):
        for (beg, end) in tok_list:
            try:
                beg_pos = tokenized.char_to_token(beg)   # refer huggingface explnation fr char_to_token function
                end_pos = tokenized.char_to_token(end - 1)
            except Exception as e:
                print('beg:', beg, 'end:', end)
                print('token_positive:', tokens_positive)
                raise e
            if beg_pos is None:
                try:
                    beg_pos = tokenized.char_to_token(beg + 1)  # this method gives the index of token which contains the char at position beg+1. e.g if you tokenize "a tall building", and tokenized value is [a, tall, building] , then token index of t would be 1 the char index of t=2 and its corresponding token index is 1
                    if beg_pos is None:
                        beg_pos = tokenized.char_to_token(beg + 2)
                except Exception:
                    beg_pos = None
            if end_pos is None:
                try:
                    end_pos = tokenized.char_to_token(end - 2)
                    if end_pos is None:
                        end_pos = tokenized.char_to_token(end - 3)
                except Exception:
                    end_pos = None
            if beg_pos is None or end_pos is None:
                continue

            assert beg_pos is not None and end_pos is not None
            positive_map[j, beg_pos:end_pos + 1].fill_(1)
        
    return positive_map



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
                 max_exemplars_per_object: int = 5,
                 sampling_rate: float = 0.3,
                 visual_embed_dim: int = 256,
                 num_outs: int = 4,
                 text_dropout_rate: float = 0.0,
                 visual_only_rate: float = 0.0,
                 compile: bool = False,
                 **kwargs) -> None:
        """
        Args:
            max_exemplars_per_object: Maximum number of exemplars to use per object/label
            sampling_rate: Sampling rate for selecting exemplars (0.0 to 1.0)
            visual_embed_dim: Dimension of visual embeddings
            num_outs: Number of feature map outputs from neck
            text_dropout_rate: Probability of removing text labels that are not in GT (0.0 to 1.0)
            visual_only_rate: Probability of making a label visual-only (asterisks only) (0.0 to 1.0)
            *args, **kwargs: Arguments passed to parent GroundingDINO class
        """
        self.max_exemplars_per_object = max_exemplars_per_object
        self.sampling_rate = sampling_rate
        self.visual_embed_dim = visual_embed_dim
        self.num_outs = num_outs
        self.text_dropout_rate = text_dropout_rate
        self.visual_only_rate = visual_only_rate
        self.compile = compile
        super().__init__(*args, **kwargs)

        self.feature_map_proj = nn.Conv2d(
            self.visual_embed_dim * self.num_outs,
            self.visual_embed_dim,
            kernel_size=1
        )

    def init_weights(self) -> None:
        """Initialize weights for FewShotGroundingDINO."""
        # Initialize parent weights first
        super().init_weights()

        # Initialize few-shot specific weights
        # Xavier uniform initialization for feature projection layer
        nn.init.xavier_uniform_(self.feature_map_proj.weight)
        nn.init.constant_(self.feature_map_proj.bias, 0)

    def loss(self,
             batch_inputs: Tensor,
             batch_data_samples: SampleList) -> Union[dict, list]:

        """Compute losses with visual exemplar support.

        Args:
            batch_inputs: Input images (B, C, H, W)
            batch_data_samples: List of data samples containing GT and text prompts
                               Text prompts should already have * tokens appended by dataset pipeline

        Returns:
            Dictionary of losses
        """
        # Text prompts already have * tokens appended from dataset pipeline
        text_prompts = [
            data_samples.text for data_samples in batch_data_samples
        ]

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
            new_text_prompts = []
            for token_positive, text_prompt, gt_label in zip(
                    tokens_positive, text_prompts, gt_labels):
                # Convert tuple of labels to string format: "label1 . label2 . "
                caption_string = ''.join([word + '. ' for word in text_prompt])
                tokenized = self.language_model.tokenizer(
                    [caption_string],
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
                new_text_prompts.append(caption_string)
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
        # Exemplars are already selected by dataset pipeline
        batch_exemplars = self.extract_exemplar_tokens(
            combined_feature, batch_data_samples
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

    def predict(self,
                batch_inputs: Tensor,
                batch_data_samples: SampleList,
                rescale: bool = True) -> SampleList:
        """Predict results with visual exemplar support.

        Args:
            batch_inputs: Input images (B, C, H, W)
            batch_data_samples: List of data samples containing text prompts
                               Text prompts should already have * tokens appended by dataset pipeline
            rescale: Whether to rescale the results to original image size

        Returns:
            List of data samples with predicted instances
        """
        # Text prompts already have * tokens appended from dataset pipeline
        text_prompts = []
        for data_samples in batch_data_samples:
            text = data_samples.text
            if isinstance(text, str):
                text = text.split('.')
                text = tuple([t.strip() for t in text if t.strip()])
            text_prompts.append(text)

        # Process text prompts and create token positive maps
        tokens_positive_list = []
        tokenized_list = []
        token_positive_maps = []

        if 'tokens_positive' in batch_data_samples[0] and 0:
            # Use pre-defined tokens_positive
            tokens_positive = [
                data_samples.tokens_positive
                for data_samples in batch_data_samples
            ]
            gt_labels = [
                data_samples.gt_instances.labels
                for data_samples in batch_data_samples
            ]

            new_text_prompts = []
            for token_positive, text_prompt, gt_label in zip(
                    tokens_positive, text_prompts, gt_labels):
                # Convert tuple of labels to string format: "label1 . label2 . "
                caption_string = ''.join([word + '. ' for word in text_prompt])
                tokenized = self.language_model.tokenizer(
                    [caption_string],
                    padding='max_length'
                    if self.language_model.pad_to_max else 'longest',
                    return_tensors='pt')
                new_tokens_positive = [
                    token_positive[label.item()] for label in gt_label
                ]
                positive_map_label_to_token, positive_map = self.get_positive_map(
                    tokenized, new_tokens_positive)
                token_positive_maps.append(positive_map_label_to_token)
                tokens_positive_list.append(token_positive)
                tokenized_list.append(tokenized)
                new_text_prompts.append(caption_string)
        else:
            # Generate tokens_positive from text prompts
            new_text_prompts = []
            for text_prompt in text_prompts:
                tokenized, caption_string, tokens_positive, _ = \
                    self.get_tokens_and_prompts(text_prompt, True)
                positive_map_label_to_token, positive_map = self.get_positive_map(
                    tokenized, tokens_positive)
                token_positive_maps.append(positive_map_label_to_token)
                tokens_positive_list.append(tokens_positive)
                tokenized_list.append(tokenized)
                new_text_prompts.append(caption_string)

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
        # Exemplars are already selected by dataset pipeline
        batch_exemplars = self.extract_exemplar_tokens(
            combined_feature, batch_data_samples
        )

        # Replace * token embeddings with visual exemplar embeddings
        text_dict = self.replace_visual_token_placeholders_with_exemplar_embeddings(
            text_dict, batch_exemplars, text_prompts, tokens_positive_list, tokenized_list
        )

        # Assign token positive maps to data samples
        for i, data_samples in enumerate(batch_data_samples):
            data_samples.token_positive_map = token_positive_maps[i]

        # Forward through transformer
        head_inputs_dict = self.forward_transformer(
            visual_features, text_dict, batch_data_samples
        )

        # Predict instances
        results_list = self.bbox_head.predict(
            **head_inputs_dict,
            rescale=rescale,
            batch_data_samples=batch_data_samples
        )

        # Get entities for label names
        entities = []
        for text_prompt in text_prompts:
            # Remove * characters to get clean entity names
            entity_names = [label.replace('*', '') for label in text_prompt]
            entities.append(entity_names)

        # Assign predictions to data samples with label names
        for data_sample, pred_instances, entity in zip(
                batch_data_samples, results_list, entities):
            if len(pred_instances) > 0:
                label_names = []
                for labels in pred_instances.labels:
                    if labels >= len(entity):
                        label_names.append('unobject')
                    else:
                        label_names.append(entity[labels])
                # for visualization
                pred_instances.label_names = label_names
            data_sample.pred_instances = pred_instances

        return batch_data_samples

    # =========================================================================
    # Few-Shot Specific Methods
    # =========================================================================

    def get_positive_map(self, tokenized, tokens_positive):
        positive_map = create_positive_map(
            tokenized,
            tokens_positive,
            max_num_entities=self.bbox_head.cls_branches[
                self.decoder.num_layers].max_text_len)
        positive_map_label_to_token = create_positive_map_label_to_token(
            positive_map, plus=1)
        return positive_map_label_to_token, positive_map


    def randomize_text_prompts_for_training(
        self,
        text_prompts: list[tuple[str]],
        gt_labels: list[Tensor]
    ) -> tuple[list[tuple[str]], list[dict[int, int]]]:
        """Randomize text prompts during training for data augmentation.

        This function performs two types of randomization:
        1. Text dropout: Remove labels that are NOT in the ground truth
        2. Visual-only: Replace some label text with only asterisks (visual exemplars only)

        Args:
            text_prompts: List of text prompt tuples, one per sample (e.g., [('cat**', 'dog*', ...)])
            gt_labels: List of ground truth label tensors, one per sample

        Returns:
            - randomized_text_prompts: Modified text prompts
            - label_mappings: List of dicts mapping original label indices to new indices
                             (needed because removing labels changes indices)
        """
        randomized_text_prompts = []
        label_mappings = []

        for text_prompt, gt_label in zip(text_prompts, gt_labels):
            # Get unique GT labels for this sample
            gt_label_set = set(gt_label.tolist())

            # Build new text prompt and mapping
            new_text_prompt = []
            old_to_new_mapping = {}

            for old_idx, label_text in enumerate(text_prompt):
                is_in_gt = old_idx in gt_label_set

                if not is_in_gt:
                    # Label NOT in GT: randomly drop it with text_dropout_rate
                    if random.random() < self.text_dropout_rate:
                        # Skip this label (remove from text prompt)
                        continue

                # Label is kept - decide if it should be visual-only
                if is_in_gt and random.random() < self.visual_only_rate:
                    # Make it visual-only: extract only asterisks
                    asterisks = ''.join([c for c in label_text if c == '*'])
                    if asterisks:  # Only if there are asterisks
                        new_label_text = asterisks
                    else:
                        # If no asterisks, keep original (can't make it visual-only)
                        new_label_text = label_text
                else:
                    # Keep original label text
                    new_label_text = label_text

                # Add to new prompt and create mapping
                new_idx = len(new_text_prompt)
                old_to_new_mapping[old_idx] = new_idx
                new_text_prompt.append(new_label_text)

            randomized_text_prompts.append(tuple(new_text_prompt))
            label_mappings.append(old_to_new_mapping)

        return randomized_text_prompts, label_mappings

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

                # Check if we have exemplars for this label
                if label_idx not in exemplars:
                    # This shouldn't happen if pipeline is correct, but handle gracefully
                    print(f"Warning: No exemplars found for label_idx {label_idx} despite having {num_stars} * tokens")
                    continue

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
                exemplar_embeddings = exemplars[label_idx]['embedding']  # (num_exemplars, embed_dim)

                # Ensure we have enough exemplar embeddings
                if len(exemplar_embeddings) != len(visual_token_positions):
                    print(f"Warning: Mismatch between num exemplars ({len(exemplar_embeddings)}) "
                          f"and num visual tokens ({len(visual_token_positions)}) for label {label_idx}")
                    # Use minimum to avoid index errors
                    n = min(len(exemplar_embeddings), len(visual_token_positions))
                    visual_token_positions = visual_token_positions[:n]

                for i, token_pos in enumerate(visual_token_positions):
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
            output_size=(1,1),
            spatial_scale=spatial_scale,
            aligned=True
        ).squeeze() 

        return exemplar_features

    def extract_exemplar_tokens(self, visual_features, batch_data_samples: SampleList):
        """
        Use roi_align to extract exemplar tokens from visual features.

        This method now works with pre-selected exemplars from the dataset pipeline.
        The exemplars are already selected and stored in data_sample.few_shot_exemplars.

        Args:
            visual_features: (B, C, H, W) - feature map from backbone/FPN
            batch_data_samples: List of data samples containing few_shot_exemplars

        Returns:
            batch_exemplars: List of dicts containing bboxes and embeddings for each label
                            Each dict maps label -> {'bboxes': (N, 4), 'embedding': (N, 256)}
        """
        batch_exemplars = []
        all_bboxes = []
        all_sample_indices = []
        all_labels = []

        # Collect pre-selected exemplars from each sample
        for sample_idx, data_sample in enumerate(batch_data_samples):
            # Get pre-computed few-shot exemplars from dataset
            if hasattr(data_sample, 'few_shot_exemplars'):
                exemplar_bboxes = data_sample.few_shot_exemplars.bboxes
                exemplar_labels = data_sample.few_shot_exemplars.labels

                # Handle BaseBoxes type (convert to tensor if needed)
                from mmdet.structures.bbox import BaseBoxes
                if isinstance(exemplar_bboxes, BaseBoxes):
                    exemplar_bboxes = exemplar_bboxes.tensor

                # Ensure on correct device
                if not isinstance(exemplar_bboxes, torch.Tensor):
                    exemplar_bboxes = torch.as_tensor(exemplar_bboxes, device=visual_features.device)
                else:
                    exemplar_bboxes = exemplar_bboxes.to(visual_features.device)

                if not isinstance(exemplar_labels, torch.Tensor):
                    exemplar_labels = torch.as_tensor(exemplar_labels, device=visual_features.device, dtype=torch.long)
                else:
                    exemplar_labels = exemplar_labels.to(visual_features.device)
            else:
                # Fallback: no exemplars
                exemplar_bboxes = torch.empty((0, 4), device=visual_features.device)
                exemplar_labels = torch.empty(0, dtype=torch.long, device=visual_features.device)

            if len(exemplar_bboxes) > 0:
                all_bboxes.append(exemplar_bboxes)
                all_sample_indices.extend([sample_idx] * len(exemplar_bboxes))
                all_labels.append(exemplar_labels)
            else:
                all_bboxes.append(torch.empty((0, 4), device=visual_features.device))

            # Initialize empty exemplar dict for this sample
            batch_exemplars.append(defaultdict(lambda: {'bboxes': [], 'embedding': []}))

        # Perform ROI align if there are any exemplars
        if sum(len(b) for b in all_bboxes) > 0:
            # Extract features for all bboxes at once
            exemplar_features = self.roi_align(
                visual_features, all_bboxes, spatial_scale=1/8
            )  # (total_num_exemplars, C)

            # Concatenate all labels
            all_labels_cat = torch.cat(all_labels) if all_labels else torch.empty(0, dtype=torch.long)
            all_bboxes_cat = torch.cat([b for b in all_bboxes if len(b) > 0])

            # Distribute features back to samples, organized by label
            for feat_idx, (sample_idx, bbox, label) in enumerate(
                zip(all_sample_indices, all_bboxes_cat, all_labels_cat)
            ):
                label_item = label.item()
                batch_exemplars[sample_idx][label_item]['bboxes'].append(bbox)
                batch_exemplars[sample_idx][label_item]['embedding'].append(exemplar_features[feat_idx])

        # Convert lists to tensors - only include labels that have exemplars
        for sample_idx in range(len(batch_data_samples)):
            exemplars_dict = {}
            for label, data in batch_exemplars[sample_idx].items():
                if data['bboxes']:
                    exemplars_dict[label] = {
                        'bboxes': torch.stack(data['bboxes']),
                        'embedding': torch.stack(data['embedding'])
                    }
                # Skip labels with no exemplars - don't add empty entries
            batch_exemplars[sample_idx] = exemplars_dict

        return batch_exemplars

    def determine_number_of_exemplar_tokens_to_use(self, batch_data_samples, max_exemplars_per_object=10, training: bool = False):
        """
        Determine how many exemplar tokens to use for each label in each sample.

        Args:
            batch_data_samples: List of data samples
            max_exemplars_per_object: Maximum number of exemplars per object/label
            training: Whether in training mode (randomization happens only during training)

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
                    # Use sampling_rate to determine percentage of available exemplars
                    max_tokens = min(max_exemplars_per_object, int(count.item() * self.sampling_rate))
                    # Ensure at least 1 token to keep feature_map_proj in computational graph
                    max_tokens = max(1, max_tokens)
                    # Randomize number of tokens only during training
                    if training:
                        num_tokens = random.randint(0, max_tokens)
                    else:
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
    
    def load_state_dict(self, state_dict, strict: bool = True):
        """Load state dict with automatic handling of architecture differences.
        
        This method intelligently handles:
        1. Loading GroundingDINO weights (missing feature_map_proj)
        2. Loading FewShotGroundingDINO weights (all params present)
        3. Partial loading scenarios
        
        Args:
            state_dict: State dictionary to load
            strict: Whether to strictly enforce key matching. If True and only
                    FewShot-specific layers are missing, will automatically 
                    switch to non-strict mode.
        """
        model_keys = set(self.state_dict().keys())
        checkpoint_keys = set(state_dict.keys())
        
        missing_keys = model_keys - checkpoint_keys
        unexpected_keys = checkpoint_keys - model_keys
        
        # Define keys specific to FewShotGroundingDINO
        fewshot_specific_keys = {
            'feature_map_proj.weight',
            'feature_map_proj.bias'
        }
        
        # Check if we're loading a base GroundingDINO checkpoint
        is_base_model = missing_keys == fewshot_specific_keys and not unexpected_keys
        
        if is_base_model:
            print("=" * 60)
            print("Loading GroundingDINO checkpoint into FewShotGroundingDINO")
            print(f"Randomly initializing few-shot specific layers: {fewshot_specific_keys}")
            print("=" * 60)
            strict = False
        elif missing_keys or unexpected_keys:
            if strict:
                print(f"Warning: Key mismatch detected:")
                if missing_keys:
                    print(f"  Missing keys: {missing_keys}")
                if unexpected_keys:
                    print(f"  Unexpected keys: {unexpected_keys}")
        
        return super().load_state_dict(state_dict, strict=strict)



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
