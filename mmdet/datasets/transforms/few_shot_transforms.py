# Copyright (c) OpenMMLab. All rights reserved.
import random
from typing import Dict, Optional

import numpy as np
from mmcv.transforms.base import BaseTransform

from mmdet.registry import TRANSFORMS


@TRANSFORMS.register_module()
class PrepareFewShotExemplars(BaseTransform):
    """Prepare few-shot exemplars from ground truth instances.

    This transform selects a subset of ground truth bounding boxes to serve as
    visual exemplars for few-shot learning. During training, it randomly samples
    exemplars; during inference/validation, it uses deterministic selection.

    The selected exemplars are stored in results['few_shot_exemplars'] and will
    be later packed into data_samples.few_shot_exemplars by PackDetInputs.

    Args:
        max_exemplars_per_object (int): Maximum number of exemplars per class.
            Defaults to 5.
        sampling_rate (float): Percentage of available instances to sample from
            (0.0 to 1.0). For example, if a class has 10 instances and
            sampling_rate=0.3, we can select up to 3 exemplars. Defaults to 0.3.
        training (bool): Whether in training mode. If True, randomly samples
            exemplars; if False, uses deterministic selection. Defaults to True.
        min_exemplars (int): Minimum number of exemplars per class (if available).
            Defaults to 1.

    Required Keys:
        - gt_bboxes_labels (np.ndarray): Ground truth labels
        - gt_bboxes (np.ndarray): Ground truth bounding boxes

    Added Keys:
        - few_shot_exemplars (dict): Dictionary containing:
            - 'labels': np.ndarray of shape [N] - label ID for each exemplar
            - 'bboxes': np.ndarray of shape [N, 4] - bbox for each exemplar
            - 'label_to_count': dict mapping label_id -> count
    """

    def __init__(
        self,
        max_exemplars_per_object: int = 5,
        sampling_rate: float = 0.3,
        training: bool = True,
        min_exemplars: int = 1,
    ) -> None:
        self.max_exemplars_per_object = max_exemplars_per_object
        self.sampling_rate = sampling_rate
        self.training = training
        self.min_exemplars = min_exemplars

    def determine_exemplar_counts(
        self,
        labels: np.ndarray,
    ) -> Dict[int, int]:
        """Determine how many exemplars to use for each label.

        Args:
            labels: Array of label IDs

        Returns:
            Dictionary mapping label_id -> num_exemplars_to_select
        """
        if len(labels) == 0:
            return {}

        unique_labels, counts = np.unique(labels, return_counts=True)
        label_to_count = {}

        for label, count in zip(unique_labels, counts):
            label_item = int(label)

            # Calculate max tokens based on sampling rate
            max_tokens = min(
                self.max_exemplars_per_object,
                int(count * self.sampling_rate)
            )
            # Ensure at least min_exemplars
            max_tokens = max(self.min_exemplars, max_tokens)

            # During training, randomly select number of exemplars
            # During inference, use maximum available
            if self.training:
                num_tokens = random.randint(0, max_tokens)
            else:
                num_tokens = max_tokens

            label_to_count[label_item] = num_tokens

        return label_to_count

    def sample_exemplars(
        self,
        bboxes,
        labels: np.ndarray,
        exemplar_counts: Dict[int, int],
    ) -> tuple:
        """Sample exemplars from ground truth instances.

        Args:
            bboxes: Bounding boxes - can be BaseBoxes or np.ndarray [N, 4]
            labels: Array of label IDs [N]
            exemplar_counts: Dict mapping label_id -> num_exemplars_to_select

        Returns:
            Tuple of (selected_bboxes, selected_labels)
            selected_bboxes will be same type as input bboxes
        """
        if len(labels) == 0:
            # Return empty in same format as input
            from mmdet.structures.bbox import BaseBoxes
            if isinstance(bboxes, BaseBoxes):
                # Return empty BaseBoxes of same type
                return bboxes[:0], np.zeros(0, dtype=labels.dtype)
            else:
                return np.zeros((0, 4), dtype=bboxes.dtype), np.zeros(0, dtype=labels.dtype)

        # Randomly shuffle indices during training, deterministic during inference
        if self.training:
            indices = np.random.permutation(len(bboxes))
        else:
            indices = np.arange(len(bboxes))

        # Select exemplars per label
        selected_indices = []
        label_counts = {}

        for idx in indices:
            label_item = int(labels[idx])
            max_for_label = exemplar_counts.get(label_item, 0)

            if label_counts.get(label_item, 0) < max_for_label:
                selected_indices.append(idx)
                label_counts[label_item] = label_counts.get(label_item, 0) + 1

        # Gather selected bboxes and labels
        if len(selected_indices) > 0:
            selected_indices = np.array(selected_indices)
            # Index using the indices - works for both BaseBoxes and numpy arrays
            selected_bboxes = bboxes[selected_indices]
            selected_labels = labels[selected_indices]
        else:
            # Return empty in same format as input
            from mmdet.structures.bbox import BaseBoxes
            if isinstance(bboxes, BaseBoxes):
                selected_bboxes = bboxes[:0]
            else:
                selected_bboxes = np.zeros((0, 4), dtype=bboxes.dtype)
            selected_labels = np.zeros(0, dtype=labels.dtype)

        return selected_bboxes, selected_labels

    def transform(self, results: dict) -> dict:
        """Transform function to prepare few-shot exemplars.

        Args:
            results: Result dict from previous transforms

        Returns:
            Updated results dict with 'few_shot_exemplars' added
        """
        # Get ground truth data
        bboxes = results.get('gt_bboxes', np.zeros((0, 4)))
        labels = results.get('gt_bboxes_labels', np.zeros(0, dtype=np.int64))

        # Determine how many exemplars per label
        exemplar_counts = self.determine_exemplar_counts(labels)

        # Sample exemplars
        exemplar_bboxes, exemplar_labels = self.sample_exemplars(
            bboxes, labels, exemplar_counts
        )

        # Store in results
        results['few_shot_exemplars'] = {
            'bboxes': exemplar_bboxes,
            'labels': exemplar_labels,
            'label_to_count': exemplar_counts,
        }

        return results

    def __repr__(self) -> str:
        repr_str = self.__class__.__name__
        repr_str += f'(max_exemplars_per_object={self.max_exemplars_per_object}, '
        repr_str += f'sampling_rate={self.sampling_rate}, '
        repr_str += f'training={self.training}, '
        repr_str += f'min_exemplars={self.min_exemplars})'
        return repr_str


@TRANSFORMS.register_module()
class AppendVisualTokensToText(BaseTransform):
    """Append visual token placeholders (*) to text prompts based on exemplar counts.

    This transform modifies the text prompts by appending asterisk (*) characters
    to each label. The number of asterisks corresponds to the number of visual
    exemplars that will be used for that label.

    For example, if 'cat' has 2 exemplars, the text becomes 'cat**'.

    Args:
        None

    Required Keys:
        - text (tuple): Tuple of class names
        - few_shot_exemplars (dict): Dict containing 'label_to_count'

    Modified Keys:
        - text (tuple): Text prompts with * appended
    """

    def transform(self, results: dict) -> dict:
        """Transform function to append visual tokens to text prompts.

        Args:
            results: Result dict from previous transforms

        Returns:
            Updated results dict with modified 'text' field
        """
        # Get text prompts and exemplar counts
        text_prompt = results.get('text', ())
        few_shot_exemplars = results.get('few_shot_exemplars', {})
        label_to_count = few_shot_exemplars.get('label_to_count', {})

        if not text_prompt or not label_to_count:
            # No text or no exemplars, return as is
            return results

        # Convert tuple to list for modification
        text_prompt = list(text_prompt)

        # Append * tokens to each label based on exemplar count
        for label_idx, num_tokens in label_to_count.items():
            if label_idx < len(text_prompt):
                text_prompt[label_idx] = text_prompt[label_idx] + ('*' * num_tokens)

        # Convert back to tuple
        results['text'] = tuple(text_prompt)

        return results

    def __repr__(self) -> str:
        return self.__class__.__name__ + '()'


@TRANSFORMS.register_module()
class RandomizeTextPrompts(BaseTransform):
    """Randomize text prompts during training for data augmentation.

    This transform performs two types of randomization:
    1. Text dropout: Remove labels that are NOT in the ground truth
    2. Visual-only: Replace some label text with only asterisks (visual exemplars only)

    This should be applied AFTER AppendVisualTokensToText so that asterisks are
    already added to the text prompts.

    Args:
        text_dropout_rate (float): Probability of removing labels NOT in GT.
            Defaults to 0.0 (no dropout).
        visual_only_rate (float): Probability of making a GT label visual-only
            (asterisks only). Defaults to 0.0 (no visual-only).
        training (bool): Whether in training mode. Randomization only happens
            during training. Defaults to True.

    Required Keys:
        - text (tuple): Tuple of class names (with asterisks already appended)
        - gt_bboxes_labels (np.ndarray): Ground truth labels

    Modified Keys:
        - text (tuple): Randomized text prompts
        - tokens_positive_updated (bool): Flag indicating that token mappings need update
    """

    def __init__(
        self,
        text_dropout_rate: float = 0.0,
        visual_only_rate: float = 0.0,
        training: bool = True,
    ) -> None:
        self.text_dropout_rate = text_dropout_rate
        self.visual_only_rate = visual_only_rate
        self.training = training

    def transform(self, results: dict) -> dict:
        """Transform function to randomize text prompts.

        Args:
            results: Result dict from previous transforms

        Returns:
            Updated results dict with randomized 'text' field
        """
        # Only randomize during training
        if not self.training:
            return results

        # Get text prompts and ground truth labels
        text_prompt = results.get('text', ())
        gt_labels = results.get('gt_bboxes_labels', np.zeros(0, dtype=np.int64))

        if not text_prompt or len(gt_labels) == 0:
            return results

        # Get unique GT labels for this sample
        gt_label_set = set(gt_labels.tolist())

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

        # Update results
        results['text'] = tuple(new_text_prompt)

        # Update ground truth labels to reflect new indices
        if len(old_to_new_mapping) != len(text_prompt):
            # Some labels were dropped, need to remap gt_labels
            new_gt_labels = []
            for label in gt_labels:
                if label.item() in old_to_new_mapping:
                    new_gt_labels.append(old_to_new_mapping[label.item()])
            results['gt_bboxes_labels'] = np.array(new_gt_labels, dtype=np.int64)

        return results

    def __repr__(self) -> str:
        repr_str = self.__class__.__name__
        repr_str += f'(text_dropout_rate={self.text_dropout_rate}, '
        repr_str += f'visual_only_rate={self.visual_only_rate}, '
        repr_str += f'training={self.training})'
        return repr_str


@TRANSFORMS.register_module()
class LoadManualFewShotExemplars(BaseTransform):
    """Load manually provided few-shot exemplars for inference.

    This transform is used during inference when users want to provide their own
    exemplar bounding boxes rather than using ground truth.

    Args:
        exemplars (dict): Dictionary mapping class_name -> list of bboxes.
            Each bbox is [x1, y1, x2, y2] in absolute coordinates.
            Example: {'cat': [[10, 20, 50, 60], [100, 120, 150, 180]], 'dog': [[200, 210, 250, 260]]}

    Required Keys:
        - text (tuple): Tuple of class names

    Added Keys:
        - few_shot_exemplars (dict): Dictionary containing:
            - 'labels': np.ndarray of shape [N] - label ID for each exemplar
            - 'bboxes': np.ndarray of shape [N, 4] - bbox for each exemplar
            - 'label_to_count': dict mapping label_id -> count
    """

    def __init__(self, exemplars: Optional[Dict[str, list]] = None) -> None:
        self.exemplars = exemplars or {}

    def transform(self, results: dict) -> dict:
        """Transform function to load manual exemplars.

        Args:
            results: Result dict from previous transforms

        Returns:
            Updated results dict with 'few_shot_exemplars' added
        """
        text_prompt = results.get('text', ())

        if not self.exemplars:
            # No exemplars provided, create empty structure
            results['few_shot_exemplars'] = {
                'bboxes': np.zeros((0, 4), dtype=np.float32),
                'labels': np.zeros(0, dtype=np.int64),
                'label_to_count': {},
            }
            return results

        # Build mapping from class name to label index
        class_to_idx = {class_name: idx for idx, class_name in enumerate(text_prompt)}

        # Collect all exemplars
        all_bboxes = []
        all_labels = []
        label_to_count = {}

        for class_name, bboxes in self.exemplars.items():
            if class_name not in class_to_idx:
                continue

            label_idx = class_to_idx[class_name]

            for bbox in bboxes:
                all_bboxes.append(bbox)
                all_labels.append(label_idx)

            label_to_count[label_idx] = len(bboxes)

        # Convert to arrays
        if all_bboxes:
            all_bboxes = np.array(all_bboxes, dtype=np.float32)
            all_labels = np.array(all_labels, dtype=np.int64)
        else:
            all_bboxes = np.zeros((0, 4), dtype=np.float32)
            all_labels = np.zeros(0, dtype=np.int64)

        results['few_shot_exemplars'] = {
            'bboxes': all_bboxes,
            'labels': all_labels,
            'label_to_count': label_to_count,
        }

        return results

    def __repr__(self) -> str:
        return self.__class__.__name__ + f'(exemplars={self.exemplars})'


@TRANSFORMS.register_module()
class AddTextPrompt(BaseTransform):
    """Add text prompt to results for inference.

    This transform is used during inference to add text prompts to the results
    dictionary, which will then be packed into data_samples by PackDetInputs.

    Args:
        text (tuple): Text prompts, e.g., ('cat', 'dog') or ('pipe',)

    Added Keys:
        - text (tuple): Text prompts
    """

    def __init__(self, text: tuple) -> None:
        self.text = text

    def transform(self, results: dict) -> dict:
        """Add text prompt to results.

        Args:
            results (dict): Result dict from loading pipeline.

        Returns:
            dict: Results with 'text' key added.
        """
        results['text'] = self.text
        return results

    def __repr__(self) -> str:
        return self.__class__.__name__ + f'(text={self.text})'
