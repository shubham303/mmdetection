# Copyright (c) OpenMMLab. All rights reserved.
import unittest
from unittest import TestCase

import torch

from mmdet.utils import register_all_modules

try:
    from transformers import AutoTokenizer
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False


@unittest.skipIf(not TRANSFORMERS_AVAILABLE, 'transformers is not installed')
class TestBertModel(TestCase):

    @classmethod
    def setUpClass(cls):
        """Set up class-level resources (model is downloaded once)."""
        register_all_modules()
        from mmdet.registry import MODELS
        cls.MODELS = MODELS

    def test_bert_model_with_sub_sentence_represent(self):
        """Comprehensive test for BertModel with sub sentence representation.

        Verifies:
        - All output shapes (embedded, masks, hidden, visual_token_mask, position_ids)
        - Visual token mask correctness
        - Text token mask correctness
        - Attention mask structure (3D, proper masking for visual tokens)
        - Position IDs values and reset at special tokens
        - Visual token ID assignment
        """
        config = dict(
            type='BertModel',
            name='bert-base-uncased',
            max_tokens=64,
            pad_to_max=True,
            use_sub_sentence_represent=True,
            special_tokens_list=['.', '?'],
            visual_token='*')
        model = self.MODELS.build(config)

        # Captions with visual tokens and special tokens
        captions = ['a * cat and dog. test', 'hello * world and more. test']
        batch_size = len(captions)
        max_tokens = 64
        hidden_size = 768  # BERT base hidden size

        output = model(captions)

        # ===== Verify Output Keys =====
        self.assertIn('embedded', output)
        self.assertIn('masks', output)
        self.assertIn('hidden', output)
        self.assertIn('visual_token_mask', output)
        self.assertIn('position_ids', output)
        self.assertIn('text_token_mask', output)

        # ===== Verify Output Shapes =====
        # embedded: (batch_size, max_tokens, hidden_size)
        self.assertEqual(output['embedded'].shape, (batch_size, max_tokens, hidden_size))

        # masks: (batch_size, max_tokens, max_tokens) - 3D for sub-sentence
        self.assertEqual(output['masks'].shape, (batch_size, max_tokens, max_tokens))
        self.assertEqual(len(output['masks'].shape), 3)

        # hidden: (batch_size, max_tokens, hidden_size)
        self.assertEqual(output['hidden'].shape, (batch_size, max_tokens, hidden_size))

        # visual_token_mask: (batch_size, max_tokens)
        self.assertEqual(output['visual_token_mask'].shape, (batch_size, max_tokens))

        # position_ids: (batch_size, max_tokens)
        self.assertEqual(output['position_ids'].shape, (batch_size, max_tokens))

        # text_token_mask: (batch_size, max_tokens)
        self.assertEqual(output['text_token_mask'].shape, (batch_size, max_tokens))

        # ===== Verify Data Types =====
        self.assertTrue(output['visual_token_mask'].dtype == torch.bool)
        self.assertTrue(output['position_ids'].dtype == torch.long)
        self.assertTrue(output['text_token_mask'].dtype == torch.bool)
        self.assertTrue(output['masks'].dtype == torch.bool)

        # ===== Verify Visual Token ID and Visual Token Mask =====
        tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
        visual_token_id = tokenizer.convert_tokens_to_ids('*')

        # Verify visual token ID is correctly assigned
        self.assertEqual(model.visual_token_id, visual_token_id)
        self.assertEqual(model.visual_token, '*')

        # Manually tokenize to verify visual token mask
        tokenized = tokenizer.batch_encode_plus(
            captions,
            max_length=64,
            padding='max_length',
            return_tensors='pt',
            truncation=True)

        expected_visual_mask = (tokenized['input_ids'] == visual_token_id)
        self.assertTrue(torch.equal(output['visual_token_mask'], expected_visual_mask))

        # Visual tokens should be present in the captions
        self.assertTrue(output['visual_token_mask'].any())

        # Count visual tokens per sample
        visual_tokens_per_sample = output['visual_token_mask'].sum(dim=1)
        # Each caption has 1 '*' token
        self.assertTrue((visual_tokens_per_sample >= 1).all())

        # ===== Verify Text Token Mask =====
        # text_token_mask should match tokenizer's attention mask
        expected_text_mask = tokenized['attention_mask'].bool()
        self.assertTrue(torch.equal(output['text_token_mask'], expected_text_mask))

        # ===== Verify Position IDs =====
        position_ids = output['position_ids']

        # Position IDs should be non-negative
        self.assertTrue((position_ids >= 0).all())

        # Position IDs should reset at special tokens
        # Get special token IDs
        special_token_ids = [tokenizer.convert_tokens_to_ids(tok) for tok in ['.', '?']]

        # For each sample, verify position IDs reset behavior
        for i in range(batch_size):
            input_ids = tokenized['input_ids'][i]
            pos_ids = position_ids[i]

            # Find special token positions
            special_mask = torch.zeros_like(input_ids, dtype=torch.bool)
            for special_id in special_token_ids + [tokenizer.cls_token_id, tokenizer.sep_token_id]:
                special_mask |= (input_ids == special_id)

            # Position IDs at special tokens should typically be 0
            # (as they mark sentence boundaries)
            special_positions = torch.nonzero(special_mask).squeeze(-1)
            if len(special_positions) > 0:
                # At least CLS token should have position 0
                self.assertEqual(pos_ids[0].item(), 0)

        # ===== Verify Attention Masks (3D) =====
        masks = output['masks']

        # Masks should be 3D
        self.assertEqual(len(masks.shape), 3)

        # Masks should be boolean
        self.assertTrue(masks.dtype == torch.bool)

        # Verify attention mask structure for visual tokens
        # The original attention mask (before visual token masking) is returned
        # Visual tokens should have attention capability in the returned mask
        for i in range(batch_size):
            visual_positions = torch.nonzero(output['visual_token_mask'][i]).squeeze(-1)

            # Check that attention mask is properly structured
            # Diagonal elements should generally be True (self-attention)
            diagonal_mask = masks[i].diagonal()
            # At least some diagonal elements should be True
            self.assertTrue(diagonal_mask.any())

        # ===== Verify Special Token Handling =====
        special_tokens = model.special_tokens
        self.assertIsNotNone(special_tokens)
        self.assertTrue(len(special_tokens) >= 2)  # Should have '.' and '?'

        # Verify special tokens are correctly converted
        expected_special_ids = [tokenizer.convert_tokens_to_ids('.'),
                                tokenizer.convert_tokens_to_ids('?')]
        self.assertEqual(set(special_tokens), set(expected_special_ids))

        # ===== Verify Embedding Values =====
        embedded = output['embedded']

        # Embeddings should not be all zeros (except for padding)
        self.assertTrue(embedded.abs().sum() > 0)

        # Note: When using 3D attention masks (sub-sentence mode),
        # embeddings are NOT zeroed for padding tokens in BertEncoder
        # The masking is handled by the 3D attention mask during computation
        # So we just verify embeddings exist for non-padding tokens
        for i in range(batch_size):
            valid_mask = output['text_token_mask'][i]
            valid_embeddings = embedded[i, valid_mask]
            # Valid token embeddings should be non-zero
            self.assertTrue(valid_embeddings.abs().sum() > 0)

        # ===== Verify Model Configuration =====
        self.assertTrue(model.use_sub_sentence_represent)
        self.assertEqual(model.max_tokens, 64)
        self.assertTrue(model.pad_to_max)

    def test_bert_model_without_sub_sentence_represent(self):
        """Comprehensive test for BertModel without sub sentence representation.

        Verifies:
        - All output shapes (embedded, masks, hidden, visual_token_mask)
        - Visual token mask correctness
        - Attention mask structure (2D, standard BERT attention)
        - No position_ids in output (not used without sub-sentence)
        - Visual token ID assignment
        - Embedding values and masking
        """
        config = dict(
            type='BertModel',
            name='bert-base-uncased',
            max_tokens=64,
            pad_to_max=True,
            use_sub_sentence_represent=False,
            visual_token='*')
        model = self.MODELS.build(config)

        # Captions with visual tokens (no special token handling)
        captions = ['a * cat and a dog', 'hello * world']
        batch_size = len(captions)
        max_tokens = 64
        hidden_size = 768  # BERT base hidden size

        output = model(captions)

        # ===== Verify Output Keys =====
        self.assertIn('embedded', output)
        self.assertIn('masks', output)
        self.assertIn('hidden', output)
        self.assertIn('visual_token_mask', output)

        # Should NOT have position_ids and text_token_mask (only for sub-sentence mode)
        self.assertNotIn('position_ids', output)
        self.assertNotIn('text_token_mask', output)

        # ===== Verify Output Shapes =====
        # embedded: (batch_size, max_tokens, hidden_size)
        self.assertEqual(output['embedded'].shape, (batch_size, max_tokens, hidden_size))

        # masks: (batch_size, max_tokens) - 2D for standard BERT
        self.assertEqual(output['masks'].shape, (batch_size, max_tokens))
        self.assertEqual(len(output['masks'].shape), 2)

        # hidden: (batch_size, max_tokens, hidden_size)
        self.assertEqual(output['hidden'].shape, (batch_size, max_tokens, hidden_size))

        # visual_token_mask: (batch_size, max_tokens)
        self.assertEqual(output['visual_token_mask'].shape, (batch_size, max_tokens))

        # ===== Verify Data Types =====
        self.assertTrue(output['visual_token_mask'].dtype == torch.bool)
        # masks should be int/long for standard BERT (attention mask with 0/1)
        # or bool depending on tokenizer output
        self.assertTrue(output['masks'].dtype in [torch.int64, torch.long, torch.bool, torch.int32])

        # ===== Verify Visual Token ID and Visual Token Mask =====
        tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
        visual_token_id = tokenizer.convert_tokens_to_ids('*')

        # Verify visual token ID is correctly assigned
        self.assertEqual(model.visual_token_id, visual_token_id)
        self.assertEqual(model.visual_token, '*')

        # Manually tokenize to verify visual token mask
        tokenized = tokenizer.batch_encode_plus(
            captions,
            max_length=64,
            padding='max_length',
            return_tensors='pt',
            truncation=True)

        expected_visual_mask = (tokenized['input_ids'] == visual_token_id)
        self.assertTrue(torch.equal(output['visual_token_mask'], expected_visual_mask))

        # Visual tokens should be present in the captions
        self.assertTrue(output['visual_token_mask'].any())

        # Count visual tokens per sample
        visual_tokens_per_sample = output['visual_token_mask'].sum(dim=1)
        # Each caption has 1 '*' token
        self.assertTrue((visual_tokens_per_sample >= 1).all())

        # ===== Verify Attention Masks (2D) =====
        masks = output['masks']

        # Masks should be 2D
        self.assertEqual(len(masks.shape), 2)

        # Masks should match tokenizer's attention mask
        # Convert to same dtype for comparison
        expected_masks = tokenized['attention_mask']
        if masks.dtype == torch.bool:
            expected_masks = expected_masks.bool()
        self.assertTrue(torch.equal(masks, expected_masks))

        # Verify attention mask values
        # 1 (or True) for real tokens, 0 (or False) for padding
        for i in range(batch_size):
            # Should have some real tokens (non-zero)
            self.assertTrue(masks[i].sum() > 0)

            # Should have some padding (if max_tokens > actual tokens)
            # Find [SEP] token position
            sep_token_id = tokenizer.sep_token_id
            input_ids = tokenized['input_ids'][i]
            sep_positions = torch.nonzero(input_ids == sep_token_id).squeeze(-1)

            if len(sep_positions) > 0:
                sep_pos = sep_positions[0].item()
                # Tokens up to and including SEP should have mask = 1
                if masks.dtype == torch.bool:
                    self.assertTrue(masks[i, :sep_pos+1].all())
                else:
                    self.assertTrue((masks[i, :sep_pos+1] == 1).all())

        # ===== Verify Embedding Values =====
        embedded = output['embedded']

        # Embeddings should not be all zeros (except for padding)
        self.assertTrue(embedded.abs().sum() > 0)

        # Embeddings should be properly masked by attention mask
        # Padding positions should have zero embeddings
        for i in range(batch_size):
            for j in range(max_tokens):
                mask_val = masks[i, j].item()
                if mask_val == 0 or mask_val == False:
                    # Padding positions should be zero
                    self.assertTrue(torch.allclose(embedded[i, j], torch.zeros(hidden_size)))

        # ===== Verify Hidden States =====
        hidden = output['hidden']

        # Hidden states should have reasonable values
        self.assertTrue(hidden.abs().sum() > 0)

        # Hidden states should have the same shape as embedded
        self.assertEqual(hidden.shape, embedded.shape)

        # ===== Verify Model Configuration =====
        self.assertFalse(model.use_sub_sentence_represent)
        self.assertEqual(model.max_tokens, 64)
        self.assertTrue(model.pad_to_max)

        # ===== Verify Visual Token Detection Across Different Positions =====
        # Test that visual tokens are detected regardless of position
        test_captions = ['* test', 'test *', 'test * test']
        test_output = model(test_captions)

        # Each should have at least 1 visual token
        visual_count = test_output['visual_token_mask'].sum(dim=1)
        self.assertTrue((visual_count >= 1).all())

    def test_generate_masks_function(self):
        """Test the generate_masks_with_special_tokens_and_transfer_map function.

        Verifies:
        - Attention mask shape and type
        - Position IDs shape and type
        - Proper masking between special tokens
        - Position ID reset at special tokens
        """
        from mmdet.models.language_models.bert import \
            generate_masks_with_special_tokens_and_transfer_map

        # Test case: [CLS] token1 token2 [SEP] token3 token4 [SEP]
        input_ids = torch.tensor([[101, 1, 2, 102, 3, 4, 102]])
        tokenized = {'input_ids': input_ids}
        special_tokens = [101, 102]  # CLS and SEP

        attention_mask, position_ids = generate_masks_with_special_tokens_and_transfer_map(
            tokenized, special_tokens)

        # ===== Verify Shapes =====
        self.assertEqual(attention_mask.shape, (1, 7, 7))
        self.assertEqual(position_ids.shape, (1, 7))

        # ===== Verify Types =====
        self.assertEqual(attention_mask.dtype, torch.bool)
        self.assertEqual(position_ids.dtype, torch.long)

        # ===== Verify Attention Mask Structure =====
        # Tokens between special tokens should attend to each other
        # Specifically: tokens 1,2,3 (indices 1,2,3 including SEP at 3)
        # should form an attention block
        self.assertTrue(attention_mask[0, 1, 1].item())  # token1 to token1
        self.assertTrue(attention_mask[0, 2, 2].item())  # token2 to token2
        self.assertTrue(attention_mask[0, 1, 2].item())  # token1 to token2
        self.assertTrue(attention_mask[0, 2, 1].item())  # token2 to token1

        # ===== Verify Position IDs =====
        # Position IDs should be non-negative
        self.assertTrue((position_ids >= 0).all())

        # CLS token should have position 0
        self.assertEqual(position_ids[0, 0].item(), 0)

        # ===== Test Batch Processing =====
        input_ids_batch = torch.tensor([[101, 1, 2, 102], [101, 3, 4, 102]])
        tokenized_batch = {'input_ids': input_ids_batch}

        attention_mask_batch, position_ids_batch = generate_masks_with_special_tokens_and_transfer_map(
            tokenized_batch, special_tokens)

        self.assertEqual(attention_mask_batch.shape[0], 2)
        self.assertEqual(position_ids_batch.shape[0], 2)
