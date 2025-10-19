# Copyright (c) OpenMMLab. All rights reserved.
"""Few-Shot Image Demo with Manual Exemplar Bboxes.

Example usage:
    # Single class with one exemplar bbox
    python demo/image_demo_few_shot.py demo/demo.jpg \
        configs/few_shot_grounding_dino/few_shot_grounding_dino_swin-t_finetune_8xb4_20e_pipe_counting.py \
        --weights work_dirs/pipe_counting/best_coco_bbox_mAP_epoch_9.pth \
        --texts 'pipe.' \
        --exemplar-bboxes 'pipe:455,407,587,527'

    # Single class with multiple exemplar bboxes (separated by semicolon)
    python demo/image_demo_few_shot.py demo/demo.jpg \
        configs/few_shot_grounding_dino/few_shot_grounding_dino_swin-t_finetune_8xb4_20e_pipe_counting.py \
        --weights work_dirs/pipe_counting/best_coco_bbox_mAP_epoch_9.pth \
        --texts 'pipe.' \
        --exemplar-bboxes 'pipe:455,407,587,527;100,100,200,200;300,300,400,400'

    # Multiple classes with exemplars (separated by dot)
    python demo/image_demo_few_shot.py demo/demo.jpg \
        configs/grounding_dino/grounding_dino.py \
        --weights checkpoint.pth \
        --texts 'cat . dog .' \
        --exemplar-bboxes 'cat:10,20,50,60;100,120,150,180 . dog:200,210,250,260'
"""

import ast
from argparse import ArgumentParser
from typing import Dict, List

from mmengine.logging import print_log

from mmdet.apis import DetInferencer
from mmdet.evaluation import get_classes


def parse_exemplar_bboxes(exemplar_str: str, text_classes: List[str]) -> Dict[str, List[List[float]]]:
    """Parse exemplar bboxes string into a dictionary.

    Args:
        exemplar_str: String like 'cat:10,20,50,60;100,120,150,180 . dog:200,210,250,260'
        text_classes: List of class names from --texts

    Returns:
        Dict mapping class_name -> list of bboxes [[x1,y1,x2,y2], ...]

    Format:
        - Classes separated by ' . '
        - Multiple bboxes per class separated by ';'
        - Bbox coordinates separated by ','
        - Format: x1,y1,x2,y2 (top-left and bottom-right corners)
    """
    if not exemplar_str:
        return {}

    exemplars = {}

    # Split by ' . ' to get per-class specifications
    class_specs = exemplar_str.split(' . ')

    for spec in class_specs:
        spec = spec.strip()
        if not spec:
            continue

        # Each spec is like 'cat:10,20,50,60;100,120,150,180'
        if ':' not in spec:
            print_log(f"Warning: Invalid exemplar spec '{spec}', skipping. Expected format 'class:x1,y1,x2,y2'",
                      logger='current', level='WARNING')
            continue

        class_name, bbox_str = spec.split(':', 1)
        class_name = class_name.strip()

        # Check if class_name is in text_classes
        if class_name not in text_classes:
            print_log(f"Warning: Class '{class_name}' not in text prompts {text_classes}, skipping",
                      logger='current', level='WARNING')
            continue

        # Split multiple bboxes by ';'
        bbox_strs = bbox_str.split(';')
        bboxes = []

        for bbox_s in bbox_strs:
            bbox_s = bbox_s.strip()
            if not bbox_s:
                continue

            try:
                # Parse comma-separated coordinates
                coords = [float(x.strip()) for x in bbox_s.split(',')]
                if len(coords) != 4:
                    print_log(f"Warning: Invalid bbox '{bbox_s}', expected 4 coordinates",
                              logger='current', level='WARNING')
                    continue
                bboxes.append(coords)
            except ValueError as e:
                print_log(f"Warning: Failed to parse bbox '{bbox_s}': {e}",
                          logger='current', level='WARNING')
                continue

        if bboxes:
            exemplars[class_name] = bboxes

    return exemplars


def parse_args():
    parser = ArgumentParser()
    parser.add_argument(
        'inputs', type=str, help='Input image file or folder path.')
    parser.add_argument(
        'model',
        type=str,
        help='Config or checkpoint .pth file')
    parser.add_argument('--weights', default=None, help='Checkpoint file')
    parser.add_argument(
        '--out-dir',
        type=str,
        default='outputs',
        help='Output directory of images or prediction results.')
    parser.add_argument(
        '--texts',
        default=None,
        help='Text prompt like "pipe." or "cat . dog .". '
             'If not provided with --visual-only, will auto-generate from exemplars')
    parser.add_argument(
        '--exemplar-bboxes',
        type=str,
        default=None,
        help='Exemplar bboxes in format "class1:x1,y1,x2,y2;x1,y1,x2,y2 . class2:x1,y1,x2,y2"')
    parser.add_argument(
        '--visual-only',
        action='store_true',
        help='Visual-only mode: use ONLY visual exemplars without text semantics. '
             'Will generate asterisk-only prompts (e.g., "**" for 2 exemplars)')
    parser.add_argument(
        '--device', default='cuda:0', help='Device used for inference')
    parser.add_argument(
        '--pred-score-thr',
        type=float,
        default=0.3,
        help='bbox score threshold')
    parser.add_argument(
        '--batch-size', type=int, default=1, help='Inference batch size.')
    parser.add_argument(
        '--show',
        action='store_true',
        help='Display the image in a popup window.')
    parser.add_argument(
        '--no-save-vis',
        action='store_true',
        help='Do not save detection vis results')
    parser.add_argument(
        '--no-save-pred',
        action='store_true',
        help='Do not save detection json results')
    parser.add_argument(
        '--print-result',
        action='store_true',
        help='Whether to print the results.')
    parser.add_argument(
        '--palette',
        default='none',
        choices=['coco', 'voc', 'citys', 'random', 'none'],
        help='Color palette used for visualization')
    parser.add_argument(
        '--custom-entities',
        '-c',
        action='store_true',
        help='Whether to customize entity names')
    parser.add_argument(
        '--chunked-size',
        '-s',
        type=int,
        default=-1,
        help='Truncate predictions if categories are very large')

    call_args = vars(parser.parse_args())

    if call_args['no_save_vis'] and call_args['no_save_pred']:
        call_args['out_dir'] = ''

    if call_args['model'].endswith('.pth'):
        print_log('The model is a weight file, automatically assign to --weights')
        call_args['weights'] = call_args['model']
        call_args['model'] = None

    # Handle visual-only mode
    visual_only = call_args.get('visual_only', False)

    if visual_only:
        # Visual-only mode: text will be auto-generated from exemplars
        if call_args['exemplar_bboxes'] is None:
            raise ValueError("--visual-only requires --exemplar-bboxes to be provided")

        # First parse exemplar bboxes with dummy classes
        # Format: 'class1:x1,y1,x2,y2 . class2:x1,y1,x2,y2'
        exemplar_str = call_args['exemplar_bboxes']

        # Extract class names and bbox counts from exemplar string
        class_specs = exemplar_str.split(' . ')
        text_classes = []
        exemplars = {}

        for spec in class_specs:
            spec = spec.strip()
            if not spec or ':' not in spec:
                continue

            class_name, bbox_str = spec.split(':', 1)
            class_name = class_name.strip()
            text_classes.append(class_name)

            # Count bboxes (separated by ';')
            bbox_strs = [b.strip() for b in bbox_str.split(';') if b.strip()]
            bboxes = []
            for bbox_s in bbox_strs:
                try:
                    coords = [float(x.strip()) for x in bbox_s.split(',')]
                    if len(coords) == 4:
                        bboxes.append(coords)
                except ValueError:
                    pass

            if bboxes:
                exemplars[class_name] = bboxes

        # Generate asterisk-only text prompts
        # e.g., {'pipe': [[x1,y1,x2,y2], [x1,y1,x2,y2]]} → 'pipe' gets '**'
        visual_only_classes = []
        for class_name in text_classes:
            num_exemplars = len(exemplars.get(class_name, []))
            # Replace class name with asterisks only
            visual_only_classes.append('*' * num_exemplars)

        call_args['texts'] = ' . '.join(visual_only_classes) + ' .'
        call_args['text_classes'] = visual_only_classes
        call_args['exemplar_bboxes'] = exemplars
        call_args['custom_entities'] = True

        print_log(f"Visual-only mode enabled")
        print_log(f"Generated visual-only text: {call_args['texts']}")
        print_log(f"Exemplars: {exemplars}")

    else:
        # Normal mode with text
        # Parse text classes
        if call_args['texts'] is not None:
            if call_args['texts'].startswith('$:'):
                dataset_name = call_args['texts'][3:].strip()
                class_names = get_classes(dataset_name)
                text_classes = list(class_names)
                call_args['texts'] = [tuple(class_names)]
            else:
                # Parse custom text
                text = call_args['texts']
                # Split by '.' and remove empty strings
                text_classes = [t.strip() for t in text.split('.') if t.strip()]
                call_args['text_classes'] = text_classes
        else:
            call_args['text_classes'] = []

        # Parse exemplar bboxes
        if call_args['exemplar_bboxes'] is not None:
            exemplars = parse_exemplar_bboxes(
                call_args['exemplar_bboxes'],
                call_args['text_classes']
            )
            call_args['exemplar_bboxes'] = exemplars
            print_log(f"Parsed exemplar bboxes: {exemplars}")
        else:
            call_args['exemplar_bboxes'] = None

    init_kws = ['model', 'weights', 'device', 'palette']
    init_args = {}
    for init_kw in init_kws:
        init_args[init_kw] = call_args.pop(init_kw)

    # Remove visual_only from call_args as it's not used by inferencer
    call_args.pop('visual_only', None)

    return init_args, call_args


def main():
    init_args, call_args = parse_args()

    # Initialize inferencer
    inferencer = DetInferencer(**init_args)

    chunked_size = call_args.pop('chunked_size')
    inferencer.model.test_cfg.chunked_size = chunked_size

    # Get exemplar bboxes
    exemplar_bboxes = call_args.pop('exemplar_bboxes')
    text_classes = call_args.pop('text_classes')

    # If exemplar bboxes provided, modify the pipeline
    if exemplar_bboxes:
        print_log("Using few-shot mode with manual exemplar bboxes")

        # Inject LoadManualFewShotExemplars and AppendVisualTokensToText
        # into the pipeline before PackDetInputs
        from mmdet.datasets.transforms import (
            LoadManualFewShotExemplars,
            AppendVisualTokensToText
        )

        # Find PackDetInputs index
        pack_idx = -1
        for i, transform in enumerate(inferencer.pipeline.transforms):
            if transform.__class__.__name__ == 'PackDetInputs':
                pack_idx = i
                break

        if pack_idx == -1:
            raise ValueError("PackDetInputs not found in pipeline")

        # Insert our transforms before PackDetInputs
        inferencer.pipeline.transforms.insert(
            pack_idx,
            LoadManualFewShotExemplars(exemplars=exemplar_bboxes)
        )
        inferencer.pipeline.transforms.insert(
            pack_idx + 1,
            AppendVisualTokensToText()
        )

        print_log(f"Injected few-shot transforms into pipeline")

    # Run inference
    inferencer(**call_args)

    if call_args['out_dir'] != '' and not (call_args['no_save_vis']
                                           and call_args['no_save_pred']):
        print_log(f'Results have been saved at {call_args["out_dir"]}')


if __name__ == '__main__':
    main()
