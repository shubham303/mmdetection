_base_ = '../mm_grounding_dino/grounding_dino_swin-t_pretrain_obj365.py'

# Dataset configuration
data_root = 'data/coco_128/'
class_name = ('kite', 'boat', 'backpack', 'handbag', 'knife', 'common-objects', 'toothbrush', 'clock', 'laptop', 'mouse', 'baseball glove',
              'motorbike', 'snowboard', 'teddy bear', 'zebra', 'cake', 'bed', 'fork', 'traffic light', 'umbrella', 'bird', 'broccoli', 'oven',
              'stop sign', 'car', 'remote', 'tvmonitor', 'truck', 'vase', 'aeroplane', 'bicycle', 'bowl', 'dog', 'cup', 'bottle', 'cat', 'pizza',
              'scissors', 'elephant', 'microwave', 'diningtable', 'chair', 'sandwich', 'donut', 'bear', 'sink', 'skateboard', 'frisbee', 'refrigerator',
              'sports ball', 'bench', 'toilet', 'giraffe', 'train', 'spoon', 'pottedplant', 'horse', 'book', 'tennis racket', 'suitcase',
              'hot dog', 'bus', 'wine glass', 'person', 'skis', 'carrot', 'banana', 'cell phone', 'tie', 'sofa', 'orange', 'baseball bat',)
num_classes = len(class_name)
metainfo = dict(classes=class_name, palette=[(220, 20, 60)])

# Model configuration - FewShotGroundingDINO
model = dict(
    type='FewShotGroundingDINO',
    # Few-shot specific parameters
    max_exemplars_per_object=10,
    sampling_rate=0.3,
    roi_size=7,
    visual_embed_dim=256,
    num_outs=4,
    # Update bbox_head for the number of classes
    bbox_head=dict(num_classes=num_classes)
)

# Data pipeline configuration
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomFlip', prob=0.5),
    dict(
        type='RandomChoice',
        transforms=[
            [
                dict(
                    type='RandomChoiceResize',
                    scales=[(480, 1333), (512, 1333), (544, 1333), (576, 1333),
                            (608, 1333), (640, 1333), (672, 1333), (704, 1333),
                            (736, 1333), (768, 1333), (800, 1333)],
                    keep_ratio=True)
            ],
            [
                dict(
                    type='RandomChoiceResize',
                    # The radio of all image in train dataset < 7
                    # follow the original implement
                    scales=[(400, 4200), (500, 4200), (600, 4200)],
                    keep_ratio=True),
                dict(
                    type='RandomCrop',
                    crop_type='absolute_range',
                    crop_size=(384, 600),
                    allow_negative_crop=True),
                dict(
                    type='RandomChoiceResize',
                    scales=[(480, 1333), (512, 1333), (544, 1333), (576, 1333),
                            (608, 1333), (640, 1333), (672, 1333), (704, 1333),
                            (736, 1333), (768, 1333), (800, 1333)],
                    keep_ratio=True)
            ]
        ]),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'flip', 'flip_direction', 'text',
                   'custom_entities'))
]

# Dataloader configuration
train_dataloader = dict(
    dataset=dict(
        _delete_=True,
        type='CocoDataset',
        data_root=data_root,
        metainfo=metainfo,
        return_classes=True,
        pipeline=train_pipeline,
        filter_cfg=dict(filter_empty_gt=False, min_size=32),
        ann_file='train/_annotations.coco.json',
        data_prefix=dict(img='train/')))

val_dataloader = dict(
    dataset=dict(
        metainfo=metainfo,
        data_root=data_root,
        ann_file='valid/_annotations.coco.json',
        data_prefix=dict(img='valid/')))

test_dataloader = dict(
    dataset=dict(
        metainfo=metainfo,
        data_root=data_root,
        ann_file='test/_annotations.coco.json',
        data_prefix=dict(img='test/')))

# Evaluator configuration
val_evaluator = dict(ann_file=data_root + 'valid/_annotations.coco.json')
test_evaluator = dict(ann_file=data_root + 'test/_annotations.coco.json')

# Training configuration
max_epoch = 20

default_hooks = dict(
    checkpoint=dict(interval=1, max_keep_ckpts=1, save_best='auto'),
    logger=dict(type='LoggerHook', interval=5))

train_cfg = dict(max_epochs=max_epoch, val_interval=1)

# Learning rate scheduler
param_scheduler = [
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epoch,
        by_epoch=True,
        milestones=[15],
        gamma=0.1)
]

# Optimizer configuration with frozen backbone and language model
optim_wrapper = dict(
    optimizer=dict(lr=0.0001),
    paramwise_cfg=dict(
        custom_keys={
            'absolute_pos_embed': dict(decay_mult=0.),
            'backbone': dict(lr_mult=0.0),  # Freeze backbone
            'language_model': dict(lr_mult=0.0),  # Freeze language model
            # Add small learning rate for visual exemplar components
            'feature_map_proj': dict(lr_mult=1.0),
            'visual_feat_proj': dict(lr_mult=1.0),
            'text_visual_fusion': dict(lr_mult=1.0),
        }))

# Load pre-trained Grounding DINO weights
load_from = 'https://download.openmmlab.com/mmdetection/v3.0/mm_grounding_dino/grounding_dino_swin-t_pretrain_obj365_goldg_grit9m_v3det/grounding_dino_swin-t_pretrain_obj365_goldg_grit9m_v3det_20231204_095047-b448804b.pth'  # noqa