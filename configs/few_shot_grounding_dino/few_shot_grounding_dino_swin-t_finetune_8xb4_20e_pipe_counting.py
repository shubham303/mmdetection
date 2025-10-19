_base_ = './few_shot_grounding_dino_swin-t_pretrain_obj365.py'

# Dataset configuration
data_root = 'data/pipe_counting/'
class_name = ('pipe','pipe',)
num_classes = len(class_name)
metainfo = dict(classes=class_name, palette=[(220, 20, 60),(220, 20, 60), ])

model = dict(bbox_head=dict(num_classes=num_classes), backbone=dict(frozen_stages=4))

#model = dict(bbox_head=dict(num_classes=num_classes))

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
    # Few-shot transforms - prepare exemplars and append visual tokens
    dict(
        type='PrepareFewShotExemplars',
        max_exemplars_per_object=5,
        sampling_rate=0.3,
        training=True,
        min_exemplars=1),
    dict(type='AppendVisualTokensToText'),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'flip', 'flip_direction', 'text',
                   'custom_entities'))
]

# Test/validation pipeline
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='FixScaleResize',
        scale=(800, 1333),
        keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True),
    # Few-shot transforms for testing (deterministic)
    dict(
        type='PrepareFewShotExemplars',
        max_exemplars_per_object=5,
        sampling_rate=0.3,
        training=False,  # Deterministic selection
        min_exemplars=1),
    dict(type='AppendVisualTokensToText'),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'text', 'custom_entities'))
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
        data_prefix=dict(img='valid/'),
        pipeline=test_pipeline))

test_dataloader = dict(
    dataset=dict(
        metainfo=metainfo,
        data_root=data_root,
        ann_file='test/_annotations.coco.json',
        data_prefix=dict(img='test/'),
        pipeline=test_pipeline))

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
    type='AmpOptimWrapper',
    optimizer=dict(lr=0.0001),
    paramwise_cfg=dict(
        custom_keys={
            'absolute_pos_embed': dict(decay_mult=0.),
            'backbone': dict(lr_mult=0.0),  # Freeze backbone
            'language_model': dict(lr_mult=0.0),  # Freeze language model
            'text_feat_map' : dict(lr_mult=0.0)  # Freeze text feature map
        }))

auto_scale_lr = dict(base_batch_size=32)       

# Load pre-trained Grounding DINO weights
load_from = 'https://download.openmmlab.com/mmdetection/v3.0/mm_grounding_dino/grounding_dino_swin-t_pretrain_obj365_goldg_grit9m_v3det/grounding_dino_swin-t_pretrain_obj365_goldg_grit9m_v3det_20231204_095047-b448804b.pth'  # noqa


"""visualizer = dict(
    type='DetLocalVisualizer',
    vis_backends=[dict(type='WandbVisBackend',
                        init_kwargs=dict(project='few shot grounding dino pipe counting'))],
)"""