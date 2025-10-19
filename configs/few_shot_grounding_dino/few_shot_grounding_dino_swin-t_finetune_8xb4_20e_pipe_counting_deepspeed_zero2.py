_base_ = './few_shot_grounding_dino_swin-t_pretrain_obj365.py'

# Dataset configuration
data_root = 'data/pipe_counting/'
class_name = ('pipe','pipe',)
num_classes = len(class_name)
metainfo = dict(classes=class_name, palette=[(220, 20, 60)])

model = dict(bbox_head=dict(num_classes=num_classes))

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
        indices=20,  # TODO remove this later, uses only for quick debugging of 20 images.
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

# DeepSpeed ZeRO-2 Strategy Configuration
strategy = dict(
    type='DeepSpeedStrategy',
    fp16=dict(
        enabled=True,
        loss_scale=0,
        initial_scale_power=16,
        loss_scale_window=1000,
        hysteresis=2,
        min_loss_scale=1
    ),
    zero_optimization=dict(
        stage=2,
        allgather_partitions=True,
        allgather_bucket_size=5e8,
        reduce_scatter=True,
        reduce_bucket_size=5e8,
        overlap_comm=True,
        contiguous_gradients=True,
        # Optional: Uncomment to offload optimizer to CPU for more memory savings
        # offload_optimizer=dict(
        #     device='cpu',
        #     pin_memory=True
        # ),
    ),
    gradient_clipping=1.0,
    train_micro_batch_size_per_gpu=4,
    gradient_accumulation_steps=1,
    steps_per_print=10,
    wall_clock_breakdown=False
)

# DeepSpeed Optimizer Wrapper for ZeRO-2
optim_wrapper = dict(
    type='DeepSpeedOptimWrapper',
    optimizer=dict(
        type='AdamW',
        lr=0.0001,
        weight_decay=0.0001,
    ),
    paramwise_cfg=dict(
        custom_keys={
            'absolute_pos_embed': dict(decay_mult=0.),
            'backbone': dict(lr_mult=0.0),  # Freeze backbone
            'language_model': dict(lr_mult=0.0),  # Freeze language model
            'text_feat_map': dict(lr_mult=0.0)  # Freeze text feature map
        }))

auto_scale_lr = dict(base_batch_size=32)       

# Load pre-trained Grounding DINO weights
load_from = 'https://download.openmmlab.com/mmdetection/v3.0/mm_grounding_dino/grounding_dino_swin-t_pretrain_obj365_goldg_grit9m_v3det/grounding_dino_swin-t_pretrain_obj365_goldg_grit9m_v3det_20231204_095047-b448804b.pth'  # noqa


"""visualizer = dict(
    type='DetLocalVisualizer',
    vis_backends=[dict(type='WandbVisBackend',
                        init_kwargs=dict(project='few shot grounding dino pipe counting'))],
)"""