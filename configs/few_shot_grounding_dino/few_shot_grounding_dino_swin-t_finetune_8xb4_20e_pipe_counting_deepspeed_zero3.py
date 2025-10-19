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



default_hooks = dict(
    checkpoint=dict(interval=1, max_keep_ckpts=1, save_best='auto'),
    logger=dict(type='LoggerHook', interval=5))





# DeepSpeed ZeRO-3 Strategy Configuration
strategy = dict(
    type='DeepSpeedStrategy',
    fp16=dict(
        enabled=True,
        fp16_master_weights_and_grads=False,
        loss_scale=0,
        loss_scale_window=500,
        hysteresis=2,
        min_loss_scale=1,
        initial_scale_power=15,
    ),
    inputs_to_half=[0],
    zero_optimization=dict(
        stage=3,
        allgather_partitions=True,
        reduce_scatter=True,
        allgather_bucket_size=50000000,
        reduce_bucket_size=50000000,
        overlap_comm=True,
        contiguous_gradients=True,
        cpu_offload=False),

)
# DeepSpeed Optimizer Wrapper for ZeRO-3
optim_wrapper = dict(
    _delete_=True,
    type='DeepSpeedOptimWrapper',
    optimizer=dict(
        type='AdamW',
        lr=0.0001,
        weight_decay=0.0001,
    ),
    # Parameter-wise learning rate configuration
    paramwise_cfg=dict(
        custom_keys={
            'absolute_pos_embed': dict(decay_mult=0.),
            'backbone': dict(lr_mult=0.0),  # Freeze backbone
            'language_model': dict(lr_mult=0.0),  # Freeze language model
            'text_feat_map': dict(lr_mult=0.0)  # Freeze text feature map
        }
    )
)

# Training configuration
max_epoch = 20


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

train_cfg = dict(max_epochs=max_epoch, val_interval=1)

auto_scale_lr = dict(base_batch_size=32)

# Load pre-trained Grounding DINO weights
load_from = 'https://download.openmmlab.com/mmdetection/v3.0/mm_grounding_dino/grounding_dino_swin-t_pretrain_obj365_goldg_grit9m_v3det/grounding_dino_swin-t_pretrain_obj365_goldg_grit9m_v3det_20231204_095047-b448804b.pth'

# Visualizer configuration (optional)
"""visualizer = dict(
    type='DetLocalVisualizer',
    vis_backends=[dict(type='WandbVisBackend',
                        init_kwargs=dict(project='few shot grounding dino pipe counting'))],
)"""

# ============================================================================
# Additional Notes:
# ============================================================================
# 
# 1. Installation: Install DeepSpeed first
#    pip install deepspeed
#
# 2. Training Command: Use the FlexibleRunner or appropriate launcher
#    For single node multi-GPU:
#    python -m torch.distributed.launch --nproc_per_node=NUM_GPUS \
#        tools/train.py this_config.py --launcher pytorch
#
# 3. Memory Optimization Tips:
#    - ZeRO Stage 3 partitions all model states across GPUs
#    - Enable CPU offloading if you need even more memory (uncomment offload_* configs)
#    - Reduce allgather_bucket_size and reduce_bucket_size if you have limited memory
#    - Increase gradient_accumulation_steps for larger effective batch size
#
# 4. Performance Tuning:
#    - stage3_prefetch_bucket_size: Controls parameter prefetching
#    - overlap_comm: Overlaps communication with computation
#    - contiguous_gradients: Makes gradient communication more efficient
#
# 5. Checkpoint Saving:
#    - stage3_gather_16bit_weights_on_model_save=True ensures proper checkpoint saving
#    - Checkpoints will be larger but can be loaded without DeepSpeed
#
# ============================================================================