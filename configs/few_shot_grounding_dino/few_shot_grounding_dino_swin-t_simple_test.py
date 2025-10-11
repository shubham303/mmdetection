"""
Simple configuration for testing FewShotGroundingDINO implementation.
This configuration uses a smaller batch size and fewer epochs for quick testing.
"""

_base_ = 'few_shot_grounding_dino_swin-t_finetune_8xb4_20e_coco_128.py'

# Reduce batch size for testing
train_dataloader = dict(
    batch_size=2,  # Reduced from 4 to 2 for testing
    num_workers=2)

# Reduce epochs for quick testing
max_epoch = 5
train_cfg = dict(max_epochs=max_epoch, val_interval=1)

param_scheduler = [
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epoch,
        by_epoch=True,
        milestones=[3],
        gamma=0.1)
]

# More aggressive few-shot parameters for testing
model = dict(
    max_exemplars_per_object=5,  # Reduced from 10
    sampling_rate=0.5,  # Increased from 0.3 for more exemplars during testing
)

# Enable more verbose logging for debugging
default_hooks = dict(
    checkpoint=dict(interval=1, max_keep_ckpts=2, save_best='auto'),
    logger=dict(type='LoggerHook', interval=1))  # Log every iteration

# Optional: Set custom work directory for test runs
work_dir = './work_dirs/few_shot_grounding_dino_test'