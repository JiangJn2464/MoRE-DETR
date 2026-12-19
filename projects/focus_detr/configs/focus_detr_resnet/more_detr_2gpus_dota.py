from pathlib import Path

from detrex.config import get_config
from ..models.focus_detr_r50 import model


dataloader = get_config("common/data/dota_hbb.py").dataloader
optimizer = get_config("common/optim.py").AdamW
lr_multiplier = get_config("common/coco_schedule.py").lr_multiplier_12ep
train = get_config("common/train.py").train
train.ddp.find_unused_parameters = True

model.num_classes = 15
model.dn_max_gt = 300
model.internvl_auxiliary_head = dict(
    model_path=str(Path(__file__).resolve().parents[5] / "InternVL3_5-1B-Instruct"),
    class_names=(
        "plane",
        "baseball-diamond",
        "bridge",
        "ground-track-field",
        "small-vehicle",
        "large-vehicle",
        "ship",
        "tennis-court",
        "basketball-court",
        "storage-tank",
        "soccer-ball-field",
        "roundabout",
        "harbor",
        "swimming-pool",
        "helicopter",
    ),
    loss_weight=0.05,
    max_target_length=600,
    freeze_llm=True,
    num_levels=4,
    supervised_level_indices=(0, 1, 2),
    scale_ranges=(
        (0, 1024),
        (512, 9216),
        (4096, float("inf")),
    ),
    model_dtype="bfloat16",
    remove_vision_encoder=True,
    lora_rank=8,
    lora_alpha=16.0,
    lora_dropout=0.05,
)

train.init_checkpoint = "./pre-trained/resnet_torch/R-50.pkl"
train.output_dir = "./output/my_detr_2gpus_dota_hbb_36ep"

num_train_images = 10276
num_gpus = 2
images_per_gpu = 1
total_batch_size = num_gpus * images_per_gpu
iterations_per_epoch = (
    num_train_images + total_batch_size - 1
) // total_batch_size

train.max_iter = 36 * iterations_per_epoch
train.eval_period = 6 * iterations_per_epoch
train.log_period = iterations_per_epoch
train.checkpointer.period = 6 * iterations_per_epoch
train.checkpointer.max_to_keep = 3
train.amp.enabled = True

lr_multiplier.warmup_length = 2000 / train.max_iter
lr_multiplier.scheduler.values = [1.0, 0.1]
lr_multiplier.scheduler.milestones = [
    30 * iterations_per_epoch,
    train.max_iter,
]

train.clip_grad.enabled = True
train.clip_grad.params.max_norm = 0.1
train.clip_grad.params.norm_type = 2

train.device = "cuda"
model.device = train.device

optimizer.lr = 1e-4
optimizer.betas = (0.9, 0.999)
optimizer.weight_decay = 1e-4
optimizer.params.lr_factor_func = lambda module_name: (
    0.1 if "backbone" in module_name else 1
)

dataloader.train.num_workers = 2
dataloader.train.total_batch_size = total_batch_size
dataloader.evaluator.output_dir = train.output_dir
