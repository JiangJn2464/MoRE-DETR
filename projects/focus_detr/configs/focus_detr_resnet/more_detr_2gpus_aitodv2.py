from detrex.config import get_config
from ..models.focus_detr_r50 import model

# Load the AI-TOD v2 trainval/test data configuration.
dataloader = get_config("common/data/aitodv2.py").dataloader
optimizer = get_config("common/optim.py").AdamW
lr_multiplier = get_config("common/coco_schedule.py").lr_multiplier_36ep
train = get_config("common/train.py").train
train.ddp.find_unused_parameters = True

model.num_classes = 8
# Limit only CDN query construction; the main detector still uses every GT.
model.dn_max_gt = 300

# Official AI-TOD area bins. FTS uses all levels; InternVL supervises the
# first three levels and uses the fourth level only as GLCA context.
aitod_gt_area_ranges = (
    (0, 64),
    (64, 256),
    (256, 1024),
    (1024, float("inf")),
)
model.criterion.gt_area_ranges = aitod_gt_area_ranges

model.internvl_auxiliary_head = dict(
    model_path="/home/jianan/InternVL3_5-1B-Instruct",
    class_names=(
        "airplane",
        "bridge",
        "storage-tank",
        "ship",
        "swimming-pool",
        "vehicle",
        "person",
        "wind-mill",
    ),
    loss_weight=0.05,
    max_target_length=768,
    freeze_llm=True,
    num_levels=4,
    supervised_level_indices=(0, 1, 2),
    scale_ranges=aitod_gt_area_ranges[:3],
    model_dtype="bfloat16",
    remove_vision_encoder=True,
    lora_rank=8,
    lora_alpha=16.0,
    lora_dropout=0.05,
)

train.init_checkpoint = "./pre-trained/resnet_torch/R-50.pkl"
train.output_dir = "./output/my_detr_r50_aitodv2_internvl_2gpus_36ep"

# Official AI-TOD v2 trainval split: 14018 images, two GPUs, one image/GPU.
num_train_images = 14018
num_gpus = 2
images_per_gpu = 1
total_batch_size = num_gpus * images_per_gpu
iterations_per_epoch = (
    num_train_images + total_batch_size - 1
) // total_batch_size
train.max_iter = 36 * iterations_per_epoch
# test_v2 is the official test set, so evaluate once at the end.
train.eval_period = train.max_iter
train.log_period = 6 * iterations_per_epoch
# Save a resumable checkpoint every 6 epochs.
train.checkpointer.period = 6 * iterations_per_epoch
train.checkpointer.max_to_keep = 3
train.amp.enabled = True

lr_multiplier.warmup_length = 2000 / train.max_iter
lr_multiplier.scheduler.values = [1.0, 0.1, 0.01]
lr_multiplier.scheduler.milestones = [
    24 * iterations_per_epoch,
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

# Two RTX 3090 GPUs, one image per GPU, global batch size 2.
dataloader.train.num_workers = 2
dataloader.train.total_batch_size = total_batch_size

dataloader.evaluator.output_dir = train.output_dir
