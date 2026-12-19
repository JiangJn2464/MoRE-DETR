from pathlib import Path

from omegaconf import OmegaConf

import detectron2.data.transforms as T
from detectron2.config import LazyCall as L
from detectron2.data import (
    build_detection_test_loader,
    build_detection_train_loader,
    get_detection_dataset_dicts,
)
from detectron2.data.datasets import register_coco_instances
from detectron2.evaluation import COCOEvaluator

from detrex.data import DetrDatasetMapper


dataloader = OmegaConf.create()

DATASET_ROOT = str(Path(__file__).resolve().parents[4] / "datasets" / "DOTA_HBB")

DOTA_HBB_CLASSES = (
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
)

_METADATA = {"thing_classes": list(DOTA_HBB_CLASSES)}

register_coco_instances(
    "dota_hbb_train",
    _METADATA,
    f"{DATASET_ROOT}/annotations/train.json",
    f"{DATASET_ROOT}/images/train",
)
register_coco_instances(
    "dota_hbb_val",
    _METADATA,
    f"{DATASET_ROOT}/annotations/val.json",
    f"{DATASET_ROOT}/images/val",
)

# DOTA_HBB has already been split into 1024 x 1024 patches. Keep the full-image
# branch at its native resolution to preserve small-object details.
_RESIZE_1024 = L(T.ResizeShortestEdge)(
    short_edge_length=1024,
    max_size=1024,
    sample_style="choice",
)

_PHOTOMETRIC = [
    L(T.RandomBrightness)(intensity_min=0.875, intensity_max=1.125),
    L(T.RandomContrast)(intensity_min=0.875, intensity_max=1.125),
    L(T.RandomSaturation)(intensity_min=0.875, intensity_max=1.125),
]

# Follow the AI-TOD v1 crop ratio: crop a 75%-100% window before resizing it
# back to 1024, moderately enlarging small objects without aggressive context loss.
_CROP_SIZE = (768, 1024)

dataloader.train = L(build_detection_train_loader)(
    dataset=L(get_detection_dataset_dicts)(
        names="dota_hbb_train",
        filter_empty=False,
    ),
    mapper=L(DetrDatasetMapper)(
        augmentation=[
            L(T.RandomFlip)(prob=0.5, horizontal=True, vertical=False),
            _RESIZE_1024,
            *_PHOTOMETRIC,
        ],
        augmentation_with_crop=[
            L(T.RandomFlip)(prob=0.5, horizontal=True, vertical=False),
            L(T.RandomCrop)(
                crop_type="absolute_range",
                crop_size=_CROP_SIZE,
            ),
            _RESIZE_1024,
            *_PHOTOMETRIC,
        ],
        is_train=True,
        mask_on=False,
        img_format="RGB",
    ),
    total_batch_size=2,
    num_workers=2,
)

dataloader.test = L(build_detection_test_loader)(
    dataset=L(get_detection_dataset_dicts)(
        names="dota_hbb_val",
        filter_empty=False,
    ),
    mapper=L(DetrDatasetMapper)(
        augmentation=[_RESIZE_1024],
        augmentation_with_crop=None,
        is_train=False,
        mask_on=False,
        img_format="RGB",
    ),
    num_workers=2,
)

dataloader.evaluator = L(COCOEvaluator)(
    dataset_name="${..test.dataset.names}",
    max_dets_per_image=1000,
    use_fast_impl=False,
)
