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

DATASET_ROOT = "/disk_2/home/jianan/dataset/AITOD"

AITOD_V2_CLASSES = (
    "airplane",
    "bridge",
    "storage-tank",
    "ship",
    "swimming-pool",
    "vehicle",
    "person",
    "wind-mill",
)

_METADATA = {"thing_classes": list(AITOD_V2_CLASSES)}

# AI-TOD v1 and v2 share images; v2 provides revised annotations and IDs.
register_coco_instances(
    "aitod_v2_trainval",
    _METADATA,
    f"{DATASET_ROOT}/annotations_v2/trainval_v2.json",
    f"{DATASET_ROOT}/images/trainval",
)
register_coco_instances(
    "aitod_v2_test",
    _METADATA,
    f"{DATASET_ROOT}/annotations_v2/test_v2.json",
    f"{DATASET_ROOT}/images/test",
)

_RESIZE_800 = L(T.ResizeShortestEdge)(
    short_edge_length=800,
    max_size=800,
    sample_style="choice",
)

_PHOTOMETRIC = [
    L(T.RandomBrightness)(intensity_min=0.875, intensity_max=1.125),
    L(T.RandomContrast)(intensity_min=0.875, intensity_max=1.125),
    L(T.RandomSaturation)(intensity_min=0.875, intensity_max=1.125),
]

_CROP_SIZE = (600, 800)

dataloader.train = L(build_detection_train_loader)(
    dataset=L(get_detection_dataset_dicts)(names="aitod_v2_trainval"),
    mapper=L(DetrDatasetMapper)(
        augmentation=[
            L(T.RandomFlip)(prob=0.5, horizontal=True, vertical=False),
            _RESIZE_800,
            *_PHOTOMETRIC,
        ],
        augmentation_with_crop=[
            L(T.RandomFlip)(prob=0.5, horizontal=True, vertical=False),
            L(T.RandomCrop)(
                crop_type="absolute_range",
                crop_size=_CROP_SIZE,
            ),
            _RESIZE_800,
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
        names="aitod_v2_test",
        filter_empty=False,
    ),
    mapper=L(DetrDatasetMapper)(
        augmentation=[_RESIZE_800],
        augmentation_with_crop=None,
        is_train=False,
        mask_on=False,
        img_format="RGB",
    ),
    num_workers=2,
)

dataloader.evaluator = L(COCOEvaluator)(
    dataset_name="${..test.dataset.names}",
    # AI-TOD's official evaluator uses maxDets=[1, 100, 1500].
    max_dets_per_image=1500,
    use_fast_impl=False,
)
