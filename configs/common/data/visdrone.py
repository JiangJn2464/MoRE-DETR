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

DATASET_ROOT = "/home/jjn/datasets/VisDrone"

register_coco_instances(
    "my_dataset_train",
    {},
    f"{DATASET_ROOT}/annotations/train.json",
    f"{DATASET_ROOT}/images/train",
)
register_coco_instances(
    "my_dataset_test",
    {},
    f"{DATASET_ROOT}/annotations/val.json",
    f"{DATASET_ROOT}/images/val",
)


_RESIZE_VLM4RSDET = L(T.ResizeShortestEdge)(
    short_edge_length=1002,
    max_size=1520,
)

dataloader.train = L(build_detection_train_loader)(
    dataset=L(get_detection_dataset_dicts)(
        names="my_dataset_train", filter_empty=False
    ),
    mapper=L(DetrDatasetMapper)(
        augmentation=[
            _RESIZE_VLM4RSDET,
            L(T.RandomFlip)(prob=0.5, horizontal=True, vertical=False),
        ],
        augmentation_with_crop=None,
        is_train=True,
        mask_on=False,
        img_format="RGB",
    ),
    total_batch_size=1,
    num_workers=2,
)

dataloader.test = L(build_detection_test_loader)(
    dataset=L(get_detection_dataset_dicts)(
        names="my_dataset_test", filter_empty=False
    ),
    mapper=L(DetrDatasetMapper)(
        augmentation=[
            _RESIZE_VLM4RSDET,
        ],
        augmentation_with_crop=None,
        is_train=False,
        mask_on=False,
        img_format="RGB",
    ),
    num_workers=2,
)

dataloader.evaluator = L(COCOEvaluator)(
    dataset_name="${..test.dataset.names}",
)
