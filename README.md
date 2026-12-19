# MoRE-DETR:

Official implementation of **"MoRE-DETR: Adaptive Recursive Reasoning with Vision-Language Model for Enhancing Remote Sensing Object Detection"**.

## 📢 News:

- **[2026.12]** Our paper is submitted to Pattern Recognition (Under Review). Code is being organized and released progressively.

## ✅ TODO List:

- [✅] Release environment setup instructions
- [✅] Release model and training configurations
- [✅] Release the core model implementation

## 🛠️ Environment Setup:

```bash
conda create -n moredetr python=3.10
conda activate moredetr
python -m pip install "setuptools<81" wheel ninja
python -m pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation -e ./detectron2
python -m pip install --no-build-isolation -e .
```

## Directory Structure

```bash
workspace/
├── MoRE-DETR/
│   ├── configs/common/data/
│   ├── projects/focus_detr/
│   ├── tools/train_net.py
│   └── pre-trained/
│       └── resnet_torch/
│           └── R-50.pkl
├── InternVL3_5-1B-Instruct/
│   ├── config.json
│   ├── model.safetensors
│   └── ...  # tokenizer files and model code
└── datasets/
    └── DOTA_HBB/
        ├── annotations/
        │   ├── train.json
        │   └── val.json
        └── images/
            ├── train/
            └── val/
```

## Training

```bash
CUDA_VISIBLE_DEVICES=0,1 python -u -m tools.train_net \
  --config-file projects/focus_detr/configs/focus_detr_resnet/more_detr_2gpus_dota.py \
  --num-gpus 2 2>&1 | tee train_dota_36ep.log
```
