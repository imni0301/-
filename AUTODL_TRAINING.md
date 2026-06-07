# AutoDL Training Guide (MSFT-YOLO / NEU-DET)

## 1) Upload Strategy

You can upload either:

- Full project (recommended for thesis reproducibility).
- Minimal training package (faster upload).

Do not upload local cache folders such as `__pycache__/`, `.git/`, or local `runs/` outputs.

## 2) Minimal File Set for Training

Keep these files/folders at minimum:

- `train.py`
- `val.py`
- `detect.py`
- `export.py`
- `models/` (entire folder)
- `utils/` (entire folder)
- `data/NEU-DET.yaml`
- `data/NEU-DET-bgmix.yaml`
- `data/NEU-stage2.yaml`
- `data/hyps/hyp.scratch.yaml`
- `data/hyps/hyp.focal.yaml`
- `data/hyps/hyp.siou.yaml`
- `data/scripts/build_negative_dataset.py`
- `requirements_autodl.txt`

Optional but useful:

- `models/yolomsft_decoupled.yaml`
- `models/yolov5l_decoupled.yaml`

## 3) Dataset Placement

Default project data yaml expects:

- `./dataset/train/images`
- `./dataset/train/labels`
- `./dataset/val/images`
- `./dataset/val/labels`

If using negative-sample mixed dataset:

- `./dataset_bgmix/train/images`
- `./dataset_bgmix/train/labels`
- `./dataset_bgmix/val/images`
- `./dataset_bgmix/val/labels`

## 4) Environment Setup Commands (AutoDL)

```bash
cd /root/autodl-tmp/MSFT-YOLO
python -m pip install --upgrade pip
pip install -r requirements_autodl.txt
```

If your AutoDL image does not include PyTorch, install it first (example for CUDA 11.8):

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## 5) Build Negative-Sample Dataset (Optional)

```bash
python data/scripts/build_negative_dataset.py \
  --src-root dataset \
  --bg-root /root/autodl-tmp/background_images \
  --out-root dataset_bgmix \
  --train-bg-ratio 0.3 \
  --seed 42 \
  --overwrite
```

## 6) Training Commands

### 6.1 MSFT baseline

```bash
python train.py \
  --cfg models/yolomsft.yaml \
  --data data/NEU-DET.yaml \
  --hyp data/hyps/hyp.scratch.yaml \
  --weights checkpoints/yolov5l.pt \
  --img 640 --batch-size 6 --epochs 100 --device 0 \
  --name E1_msft_base
```

### 6.2 Focal Loss

```bash
python train.py \
  --cfg models/yolomsft.yaml \
  --data data/NEU-DET.yaml \
  --hyp data/hyps/hyp.focal.yaml \
  --weights checkpoints/yolov5l.pt \
  --img 640 --batch-size 6 --epochs 100 --device 0 \
  --name E2_msft_focal
```

### 6.3 SIoU

```bash
python train.py \
  --cfg models/yolomsft.yaml \
  --data data/NEU-DET.yaml \
  --hyp data/hyps/hyp.siou.yaml \
  --weights checkpoints/yolov5l.pt \
  --img 640 --batch-size 6 --epochs 100 --device 0 \
  --name E3_msft_siou
```

### 6.4 Decoupled head

```bash
python train.py \
  --cfg models/yolomsft_decoupled.yaml \
  --data data/NEU-DET.yaml \
  --hyp data/hyps/hyp.scratch.yaml \
  --weights checkpoints/yolov5l.pt \
  --img 640 --batch-size 6 --epochs 100 --device 0 \
  --name E4_msft_decoupled
```

### 6.5 Negative-sample training

```bash
python train.py \
  --cfg models/yolomsft.yaml \
  --data data/NEU-DET-bgmix.yaml \
  --hyp data/hyps/hyp.scratch.yaml \
  --weights checkpoints/yolov5l.pt \
  --img 640 --batch-size 6 --epochs 100 --device 0 \
  --name E5_msft_bgmix
```

## 7) Validation Command

```bash
python val.py \
  --data data/NEU-DET.yaml \
  --weights runs/train/E1_msft_base/weights/best.pt \
  --img 640 --task val --device 0
```

## 8) Output Locations

- Training outputs: `runs/train/<exp_name>/`
- Best checkpoint: `runs/train/<exp_name>/weights/best.pt`
- Last checkpoint: `runs/train/<exp_name>/weights/last.pt`
- Validation outputs: `runs/val/<exp_name>/`

## 9) Weights Requirement

- Recommended: provide pretrained `checkpoints/yolov5l.pt`.
- Alternative: set `--weights ''` for training from scratch (slower convergence, usually lower stability).
