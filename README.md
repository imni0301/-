# 钢材表面缺陷检测系统

本项目是毕业设计《基于多尺度特征的钢材表面缺陷检测系统设计》的代码整理版。系统以 YOLOv5l 为基础，面向 NEU-DET 钢材表面缺陷数据集，支持 crazing、inclusion、patches、pitted_surface、rolled-in_scale、scratches 六类缺陷检测。

整理后的仓库聚焦三部分：

- 改进模型：多尺度特征融合、轻量分支化检测头、Focal Loss、负样本训练配置。
- 训练验证：NEU-DET 数据配置、超参数配置、训练脚本、验证脚本和评估指标输出。
- 可视化系统：基于 Streamlit 的单图、多图、文件夹检测，支持结果可视化、统计分析、明细筛选和 CSV 导出。

## 项目结构

```text
.
├── data/                         # NEU-DET 数据集配置、超参数、负样本构建脚本
├── deploy/                       # Streamlit 系统与推理封装、小型评估图表
├── examples/                     # 每类缺陷的示例图片
├── models/                       # YOLOv5l/MSFT 模型结构
├── utils/                        # 训练、验证、推理所需工具代码
├── weights/                      # 本地权重目录，best.pt 不提交到 GitHub
├── train.py                      # 模型训练入口
├── val.py                        # 模型验证入口
├── detect.py                     # 命令行推理入口
├── export.py                     # 模型导出入口
└── requirements.txt              # Python 依赖
```

## 环境配置

建议使用 Python 3.8 到 3.10：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

如果使用 GPU，请根据本机 CUDA 版本安装匹配的 PyTorch，例如：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## 权重文件

训练得到的 `best.pt` 文件较大，普通 GitHub 仓库不适合直接提交。请将权重放在：

```text
weights/best.pt
```

当前本地已按这个路径整理，推送 GitHub 时该文件会被 `.gitignore` 排除。后续可以用 GitHub Releases、网盘或 Git LFS 单独管理权重。

## 运行检测系统

```bash
streamlit run deploy/app.py
```

系统启动后可在侧边栏选择权重、设备、置信度阈值、IoU 阈值和输入尺寸，并在页面中上传单张图片、多张图片或文件夹图片进行检测。

## 命令行推理

```bash
python detect.py --weights weights/best.pt --source examples --img 640 --conf-thres 0.15
```

检测结果默认保存到 `runs/detect/`，该目录不会提交到 GitHub。

## 训练

数据集需整理为 YOLO 格式：

```text
dataset/
├── train/
│   ├── images/
│   └── labels/
└── val/
    ├── images/
    └── labels/
```

训练命令示例：

```bash
python train.py \
  --data data/NEU-DET.yaml \
  --cfg models/yolomsft_decoupled.yaml \
  --hyp data/hyps/hyp.focal.yaml \
  --weights '' \
  --img 640 \
  --batch-size 6 \
  --epochs 100 \
  --device 0
```

如需加入负样本训练，可先使用：

```bash
python data/scripts/build_negative_dataset.py
```

再使用 `data/NEU-DET-bgmix.yaml` 进行训练。

## 验证

```bash
python val.py --data data/NEU-DET.yaml --weights weights/best.pt --img 640 --task val
```

系统页面会自动读取 `results.csv`、`PR_curve.png`、`P_curve.png`、`R_curve.png`、`confusion_matrix.png` 等评估文件，用于展示模型评估结果。

## 导出结果

Streamlit 系统支持导出三类 CSV：

- `defect_counts.csv`：每张图片各缺陷类别数量统计。
- `detection_details.csv`：每个检测框的类别、置信度和坐标。
- `summary.csv`：批次级摘要。
