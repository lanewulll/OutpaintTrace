# OutpaintTrace

OutpaintTrace 是一个面向 AI 扩图（Outpainting）的图像取证研究原型。它尝试判断一张图像是否经过扩图，并输出疑似扩图区域的分割热图。

项目主题为“面向 AI 扩图的取证方法设计与实现”。`框架.drawio` 中的流程图显示了完整思路：输入图像经过 256x256 预处理后，提取边界纹理、光影一致性和频域伪影特征，再送入 Transformer Encoder，分别产生分类结果和分割热图。

## 它是什么

这是一个图像取证/深度学习实验项目，不是完整产品。当前代码主要由四部分组成：

- 数据预处理：把原始图像、分割标注和有效区域 mask 统一处理到 256x256。
- 手工特征提取：基于 LBP/GLCM 的边界纹理异常、HSV/LAB 亮度差异、高通 FFT 高频伪影。
- 融合模型：`FusionTransformer` 将异常热图切成 patch token，通过 Transformer 做二分类和像素级异常热图预测。
- 实验脚本：训练、测试、可视化、缩放/JPEG 压缩鲁棒性曲线、消融柱状图。

## 项目结构

```text
.
├── data_loader.py              # 数据集拆分与 letterbox 预处理
├── train.py                    # 训练入口，默认使用 1 通道高频特征
├── test.py                     # 测试入口，输出 Loss/Accuracy/Dice/Confusion Matrix/ROC
├── visualization.py            # 单张样本可视化
├── zoom.py                     # 压缩与缩放鲁棒性测试脚本
├── loss.py                     # loss_metrics.npz 曲线可视化
├── models/
│   ├── boundary_texture.py     # 边界纹理异常特征
│   ├── light_shadow.py         # 光影异常特征
│   ├── frequency_artifact.py   # 高频伪影特征
│   └── fusion_model.py         # Transformer 分类与分割模型
├── utils/
│   └── image_utils.py          # LBP、GLCM、亮度差异、FFT 等底层工具
├── exp/                        # 实验绘图脚本与结果图
└── 框架.drawio / 框架.png       # 模型框架图
```

公开仓库不会包含本地数据集、模型 checkpoint、训练指标缓存、数据样本图或含个人信息的论文文档。

## 环境安装

建议使用虚拟环境：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

如果使用 CUDA，请根据本机 CUDA 版本优先安装对应的 PyTorch 版本，再安装其他依赖。

## 数据格式

训练和测试脚本默认读取以下目录：

```text
data/
├── all/
│   ├── images/
│   ├── segmentation/
│   └── class_labels.csv
├── train/
├── val/
└── test/
```

`class_labels.csv` 每行格式：

```csv
filename,label
Places365_val_00000001.png,0
Places365_val_00000002.png,1
```

标签约定：

- `0`: 原始图像
- `1`: AI 扩图图像

分割标注文件默认与图片同名但使用 `.png` 后缀，存放在对应 split 的 `segmentation/` 目录。

## 使用方法

拆分并预处理数据：

```bash
python3 data_loader.py
```

训练模型：

```bash
python3 train.py
```

测试模型：

```bash
python3 test.py
```

查看训练曲线：

```bash
python3 loss.py
```

单张样本可视化：

```bash
python3 visualization.py
```

## 当前模型流程

1. 输入图像和 mask。
2. 提取异常热图：
   - `boundary_texture_detection`: LBP/GLCM 纹理异常。
   - `light_shadow_detection`: 局部亮度/阴影异常。
   - `high_frequency_detection`: FFT 高频能量异常。
3. 将异常热图作为通道输入 `FusionTransformer`。
4. Transformer 的 `[CLS]` token 输出二分类结果。
5. patch token 经分割头还原为 256x256 异常热图。

注意：`train.py` 和 `test.py` 当前默认只启用高频特征，即 `in_channels=1`。`visualization.py` 和 `zoom.py` 当前按三通道融合写法加载模型，即 `in_channels=3`。如果直接复用同一个 checkpoint，需要统一特征通道数。

## 已知问题

- `requirements.txt` 原本为空，已经补齐主要依赖。
- 当前训练、测试、可视化脚本之间的输入通道数不一致，1 通道 checkpoint 无法直接加载到 3 通道模型。
- `train.py` / `test.py` 内的数据集类重复，后续应抽到共享模块。
- 多数参数写死在脚本中，例如 batch size、epoch、checkpoint 路径、特征通道、压缩质量和缩放比例。
- `data_loader.py` 随机划分未设置随机种子，实验复现性不足。
- `zoom.py` 会先写出压缩后的图片，再在 Dataset 中再次执行压缩缩放，容易造成重复后处理。
- 当前没有单元测试、配置文件、日志保存、模型指标导出和命令行参数。

## 发展方向

- 统一实验配置：引入 YAML/JSON 或 argparse，集中管理通道数、路径、训练参数和 checkpoint。
- 固化 1 通道/3 通道两套实验：让高频单特征、三特征融合、消融实验都有独立配置和结果目录。
- 提升分割质量：尝试 UNet/SegFormer 风格 decoder，或在 Transformer 后加入轻量上采样模块。
- 加强鲁棒性：系统测试 JPEG 压缩、缩放、裁剪、噪声、社交平台二次压缩。
- 增加可解释性：保存三类异常热图、最终热图和叠加图，便于论文展示和误差分析。
- 完善工程化：拆分 `datasets/`、`features/`、`models/`、`scripts/`，增加测试和可复现实验日志。
- 建立基线对比：与纯 CNN、纯 ViT、频域模型、ELA/noiseprint 类取证方法进行比较。
