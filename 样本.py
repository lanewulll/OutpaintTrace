import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# 路径配置
image_dir = "data/all/images"
seg_dir = "data/all/segmentation"

# 指定图片编号
indices = ['00000245', '00003316', '00003330', '00003354', '00003404']
filenames = [f"Places365_val_{idx}.png" for idx in indices]

def overlay_segmentation_red(image, mask, alpha=0.7):
    """叠加 segmentation 掩码为红色（表示 outpainting 区域）"""
    mask = (mask > 128).astype(np.uint8) * 255
    red_overlay = np.zeros_like(image)
    red_overlay[:, :, 2] = mask  # R通道填红色
    blended = cv2.addWeighted(image, 1.0, red_overlay, alpha, 0)
    return blended

def load_and_overlay(image_path, seg_path):
    image = cv2.imread(image_path)
    seg = cv2.imread(seg_path, cv2.IMREAD_GRAYSCALE)
    return overlay_segmentation_red(image, seg)

# 加载图像
results = []
for fname in filenames:
    image_path = os.path.join(image_dir, fname)
    seg_path = os.path.join(seg_dir, fname)
    if not (os.path.exists(image_path) and os.path.exists(seg_path)):
        print(f"[跳过] 缺失文件: {fname}")
        continue
    blended = load_and_overlay(image_path, seg_path)
    results.append(blended)

# 绘图展示
fig, axes = plt.subplots(1, len(results), figsize=(18, 4))
for i, (img, ax) in enumerate(zip(results, axes)):
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax.axis("off")



plt.show()
