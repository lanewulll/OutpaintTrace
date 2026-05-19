import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from models.boundary_texture import boundary_texture_detection
from models.light_shadow import light_shadow_detection
from models.frequency_artifact import high_frequency_detection
from models.fusion_model import FusionTransformer

# 配置参数
CHECKPOINT_PATH = "checkpoints/fusion_epoch_12.pth"  # 修改为你训练好的checkpoint路径
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 256  # 与训练时保持一致
IMAGES_DIR = "data/val/images"   # 验证集图像目录
MASKS_DIR = "data/val/masks"     # 对应的 mask 目录

# 加载训练好的模型
model = FusionTransformer(in_channels=3, embed_dim=128, patch_size=16,
                          num_layers=4, num_heads=4, num_classes=2)
model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

def load_sample(filename):
    """加载图像和对应mask，并调整到目标尺寸"""
    img_path = os.path.join(IMAGES_DIR, filename)
    mask_path = os.path.join(MASKS_DIR, filename)  # 假设mask文件名与图像一致
    image = cv2.imread(img_path)  # BGR格式
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if image is None or mask is None:
        raise ValueError(f"无法加载 {filename}")
    # 调整图像和mask尺寸到 IMG_SIZE×IMG_SIZE
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
    # 二值化mask
    mask = (mask > 0).astype(np.uint8)
    return image, mask

def get_fused_features(image, mask):
    """
    按照DataLoader中的流程，调用三个特征提取函数，
    得到融合特征，形状为 (3, H, W)
    """
    _, texture_anomaly = boundary_texture_detection(image, mask, P=8, R=1, method='uniform')
    light_anomaly = light_shadow_detection(image, mask, color_space='HSV', kernel_size=15)
    high_freq = high_frequency_detection(image, mask, high_pass_radius=30)
    fused = np.stack([texture_anomaly, light_anomaly, high_freq], axis=0)
    return torch.tensor(fused, dtype=torch.float32)

def visualize_sample(filename):
    # 加载图像和mask
    image, mask = load_sample(filename)
    # 得到融合特征并添加 batch 维度 => (1, 3, H, W)
    fused_tensor = get_fused_features(image, mask).unsqueeze(0).to(DEVICE)
    
    # 模型推理
    with torch.no_grad():
        class_logits, seg_heatmap = model(fused_tensor)
    # 分类结果
    probs = torch.softmax(class_logits, dim=1)
    pred_class = torch.argmax(probs, dim=1).item()
    label_text = "Outpainting" if pred_class == 1 else "Original"
    
    # 获得分割热图（形状: (1, 1, H, W) -> (H, W)）并进行阈值处理
    seg_map = seg_heatmap.squeeze().cpu().numpy()
    thresh_val = 0.5
    ret, binary_map = cv2.threshold(seg_map, thresh_val, 255, cv2.THRESH_BINARY)
    # 生成修改区域的黑白mask：将预测为 outpainting 的区域显示为黑色
    modified_mask = 255 - binary_map.astype(np.uint8)
    
    if label_text == "Original":
        # 如果预测为 Original，则只显示原始图像（不显示 mask）
        plt.figure(figsize=(8, 8))
        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        plt.title("Prediction: Original (No Outpainting)", fontsize=20)
        plt.axis("off")
        plt.show()
    else:
        # 如果是 Outpainting，则显示输入图像、生成的修改区域mask以及mask叠加效果
        plt.figure(figsize=(18, 6))
        
        plt.subplot(1,3,1)
        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        plt.title("Input Image", fontsize=20)
        plt.axis("off")
        
        plt.subplot(1,3,2)
        plt.imshow(modified_mask, cmap='gray')
        plt.title("Modification Mask\n(Black = Outpainting)", fontsize=20)
        plt.axis("off")
        
        plt.subplot(1,3,3)
        # 叠加mask在原始图像上：将 mask 转换为3通道后半透明叠加
        mask_rgb = cv2.cvtColor(modified_mask, cv2.COLOR_GRAY2BGR)
        overlay = cv2.addWeighted(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), 0.7, mask_rgb, 0.3, 0)
        plt.imshow(overlay)
        plt.title(f"Prediction: {label_text}", fontsize=20)
        plt.axis("off")
        
        plt.show()

if __name__ == '__main__':
    # 指定测试图像文件名（应存在于 IMAGES_DIR 中）
    test_files = ["Places365_val_00004222.png"]  # 根据实际情况调整
    for fname in test_files:
        try:
            visualize_sample(fname)
        except Exception as e:
            print(f"处理 {fname} 出错: {e}")
