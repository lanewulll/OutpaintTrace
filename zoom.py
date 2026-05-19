import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from models.fusion_model import FusionTransformer
from models.boundary_texture import boundary_texture_detection
from models.light_shadow import light_shadow_detection
from models.frequency_artifact import high_frequency_detection
from sklearn.metrics import confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
from tqdm import tqdm
import torch.nn as nn

# 从 data_loader.py 导入 letterbox_image_with_mask 进行预处理
from data_loader import letterbox_image_with_mask

# 目标尺寸，与训练时一致
TARGET_SIZE = (256, 256)

# 定义 TestDataset，加载测试数据并在加载时先进行压缩缩放，再利用 letterbox_image_with_mask 进行预处理
class TestDataset(Dataset):
    def __init__(self, images_dir, masks_dir, seg_labels_dir, class_labels_file, transform=None, quality=50, scale=1.0):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.seg_labels_dir = seg_labels_dir
        self.transform = transform
        self.quality = quality
        self.scale = scale
        self.samples = []
        with open(class_labels_file, 'r') as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) == 2:
                    filename, label = parts
                    self.samples.append((filename, int(label)))
                    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        filename, label = self.samples[idx]
        image_path = os.path.join(self.images_dir, filename)
        mask_path = os.path.join(self.masks_dir, filename)
        seg_label_path = os.path.join(self.seg_labels_dir, os.path.splitext(filename)[0] + '.png')
        
        # 读取原始图像及 mask
        image = cv2.imread(image_path)  # BGR 格式
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        seg_label = cv2.imread(seg_label_path, cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None or seg_label is None:
            raise ValueError(f"读取文件失败：{filename}")
        
        # 对图像和 mask 先进行压缩和缩放处理（模拟后处理效果）
        image = compress_and_scale_image(image, quality=self.quality, scale=self.scale)
        mask = compress_and_scale_mask(mask, scale=self.scale)
        # 对 seg_label 可不做压缩（或保留原样），这里我们保持与图像预处理一致
        seg_label = cv2.resize(seg_label, TARGET_SIZE, interpolation=cv2.INTER_NEAREST)
        
        # 然后使用 letterbox_image_with_mask 对 image、mask、seg_label 进行预处理，保证输出尺寸 TARGET_SIZE
        processed_img, _ = letterbox_image_with_mask(image, target_size=TARGET_SIZE, interpolation=cv2.INTER_LINEAR)
        processed_mask, _ = letterbox_image_with_mask(mask, target_size=TARGET_SIZE, interpolation=cv2.INTER_LINEAR)
        processed_seg, _ = letterbox_image_with_mask(seg_label, target_size=TARGET_SIZE, interpolation=cv2.INTER_NEAREST)
        processed_mask = (processed_mask > 0).astype(np.uint8)
        
        # 归一化图像与 seg_label（mask保持二值）
        processed_img = processed_img.astype(np.float32) / 255.0
        processed_seg = processed_seg.astype(np.float32) / 255.0
        
        # 调用三个特征提取函数，注意均用预处理后的 image 和 mask
        _, texture_anomaly_map = boundary_texture_detection(processed_img, processed_mask, P=8, R=1, method='uniform')
        light_anomaly_map = light_shadow_detection(processed_img, processed_mask, color_space='HSV', kernel_size=15)
        high_freq_map = high_frequency_detection(processed_img, processed_mask, high_pass_radius=30)
        
        # 将三个异常热图叠加为融合特征（3, H, W）
        fused_features = np.stack([texture_anomaly_map, light_anomaly_map, high_freq_map], axis=0)
        fused_features = torch.tensor(fused_features, dtype=torch.float32)
        processed_seg = torch.tensor(processed_seg, dtype=torch.float32).unsqueeze(0)
        label = torch.tensor(label, dtype=torch.long)
        
        return fused_features, label, processed_seg

# 定义 Dice 计算函数
def dice_coefficient(pred, target, smooth=1e-6):
    intersection = (pred * target).sum()
    dice = (2.0 * intersection + smooth) / (pred.sum() + target.sum() + smooth)
    return dice

# evaluate 函数，遍历测试集，计算指标
def evaluate(model, dataloader, criterion_cls, criterion_seg, device, alpha=0.5):
    model.eval()
    running_loss = 0.0
    total_acc = 0.0
    total_dice = 0.0
    num_batches = 0
    all_labels = []
    all_probs = []
    with torch.no_grad():
        for fused_features, labels, seg_labels in tqdm(dataloader, desc="Test Evaluation"):
            fused_features = fused_features.to(device)
            labels = labels.to(device)
            seg_labels = seg_labels.to(device)
            
            logits, seg_heatmap = model(fused_features)
            loss_cls = criterion_cls(logits, labels)
            loss_seg = criterion_seg(seg_heatmap, seg_labels)
            loss = loss_cls + alpha * loss_seg
            running_loss += loss.item()
            
            preds = logits.argmax(dim=1)
            batch_acc = (preds == labels).float().mean().item()
            total_acc += batch_acc
            
            probs = torch.softmax(logits, dim=1)[:, 1]
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
            seg_prob = torch.sigmoid(seg_heatmap)
            seg_pred = (seg_prob > 0.5).float()
            batch_dice = dice_coefficient(seg_pred, seg_labels).item()
            total_dice += batch_dice
            
            num_batches += 1
    avg_loss = running_loss / len(dataloader)
    avg_acc = total_acc / num_batches
    avg_dice = total_dice / num_batches
    metrics = {'labels': np.array(all_labels), 'probs': np.array(all_probs)}
    return avg_loss, avg_acc, avg_dice, metrics

# 压缩和缩放处理函数
def compress_and_scale_image(image, quality=50, scale=1.0):
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    result, encimg = cv2.imencode('.jpg', image, encode_param)
    if not result:
        raise Exception("图像压缩编码失败")
    image_compressed = cv2.imdecode(encimg, 1)
    if scale != 1.0:
        h, w = image_compressed.shape[:2]
        new_w = int(w * scale)
        new_h = int(h * scale)
        image_compressed = cv2.resize(image_compressed, (new_w, new_h))
    return image_compressed

def compress_and_scale_mask(mask, scale=1.0):
    if scale != 1.0:
        h, w = mask.shape
        new_w = int(w * scale)
        new_h = int(h * scale)
        mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    return mask

def main():
    project_root = os.path.abspath(os.getcwd())
    # 原始测试集的文件夹（未处理）
    test_images_dir = os.path.join(project_root, 'data', 'test', 'images')
    test_masks_dir = os.path.join(project_root, 'data', 'test', 'masks')
    test_seg_labels_dir = os.path.join(project_root, 'data', 'test', 'segmentation')
    test_class_labels_file = os.path.join(project_root, 'data', 'test', 'class_labels.csv')
    
    # 定义压缩后数据存放目录
    compressed_images_dir = os.path.join(project_root, 'data', 'test', 'images_compressed')
    compressed_masks_dir = os.path.join(project_root, 'data', 'test', 'masks_compressed')
    os.makedirs(compressed_images_dir, exist_ok=True)
    os.makedirs(compressed_masks_dir, exist_ok=True)
    
    # 设置压缩质量和缩放比例（实验参数，可调整）
    quality = 100    # 质量越低，压缩越强
    scale = 0.3     # 例如缩小为原来的90%
    
    # 对测试集图片与mask进行压缩缩放处理
    image_files = [f for f in os.listdir(test_images_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    for fname in tqdm(image_files, desc="Processing Test Images"):
        in_path = os.path.join(test_images_dir, fname)
        image = cv2.imread(in_path)
        if image is None:
            continue
        image_proc = compress_and_scale_image(image, quality=quality, scale=scale)
        out_path = os.path.join(compressed_images_dir, fname)
        cv2.imwrite(out_path, image_proc)
        
        # 处理 mask
        mask_path = os.path.join(test_masks_dir, fname)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is not None:
            mask_proc = compress_and_scale_mask(mask, scale=scale)
            out_mask_path = os.path.join(compressed_masks_dir, fname)
            cv2.imwrite(out_mask_path, mask_proc)
    print(f"Processed {len(image_files)} images and masks, saved to {compressed_images_dir} and {compressed_masks_dir}.")
    
    # 构造测试集：利用压缩后图片和mask，再经过预处理保证尺寸统一
    test_dataset = TestDataset(compressed_images_dir, compressed_masks_dir, test_seg_labels_dir, test_class_labels_file,
                                transform=None, quality=quality, scale=scale)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=4)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FusionTransformer(in_channels=3, embed_dim=128, patch_size=16, 
                              num_layers=4, num_heads=4, num_classes=2)
    checkpoint_path = "checkpoints/fusion_epoch_12.pth"  # 修改为实际模型路径
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    
    criterion_cls = nn.CrossEntropyLoss()
    criterion_seg = nn.BCEWithLogitsLoss()
    
    avg_loss, avg_acc, avg_dice, metrics = evaluate(model, test_loader, criterion_cls, criterion_seg, device, alpha=0.5)
    
    print(f"Compressed Test Loss: {avg_loss:.4f}")
    print(f"Compressed Test Accuracy: {avg_acc:.4f}")
    print(f"Compressed Test Dice: {avg_dice:.4f}")
    
    # 绘制混淆矩阵
    pred_labels = (metrics['probs'] >= 0.5).astype(int)
    cm = confusion_matrix(metrics['labels'], pred_labels)
    print("Confusion Matrix:")
    print(cm)
    
    plt.figure()
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title("Confusion Matrix (Compressed Test)")
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ["Original", "Outpainting"])
    plt.yticks(tick_marks, ["Original", "Outpainting"])
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     horizontalalignment="center",
                     color="white" if cm[i, j] > cm.max()/2. else "black")
    plt.show()
    
    # 绘制 ROC 曲线与计算 AUC
    fpr, tpr, _ = roc_curve(metrics['labels'], metrics['probs'])
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f"ROC curve (area = {roc_auc:0.2f})")
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic (Compressed Test)")
    plt.legend(loc="lower right")
    plt.show()

if __name__ == '__main__':
    main()
