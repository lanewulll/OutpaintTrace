import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
from tqdm import tqdm
from models.boundary_texture import boundary_texture_detection
from models.light_shadow import light_shadow_detection
from models.frequency_artifact import high_frequency_detection
from models.fusion_model import FusionTransformer
from sklearn.metrics import confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt

# 定义 TestDataset 类，加载测试集数据
class TestDataset(Dataset):
    def __init__(self, images_dir, masks_dir, seg_labels_dir, class_labels_file, transform=None):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.seg_labels_dir = seg_labels_dir
        self.transform = transform
        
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
        # 分割标签文件统一用 PNG 格式保存
        seg_label_path = os.path.join(self.seg_labels_dir, os.path.splitext(filename)[0] + '.png')
        
        # 读入图像、mask 和分割标签
        image = cv2.imread(image_path)  # BGR 格式
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        seg_label = cv2.imread(seg_label_path, cv2.IMREAD_GRAYSCALE)
        
        if image is None or mask is None or seg_label is None:
            raise ValueError(f"读取文件失败：{filename}")
        
        # 将 mask 二值化
        mask = (mask > 0).astype(np.uint8)
        # 分割标签归一化到 [0, 1]
        seg_label = seg_label.astype(np.float32) / 255.0
        
        # 调用三个特征提取模块，得到异常热图
        _, texture_anomaly_map = boundary_texture_detection(image, mask, P=8, R=1, method='uniform')
        light_anomaly_map = light_shadow_detection(image, mask, color_space='HSV', kernel_size=15)
        high_freq_map = high_frequency_detection(image, mask, high_pass_radius=30)
        
        # 叠加三个异常热图，形成融合特征 (3, H, W)
        #fused_features = np.stack([texture_anomaly_map, light_anomaly_map, high_freq_map], axis=0)
        fused_features = np.stack([high_freq_map], axis=0)
        fused_features = torch.tensor(fused_features, dtype=torch.float32)
        seg_label = torch.tensor(seg_label, dtype=torch.float32).unsqueeze(0)
        label = torch.tensor(label, dtype=torch.long)
        
        return fused_features, label, seg_label

# 定义 Dice 系数计算函数
def dice_coefficient(pred, target, smooth=1e-6):
    intersection = (pred * target).sum()
    dice = (2.0 * intersection + smooth) / (pred.sum() + target.sum() + smooth)
    return dice

# 定义 evaluate 函数，在测试集上计算指标并记录预测结果
def evaluate(model, dataloader, criterion_cls, criterion_seg, device, alpha=0.5):
    model.eval()
    running_loss = 0.0
    total_acc = 0.0
    total_dice = 0.0
    num_batches = 0
    
    all_labels = []   # 保存真实标签
    all_probs = []    # 保存预测正类的概率
    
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
            
            probs = torch.softmax(logits, dim=1)[:, 1]  # 正类的概率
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
    
    metrics = {
        'labels': np.array(all_labels),
        'probs': np.array(all_probs)
    }
    
    return avg_loss, avg_acc, avg_dice, metrics

def main():
    project_root = os.path.abspath(os.getcwd())
    # 测试集路径设定
    test_images_dir = os.path.join(project_root, 'data', 'test', 'images')
    test_masks_dir = os.path.join(project_root, 'data', 'test', 'masks')
    test_seg_labels_dir = os.path.join(project_root, 'data', 'test', 'segmentation')
    test_class_labels_file = os.path.join(project_root, 'data', 'test', 'class_labels.csv')
    
    test_dataset = TestDataset(test_images_dir, test_masks_dir, test_seg_labels_dir, test_class_labels_file)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=4)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FusionTransformer(in_channels=1, embed_dim=128, patch_size=16, 
                              num_layers=4, num_heads=4, num_classes=2)
    # 加载训练好的模型checkpoint（请根据实际路径修改）
    checkpoint_path = "checkpoints/fusion_epoch_12.pth"
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    
    criterion_cls = nn.CrossEntropyLoss()
    criterion_seg = nn.BCEWithLogitsLoss()
    
    avg_loss, avg_acc, avg_dice, metrics = evaluate(model, test_loader, criterion_cls, criterion_seg, device, alpha=0.5)
    
    print(f"Test Loss: {avg_loss:.4f}")
    print(f"Test Accuracy: {avg_acc:.4f}")
    print(f"Test Dice: {avg_dice:.4f}")
    
    # 绘制混淆矩阵，并在每个区域显示对应的数字
    pred_labels = (metrics['probs'] >= 0.5).astype(int)
    cm = confusion_matrix(metrics['labels'], pred_labels)
    print("Confusion Matrix:")
    print(cm)
    
    plt.figure()
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ["Original", "Outpainting"])
    plt.yticks(tick_marks, ["Original", "Outpainting"])
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    # 在热图上标注数字
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     horizontalalignment="center",
                     color="white" if cm[i, j] > cm.max()/2. else "black")
    plt.show()
    
    # 计算 ROC 曲线与 AUC
    fpr, tpr, _ = roc_curve(metrics['labels'], metrics['probs'])
    roc_auc = auc(fpr, tpr)
    
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f"ROC curve (area = {roc_auc:0.2f})")
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic")
    plt.legend(loc="lower right")
    plt.show()

if __name__ == '__main__':
    main()
