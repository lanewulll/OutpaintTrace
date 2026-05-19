import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
from tqdm import tqdm
# 引入三个特征提取模块
from models.boundary_texture import boundary_texture_detection
from models.light_shadow import light_shadow_detection
from models.frequency_artifact import high_frequency_detection
from models.fusion_model import FusionTransformer
from sklearn.metrics import confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt

# 加载图片、mask 和分割标签
class OutpaintingDataset(Dataset):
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
        # 根据 CSV 读取每个样本的文件名和标签
        filename, label = self.samples[idx]
        image_path = os.path.join(self.images_dir, filename)
        mask_path = os.path.join(self.masks_dir, filename)
        # 分割标签统一用 PNG 后缀
        seg_label_path = os.path.join(self.seg_labels_dir, os.path.splitext(filename)[0] + '.png')
    
        # 读图片、mask 和分割标签
        image = cv2.imread(image_path)           # 原始图片，BGR格式
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        seg_label = cv2.imread(seg_label_path, cv2.IMREAD_GRAYSCALE)
    
        if image is None or mask is None or seg_label is None:
            raise ValueError(f"读取文件失败：{filename}")
        
        # 把 mask 变成只有0和1
        mask = (mask > 0).astype(np.uint8)
        # 分割标签归一化到[0,1]
        seg_label = seg_label.astype(np.float32) / 255.0
        
        # 调用特征提取函数，得到三个异常热图
        _, texture_anomaly_map = boundary_texture_detection(image, mask, P=8, R=1, method='uniform')
        light_anomaly_map = light_shadow_detection(image, mask, color_space='HSV', kernel_size=15)
        high_freq_map = high_frequency_detection(image, mask, high_pass_radius=30)
        
        # 把三个热图按通道叠起来，形成融合特征（3, H, W）
        #fused_features = np.stack([texture_anomaly_map, light_anomaly_map, high_freq_map], axis=0)
        fused_features = np.stack([high_freq_map], axis=0)
        # 转换成 torch tensor
        fused_features = torch.tensor(fused_features, dtype=torch.float32)
        seg_label = torch.tensor(seg_label, dtype=torch.float32).unsqueeze(0)
        label = torch.tensor(label, dtype=torch.long)
    
        return fused_features, label, seg_label

# 计算 Dice 系数
def dice_coefficient(pred, target, smooth=1e-6):
    intersection = (pred * target).sum()
    dice = (2.0 * intersection + smooth) / (pred.sum() + target.sum() + smooth)
    return dice

# 单个 epoch 的训练过程
def train_epoch(model, dataloader, optimizer, criterion_cls, criterion_seg, device, alpha=0.5):
    model.train()
    running_loss = 0.0
    for fused_features, labels, seg_labels in tqdm(dataloader, desc="Training"):
        fused_features = fused_features.to(device)
        labels = labels.to(device)
        seg_labels = seg_labels.to(device)
        
        optimizer.zero_grad()
        logits, seg_heatmap = model(fused_features)
        loss_cls = criterion_cls(logits, labels)
        loss_seg = criterion_seg(seg_heatmap, seg_labels)
        loss = loss_cls + alpha * loss_seg
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    return running_loss / len(dataloader)

# 单个 epoch 的验证过程（记录指标及预测结果）
def validate_epoch(model, dataloader, criterion_cls, criterion_seg, device, alpha=0.5):
    model.eval()
    running_loss = 0.0
    total_acc = 0.0
    total_dice = 0.0
    num_batches = 0
    
    all_labels = []   # 保存真实标签
    all_probs = []    # 保存预测正类的概率
    
    with torch.no_grad():
        for fused_features, labels, seg_labels in tqdm(dataloader, desc="Validation"):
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
    train_images_dir = os.path.join(project_root, 'data', 'train', 'images')
    train_masks_dir = os.path.join(project_root, 'data', 'train', 'masks')
    train_seg_labels_dir = os.path.join(project_root, 'data', 'train', 'segmentation')
    train_class_labels_file = os.path.join(project_root, 'data', 'train', 'class_labels.csv')
    
    val_images_dir = os.path.join(project_root, 'data', 'val', 'images')
    val_masks_dir = os.path.join(project_root, 'data', 'val', 'masks')
    val_seg_labels_dir = os.path.join(project_root, 'data', 'val', 'segmentation')
    val_class_labels_file = os.path.join(project_root, 'data', 'val', 'class_labels.csv')
    
    train_dataset = OutpaintingDataset(train_images_dir, train_masks_dir, train_seg_labels_dir, train_class_labels_file)
    val_dataset = OutpaintingDataset(val_images_dir, val_masks_dir, val_seg_labels_dir, val_class_labels_file)
    
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=4)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FusionTransformer(in_channels=1, embed_dim=128, patch_size=16, num_layers=4, num_heads=4, num_classes=2)
    model.to(device)
    
    criterion_cls = nn.CrossEntropyLoss()
    criterion_seg = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    
    num_epochs = 12
    checkpoint_dir = os.path.join(project_root, 'checkpoints')
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    all_train_losses = []
    all_val_losses = []
    all_val_accs = []
    all_val_dices = []

    for epoch in range(num_epochs):
        train_loss = train_epoch(model, train_loader, optimizer, criterion_cls, criterion_seg, device, alpha=0.5)
        val_loss, val_acc, val_dice, _ = validate_epoch(model, val_loader, criterion_cls, criterion_seg, device, alpha=0.5)
        print(f"Epoch {epoch+1}/{num_epochs}: Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}, "
              f"Val Acc = {val_acc:.4f}, Val Dice = {val_dice:.4f}")
        checkpoint_path = os.path.join(checkpoint_dir, f"fusion_epoch_{epoch+1}.pth")
        torch.save(model.state_dict(), checkpoint_path)
        print(f"Checkpoint saved to {checkpoint_path}")
        all_train_losses.append(train_loss)
        all_val_losses.append(val_loss)
        all_val_accs.append(val_acc)
        all_val_dices.append(val_dice)
    
    # 保存最终的损失和指标数据
    np.savez("loss_metrics.npz", train_loss=np.array(all_train_losses), 
             val_loss=np.array(all_val_losses), 
             val_acc=np.array(all_val_accs), 
             val_dice=np.array(all_val_dices))
    
    # 绘制loss曲线图（单独输出）
    epochs = np.arange(1, num_epochs + 1)
    plt.figure()
    plt.plot(epochs, all_train_losses, 'r-o', label="Train Loss")
    plt.plot(epochs, all_val_losses, 'b-o', label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Curves")
    plt.legend()
    plt.grid(True)
    plt.show()
    
    # 绘制验证集指标曲线（准确率和 Dice）
    epochs = np.arange(1, num_epochs + 1)
    plt.figure()
    plt.plot(epochs, all_val_accs, 'g-o', label="Validation Accuracy")
    plt.plot(epochs, all_val_dices, 'b-o', label="Validation Dice")
    plt.xlabel("Epoch")
    plt.ylabel("Metric Value")
    plt.title("Validation Metrics Curves")
    plt.legend()
    plt.grid(True)
    plt.show()


if __name__ == '__main__':
    main()

