import numpy as np
import matplotlib.pyplot as plt

# 加载 npz 文件
data = np.load("loss_metrics.npz")
train_loss = data["train_loss"]
val_loss = data["val_loss"]
val_acc = data["val_acc"]
val_dice = data["val_dice"]

epochs = np.arange(1, len(train_loss) + 1)

plt.figure(figsize=(12, 5))

# 绘制损失曲线
plt.subplot(1, 2, 1)
plt.plot(epochs, train_loss, label="Train Loss", marker='o')
plt.plot(epochs, val_loss, label="Validation Loss", marker='o')
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss Curve")
plt.legend()
plt.grid(True)

# 绘制验证准确率和 Dice 曲线
plt.subplot(1, 2, 2)
plt.plot(epochs, val_acc, label="Validation Accuracy", marker='o')
plt.plot(epochs, val_dice, label="Validation Dice", marker='o')
plt.xlabel("Epoch")
plt.ylabel("Metric")
plt.title("Validation Metrics")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()
