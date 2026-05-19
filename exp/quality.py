import matplotlib.pyplot as plt

# JPEG 压缩质量等级
qualities = [80, 85, 90, 95, 100]

# 不同压缩下的实验结果
accuracy = [0.5385, 0.5774, 0.7192, 0.9391, 0.9937]
dice =     [0.0508, 0.1802, 0.5155, 0.8964, 0.9581]
auc =      [0.31,   0.54,   0.86,   0.99,   1.00]
loss =     [4.3308, 3.5347, 1.8770, 0.2745, 0.0527]

# 创建图表
plt.figure(figsize=(10, 6))

# 绘制四条指标曲线
plt.plot(qualities, accuracy, marker='o', label='Accuracy')
plt.plot(qualities, dice, marker='s', label='Dice')
plt.plot(qualities, auc, marker='^', label='AUC')
plt.plot(qualities, loss, marker='d', label='Loss')

# 设置标签与标题
plt.xlabel('JPEG Compression Quality')
plt.ylabel('Metric Value')

plt.xticks(qualities)
plt.gca().invert_xaxis()  # 横轴从100降到80
plt.grid(True)
plt.legend()
plt.tight_layout()

# 显示图像
plt.show()
