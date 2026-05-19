import matplotlib.pyplot as plt

# 定义缩放比例及对应性能指标
scales = [100, 90, 80, 70, 60, 50, 40, 30]
accuracy = [0.9937, 0.9580, 0.9506, 0.9317, 0.9125, 0.8897, 0.5679, 0.5655]
dice =     [0.9581, 0.9287, 0.9170, 0.9145, 0.9010, 0.7625, 0.6933, 0.4938]
loss =     [0.0527, 0.1932, 0.2234, 0.2760, 0.3651, 0.5310, 2.6905, 2.1517]
auc =      [1.00,   0.99,   0.99,   0.99,   0.98,   0.95,   0.87,   0.68]

# 绘图
plt.figure(figsize=(10, 6))
plt.plot(scales, accuracy, marker='o', label='Test Accuracy')
plt.plot(scales, dice, marker='s', label='Test Dice')
plt.plot(scales, auc, marker='^', label='ROC-AUC')
plt.plot(scales, loss, marker='d', label='Test Loss')

# 设置图像属性
plt.xlabel('Image Scale (%)')
plt.ylabel('Metric Value')
plt.title('Performance under Different Image Resizing Scales')
plt.xticks(scales)
plt.gca().invert_xaxis()  # 将缩放比例从大到小排列
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
