import matplotlib.pyplot as plt

# 特征通道标签
features = ['Texture', 'Light', 'High-Freq', 'All']

# 对应的性能指标数据
accuracy = [0.9916, 0.9695, 0.8939, 0.9937]
dice = [0.9288, 0.9069, 0.8665, 0.9581]
auc = [0.99, 0.97, 0.97, 1.00]

x = range(len(features))
bar_width = 0.25

# 创建柱状图
plt.figure(figsize=(10, 6))
plt.bar([i - bar_width for i in x], accuracy, width=bar_width, label='Accuracy', color='#FDB813')
plt.bar(x, dice, width=bar_width, label='Dice', color='#F37021')
plt.bar([i + bar_width for i in x], auc, width=bar_width, label='AUC', color='#EF3E36')

# 添加标签和图例
plt.xticks(x, features)
plt.ylabel("Metric Value")
plt.ylim(0.8, 1.05)

plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.tight_layout()

plt.show()
