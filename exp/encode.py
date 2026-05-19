import matplotlib.pyplot as plt
import numpy as np

# 模型设置
models = ['Original PE', 'Removed PE', 'Random Init PE']
x = np.arange(len(models))

# 指标数值（根据你发的图片）
accuracy = [0.9937, 0.9916, 0.9926]
dice = [0.9581, 0.8930, 0.9544]
loss = [0.0527, 0.0907, 0.0548]

# 设置柱状图宽度
width = 0.25

# 创建图表
plt.figure(figsize=(10, 6))
plt.bar(x - width, accuracy, width, label='Accuracy')
plt.bar(x, dice, width, label='Dice')
plt.bar(x + width, loss, width, label='Loss')

# 设置图表信息
plt.xticks(x, models)
plt.ylabel('Metric Value')

plt.ylim(0, 1.05)  # 因为 Loss 在 0~1 之间偏小，如需更直观可使用第二个图专门显示 loss
plt.legend()
plt.grid(axis='y')
plt.tight_layout()
plt.show()
