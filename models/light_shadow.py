import os
import cv2
from utils.image_utils import compute_light_anomaly_heatmap, plot_heatmap

# 用于检测图像中的光影异常（通过局部亮度对比）
def light_shadow_detection(image, mask, color_space='HSV', kernel_size=15):
    # 直接调用核心函数，计算光影异常热图
    anomaly_heatmap = compute_light_anomaly_heatmap(image, mask, color_space, kernel_size)
    return anomaly_heatmap




if __name__ == '__main__':
    test_image_path = os.path.abspath(os.path.join('data', 'processed', 'images', '1.jpg'))
    test_mask_path = os.path.abspath(os.path.join('data', 'processed', 'masks', '2.jpg'))
    
    # 读图和mask
    image = cv2.imread(test_image_path)
    mask = cv2.imread(test_mask_path, cv2.IMREAD_GRAYSCALE)
    
    if image is None or mask is None:
        print("检查下图像或mask路径哦！")
    else:
        anomaly_heatmap = light_shadow_detection(image, mask, color_space='HSV', kernel_size=15)
        print("光影异常热图搞定！")
        plot_heatmap(anomaly_heatmap)
