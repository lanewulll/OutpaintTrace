import os
import cv2
from utils.image_utils import compute_high_frequency_map, plot_frequency_map

def high_frequency_detection(image, mask, high_pass_radius=30):
    # 把彩色图转成灰度，方便后续FFT处理
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # 计算高频能量分布图，这里用FFT和高通滤波实现
    high_freq_map = compute_high_frequency_map(gray, mask, high_pass_radius)
    return high_freq_map






if __name__ == '__main__':
    # 测试用：设置测试图像和mask的绝对路径
    test_image_path = os.path.abspath(os.path.join('data', 'processed', 'images', '1.jpg'))
    test_mask_path = os.path.abspath(os.path.join('data', 'processed', 'masks', '2.jpg'))
    
    image = cv2.imread(test_image_path)
    mask = cv2.imread(test_mask_path, cv2.IMREAD_GRAYSCALE)
    
    if image is None or mask is None:
        print("检查下测试图像和mask的路径哦，可能写错了")
    else:
        high_freq_map = high_frequency_detection(image, mask, high_pass_radius=30)
        print("高频能量图搞定啦！")
        plot_frequency_map(high_freq_map)
