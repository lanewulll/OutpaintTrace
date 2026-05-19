import os
import cv2
from utils.image_utils import (
    compute_texture_anomaly_map,  # 生成纹理异常热图的核心函数
    compute_lbp_histogram,        # 计算LBP直方图
    compute_glcm_features,        # 计算GLCM纹理特征
    plot_anomaly_map              # 显示异常热图
)

def boundary_texture_detection(image, mask, P=8, R=1, method='uniform'):
    # 把BGR图转换成灰度图，方便处理纹理
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # 通过LBP计算纹理异常热图
    lbp, anomaly_map = compute_texture_anomaly_map(gray, mask, P, R, method)
    
    # 只对有效区域计算LBP直方图
    lbp_hist, _ = compute_lbp_histogram(lbp, mask)
    
    # 利用GLCM补充纹理信息
    glcm_feats = compute_glcm_features(gray, mask)
    
    # 将全局纹理特征合并成一个字典
    texture_features = {
        'lbp_histogram': lbp_hist,
        'glcm': glcm_feats
    }
    
    return texture_features, anomaly_map





if __name__ == '__main__':
    # 调试用的测试代码
    test_image_path = os.path.join('data', 'processed', 'images', '1.jpg')
    test_mask_path = os.path.join('data', 'processed', 'masks', '2.jpg')
    
    image = cv2.imread(test_image_path)
    mask = cv2.imread(test_mask_path, cv2.IMREAD_GRAYSCALE)
    
    if image is None or mask is None:
        print("请检查测试图像和掩码的路径")
    else:
        texture_features, anomaly_map = boundary_texture_detection(image, mask)
        print("全局纹理特征：", texture_features)
        # 展示原图和纹理异常热图对比
        plot_anomaly_map(image, anomaly_map)
