import numpy as np
import cv2
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops
import matplotlib.pyplot as plt

# 计算图像的局部二值模式（LBP），提取纹理信息
def compute_lbp(image, P=8, R=1, method='uniform'):
    # 用 skimage 库的函数搞定LBP
    lbp = local_binary_pattern(image, P, R, method=method)
    return lbp


# 计算LBP直方图，只统计有效区域
def compute_lbp_histogram(lbp_image, mask=None, bins=None):
    if mask is not None:
        # 只取 mask > 0 的部分
        values = lbp_image[mask > 0]
    else:
        values = lbp_image.flatten()
    if bins is None:
        bins = int(lbp_image.max() + 1)
    if values.size == 0:
        # 没有效区域就返回均匀直方图，防止出错
        return np.ones(bins) / bins, np.linspace(0, bins, bins+1)
    hist, bin_edges = np.histogram(values, bins=bins, range=(0, bins), density=True)
    return hist, bin_edges


# 根据LBP生成异常热图，反映纹理不正常的地方
def compute_texture_anomaly_map(image, mask, P=8, R=1, method='uniform'):
    lbp = compute_lbp(image, P, R, method)
    hist, bin_edges = compute_lbp_histogram(lbp, mask)
    
    # 建立一个查表，记录每个LBP值出现的概率
    prob_lookup = np.zeros(len(hist))
    for i in range(len(hist)):
        prob_lookup[i] = hist[i]
    
    # 每个像素的异常得分 = 1 - 对应概率
    flat_lbp = lbp.flatten()
    anomaly_scores = np.array([1 - prob_lookup[int(val)] if int(val) < len(prob_lookup) else 1 for val in flat_lbp])
    anomaly_map = anomaly_scores.reshape(lbp.shape)
    
    # 把异常得分归一化到0-1之间
    anomaly_map = (anomaly_map - anomaly_map.min()) / (anomaly_map.max() - anomaly_map.min() + 1e-8)
    return lbp, anomaly_map


# 计算GLCM特征，描述图像的纹理关系
def compute_glcm_features(image, mask=None, distances=[1], angles=[0], levels=256):
    # 确保图像格式为 uint8
    if image.dtype != 'uint8':
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype('uint8')
    if mask is not None:
        valid_pixels = image[mask > 0]
        if valid_pixels.size == 0:
            raise ValueError("Mask 中没有有效区域。")
    else:
        valid_pixels = image.flatten()
    
    glcm = graycomatrix(image, distances=distances, angles=angles, levels=levels, symmetric=True, normed=True)
    contrast = graycoprops(glcm, 'contrast')[0, 0]
    correlation = graycoprops(glcm, 'correlation')[0, 0]
    energy = graycoprops(glcm, 'energy')[0, 0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
    features = {'contrast': contrast, 'correlation': correlation, 'energy': energy, 'homogeneity': homogeneity}
    return features


# 显示异常热图和原图对比
def plot_anomaly_map(image, anomaly_map, cmap='jet'):
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    # BGR转RGB，好看点
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    plt.imshow(image_rgb)
    plt.title("Original Image")
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    plt.imshow(anomaly_map, cmap=cmap)
    plt.title("Texture Anomaly Map")
    plt.axis('off')
    plt.show()


# 转换颜色空间，支持HSV和LAB
def convert_to_color_space(image, mode='HSV'):
    mode = mode.upper()
    if mode == 'HSV':
        return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    elif mode == 'LAB':
        return cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    else:
        raise ValueError("Unsupported color space. Choose 'HSV' or 'LAB'.")


# 计算光影异常热图，找出局部亮度偏差
def compute_light_anomaly_heatmap(image, mask, color_space='HSV', kernel_size=15):
    # 先把图片转换到指定颜色空间
    converted = convert_to_color_space(image, color_space)
    if color_space.upper() == 'HSV':
        brightness = converted[:, :, 2]  # HSV的V通道
    else:  # LAB中的L通道
        brightness = converted[:, :, 0]
    
    # 高斯模糊，计算局部均值
    local_mean = cv2.GaussianBlur(brightness, (kernel_size, kernel_size), 0)
    # 计算实际亮度和局部均值的差距
    anomaly = cv2.absdiff(brightness, local_mean)
    # mask为0的地方就置0
    anomaly[mask == 0] = 0
    # 归一化到0-1
    normalized = cv2.normalize(anomaly, None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    return normalized


# 显示光影异常热图
def plot_heatmap(heatmap, cmap='jet'):
    plt.figure(figsize=(6, 5))
    plt.imshow(heatmap, cmap=cmap)
    plt.colorbar()
    plt.title("Light Anomaly Heatmap")
    plt.axis('off')
    plt.show()


# 计算高频能量分布图，用FFT做高通滤波
def compute_high_frequency_map(image, mask, high_pass_radius=30):
    img_float = np.float32(image)
    dft = np.fft.fft2(img_float)
    dft_shift = np.fft.fftshift(dft)
    
    rows, cols = image.shape
    crow, ccol = rows // 2, cols // 2
    
    # 创建高通掩码，中心为0，其余为1
    mask_hp = np.ones((rows, cols), np.uint8)
    cv2.circle(mask_hp, (ccol, crow), high_pass_radius, 0, -1)
    
    dft_shift_filtered = dft_shift * mask_hp
    dft_filtered = np.fft.ifftshift(dft_shift_filtered)
    img_back = np.fft.ifft2(dft_filtered)
    img_back = np.abs(img_back)
    
    # 归一化结果到0-1
    high_freq_map = cv2.normalize(img_back, None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    # mask为0的地方强制设为0
    high_freq_map[mask == 0] = 0
    
    return high_freq_map


# 显示高频能量分布图
def plot_frequency_map(freq_map, cmap='hot'):
    plt.figure(figsize=(6, 5))
    plt.imshow(freq_map, cmap=cmap)
    plt.colorbar()
    plt.title("High Frequency Energy Map")
    plt.axis('off')
    plt.show()
