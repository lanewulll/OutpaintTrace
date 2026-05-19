import os
import cv2
import numpy as np
import random
import csv

def letterbox_image_with_mask(image, target_size=(256, 256), interpolation=cv2.INTER_LINEAR):
    target_width, target_height = target_size
    # 如果是灰度图，shape只有 (H, W)
    if len(image.shape) == 2:
        original_height, original_width = image.shape
    else:
        original_height, original_width = image.shape[:2]

    scale = min(target_width / original_width, target_height / original_height)
    new_width = int(original_width * scale)
    new_height = int(original_height * scale)

    resized_img = cv2.resize(image, (new_width, new_height), interpolation=interpolation)

    pad_w = target_width - new_width
    pad_h = target_height - new_height
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top

    # 用镜像方式填充图像
    padded_img = cv2.copyMakeBorder(resized_img, pad_top, pad_bottom, pad_left, pad_right,
                                    borderType=cv2.BORDER_REFLECT)
    # 生成一个全1区域，再对填充边缘置0，得到掩码
    mask = np.ones((new_height, new_width), dtype=np.uint8)
    mask = cv2.copyMakeBorder(mask, pad_top, pad_bottom, pad_left, pad_right,
                              borderType=cv2.BORDER_CONSTANT, value=0)
    return padded_img, mask


def split_dataset(all_dir, target_size=(256, 256), split_ratios=(0.8, 0.1, 0.1)):
    images_dir = os.path.join(all_dir, 'images')
    seg_dir = os.path.join(all_dir, 'segmentation')
    csv_file = os.path.join(all_dir, 'class_labels.csv')

    # 读取 CSV 文件，跳表头
    samples = []
    with open(csv_file, 'r') as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) >= 2:
                if row[0].lower() == "filename":  # 忽略表头
                    continue
                filename, label = row
                samples.append((filename, int(label)))

    # 打乱
    random.shuffle(samples)
    total = len(samples)
    train_count = int(total * split_ratios[0])
    val_count = int(total * split_ratios[1])
    test_count = total - train_count - val_count

    train_samples = samples[:train_count]
    val_samples = samples[train_count:train_count+val_count]
    test_samples = samples[train_count+val_count:]

    base_dir = os.path.dirname(all_dir)
    train_dir = os.path.join(base_dir, 'train')
    val_dir = os.path.join(base_dir, 'val')
    test_dir = os.path.join(base_dir, 'test')

    # 在三个分割文件夹中创建 images, masks, segmentation 子文件夹
    for split_dir in [train_dir, val_dir, test_dir]:
        for sub in ['images', 'masks', 'segmentation']:
            os.makedirs(os.path.join(split_dir, sub), exist_ok=True)

    def process_and_save(filename, out_base_dir):
        img_path = os.path.join(images_dir, filename)
        # 分割标签统一保存为PNG格式
        seg_path = os.path.join(seg_dir, os.path.splitext(filename)[0] + '.png')
        
        image = cv2.imread(img_path)  # 读图（BGR）
        seg = cv2.imread(seg_path, cv2.IMREAD_GRAYSCALE)  # 读分割标签（灰度）
        
        if image is None or seg is None:
            print(f"警告：无法加载 {filename}")
            return
        
        # 对图像进行镜像填充，确保尺寸一致
        processed_img, mask = letterbox_image_with_mask(image, target_size, interpolation=cv2.INTER_LINEAR)
        # 对分割标签进行填充
        processed_seg, _ = letterbox_image_with_mask(seg, target_size, interpolation=cv2.INTER_NEAREST)
        
        # 保存处理后的文件
        out_img_path = os.path.join(out_base_dir, 'images', filename)
        out_mask_path = os.path.join(out_base_dir, 'masks', filename)
        out_seg_path = os.path.join(out_base_dir, 'segmentation', os.path.splitext(filename)[0] + '.png')
        
        cv2.imwrite(out_img_path, processed_img)
        cv2.imwrite(out_mask_path, mask)
        cv2.imwrite(out_seg_path, processed_seg)

    # 分别处理训练、验证和测试集
    for filename, label in train_samples:
        process_and_save(filename, train_dir)
    for filename, label in val_samples:
        process_and_save(filename, val_dir)
    for filename, label in test_samples:
        process_and_save(filename, test_dir)
    
    # 保存新的 CSV 文件
    train_csv = os.path.join(train_dir, 'class_labels.csv')
    with open(train_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerows(train_samples)
    
    val_csv = os.path.join(val_dir, 'class_labels.csv')
    with open(val_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerows(val_samples)
    
    test_csv = os.path.join(test_dir, 'class_labels.csv')
    with open(test_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerows(test_samples)
    
    print(f"拆分完成：总样本 {total} 个，训练集 {len(train_samples)} 个，验证集 {len(val_samples)} 个，测试集 {len(test_samples)} 个。")
    print(f"训练集存放在：{train_dir}")
    print(f"验证集存放在：{val_dir}")
    print(f"测试集存放在：{test_dir}")

if __name__ == '__main__':
    all_dir = os.path.join('data', 'all')
    split_dataset(all_dir, target_size=(256, 256), split_ratios=(0.8, 0.1, 0.1))
