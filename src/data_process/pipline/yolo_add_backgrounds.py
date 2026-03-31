import os
import random
import shutil

def add_negative_samples():
    # ================= 配置路径 =================
    # 负样本源文件夹
    neg_source_dir = r"E:\GraduationThesis\data\01_raw\yolo\negative_samples\images"
    
    # 目标文件夹 (train)
    train_img_dir = r"E:\GraduationThesis\data\02_interim\pipline\yolo\images\train"
    train_lbl_dir = r"E:\GraduationThesis\data\02_interim\pipline\yolo\labels\train"
    
    # 目标文件夹 (val)
    val_img_dir = r"E:\GraduationThesis\data\02_interim\pipline\yolo\images\val"
    val_lbl_dir = r"E:\GraduationThesis\data\02_interim\pipline\yolo\labels\val"
    
    # 设置负样本比例 (例如 0.1 表示负样本数量为正样本的 10%)
    ratio = 0.2
    # ============================================

    # 1. 获取所有可用的负样本图片
    valid_exts = ('.jpg', '.png', '.jpeg', '.bmp')
    all_neg_images = [f for f in os.listdir(neg_source_dir) if f.lower().endswith(valid_exts)]
    total_available_neg = len(all_neg_images)
    
    if total_available_neg == 0:
        print("❌ 错误：在负样本源文件夹中没有找到图片！")
        return

    # 2. 统计现有的 train 和 val 图片数量
    train_imgs = [f for f in os.listdir(train_img_dir) if f.lower().endswith(valid_exts)]
    val_imgs = [f for f in os.listdir(val_img_dir) if f.lower().endswith(valid_exts)]
    
    train_count = len(train_imgs)
    val_count = len(val_imgs)
    
    # 3. 计算需要添加的负样本数量
    need_train_neg = int(train_count * ratio)
    need_val_neg = int(val_count * ratio)
    total_needed = need_train_neg + need_val_neg

    print(f"📊 当前数据量: Train={train_count}张, Val={val_count}张")
    print(f"🎯 计划按 {ratio*100}% 比例添加负样本: Train需 {need_train_neg}张, Val需 {need_val_neg}张")
    print(f"📦 源文件夹共有负样本 {total_available_neg}张")

    # 4. 检查负样本存量是否足够
    if total_available_neg < total_needed:
        print(f"⚠️ 警告：负样本数量不足！需要 {total_needed} 张，但只有 {total_available_neg} 张。")
        print("将按比例分配现有的所有负样本...")
        # 重新按比例分配现有的
        need_train_neg = int(total_available_neg * (train_count / (train_count + val_count)))
        need_val_neg = total_available_neg - need_train_neg

    # 5. 随机打乱负样本，确保每次抽取都是随机的，且 train 和 val 不会重复
    random.shuffle(all_neg_images)
    
    # 切片分配任务清单
    train_neg_list = all_neg_images[:need_train_neg]
    val_neg_list = all_neg_images[need_train_neg : need_train_neg + need_val_neg]

    # 6. 定义执行复制和创建标签的函数
    def process_samples(sample_list, target_img_dir, target_lbl_dir, dataset_name):
        count = 0
        for img_name in sample_list:
            # 复制图片
            src_img_path = os.path.join(neg_source_dir, img_name)
            dst_img_path = os.path.join(target_img_dir, img_name)
            shutil.copy2(src_img_path, dst_img_path)
            
            # 创建同名空 txt 文件
            txt_name = os.path.splitext(img_name)[0] + ".txt"
            dst_txt_path = os.path.join(target_lbl_dir, txt_name)
            with open(dst_txt_path, 'w') as f:
                pass # 什么都不写，这就是空文件
            
            count += 1
        print(f"✅ 成功向 {dataset_name} 集添加了 {count} 张负样本及空标签。")

    # 7. 开始执行
    print("-" * 30)
    process_samples(train_neg_list, train_img_dir, train_lbl_dir, "Train")
    process_samples(val_neg_list, val_img_dir, val_lbl_dir, "Val")
    print("-" * 30)
    print("🎉 负样本添加完毕！")

if __name__ == "__main__":
    add_negative_samples()