import os
import shutil

def copy_dataset_files():
    # --- 1. 路径定义 ---
    json_dir = r"E:\GraduationThesis\data\02_interim\pipline\qwen\train\reasons"
    src_img_dir = r"E:\GraduationThesis\data\01_raw\yolo\positive_samples\images"
    src_lbl_dir = r"E:\GraduationThesis\data\01_raw\yolo\positive_samples\labels"

    dst_img_dir = r"E:\GraduationThesis\data\02_interim\pipline\yolo\images\train"
    dst_lbl_dir = r"E:\GraduationThesis\data\02_interim\pipline\yolo\labels\train"

    # 创建目标文件夹
    os.makedirs(dst_img_dir, exist_ok=True)
    os.makedirs(dst_lbl_dir, exist_ok=True)

    # --- 2. 提取并去重编号 ---
    target_ids = set()
    print("正在扫描 JSON 文件提取编号...")
    
    for filename in os.listdir(json_dir):
        if filename.endswith(".json"):
            # 提取前四位，例如 '0040_1.json' -> '0040'
            file_id = filename[:4]
            target_ids.add(file_id)

    print(f"共发现 {len(target_ids)} 个不重复的编号。开始复制文件...")

    # --- 3. 复制图片和标签 ---
    success_count = 0
    for file_id in target_ids:
        img_name = f"{file_id}.jpg"
        lbl_name = f"{file_id}.txt"

        src_img_path = os.path.join(src_img_dir, img_name)
        src_lbl_path = os.path.join(src_lbl_dir, lbl_name)

        # 复制图片
        if os.path.exists(src_img_path):
            shutil.copy2(src_img_path, os.path.join(dst_img_dir, img_name))
            img_ok = True
        else:
            print(f"警告: 找不到图片 {src_img_path}")
            img_ok = False

        # 复制标签
        if os.path.exists(src_lbl_path):
            shutil.copy2(src_lbl_path, os.path.join(dst_lbl_dir, lbl_name))
            lbl_ok = True
        else:
            print(f"警告: 找不到标签 {src_lbl_path}")
            lbl_ok = False
        
        if img_ok and lbl_ok:
            success_count += 1

    print("-" * 30)
    print(f"任务完成！成功匹配并复制了 {success_count} 组数据。")
    print(f"图片保存至: {dst_img_dir}")
    print(f"标签保存至: {dst_lbl_dir}")

if __name__ == "__main__":
    copy_dataset_files()