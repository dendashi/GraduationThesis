import os
import json
import shutil
import yaml

# ================= 1. 路径配置 =================
# 旧的 YOLO 数据集路径
YOLO_SRC_DIR = r"E:\GraduationThesis\data\02_interim\pipline\yolo"
YOLO_SRC_TRAIN_IMG = os.path.join(YOLO_SRC_DIR, "images", "train")
YOLO_SRC_VAL_IMG = os.path.join(YOLO_SRC_DIR, "images", "val")
YOLO_SRC_TRAIN_LBL = os.path.join(YOLO_SRC_DIR, "labels", "train")
YOLO_SRC_VAL_LBL = os.path.join(YOLO_SRC_DIR, "labels", "val")

# Qwen 数据集 JSON 路径 (包含 train 和 test)
QWEN_SRC_TRAIN = r"E:\GraduationThesis\data\02_interim\pipline\qwen\train\reasons"
QWEN_SRC_TEST = r"E:\GraduationThesis\data\02_interim\pipline\qwen\test\reasons"

# 新的 YOLO 目标输出路径 (Baseline Exp4)
YOLO_DST_DIR = r"E:\GraduationThesis\data\02_interim\baseline_exp4\yolo"

# 定义新类别名称
CLASS_NAMES = [
    "state_1", # 对应 status_type=1 (YOLO类别0)
    "state_2", # 对应 status_type=2 (YOLO类别1)
    "state_3", # 对应 status_type=3 (YOLO类别2)
    "state_4", # 对应 status_type=4 (YOLO类别3)
    "state_5"  # 对应 status_type=5 (YOLO类别4)
]

def main():
    # ================= 2. 载入 Qwen 映射字典 =================
    print("正在解析 Qwen 标签文件...")
    qwen_dict = {}
    
    for qwen_dir in [QWEN_SRC_TRAIN, QWEN_SRC_TEST]:
        if not os.path.exists(qwen_dir):
            continue
            
        for filename in os.listdir(qwen_dir):
            if filename.endswith(".json"):
                # 提取前缀作为键，如 '0040_1'
                file_prefix = os.path.splitext(filename)[0]
                json_path = os.path.join(qwen_dir, filename)
                
                with open(json_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    # 获取状态类型，如果没有获取到则默认给 1 (防止报错)
                    status_type = data.get("status_type", 1) 
                    qwen_dict[file_prefix] = status_type
                    
    print(f"成功加载了 {len(qwen_dict)} 个水马状态信息。\n")

    # ================= 3. 执行 YOLO 数据迁移与标签改写 =================
    splits = [
        ("train", YOLO_SRC_TRAIN_IMG, YOLO_SRC_TRAIN_LBL),
        ("val", YOLO_SRC_VAL_IMG, YOLO_SRC_VAL_LBL)
    ]
    
    total_processed_imgs = 0
    total_modified_instances = 0
    
    for split_name, src_img_dir, src_lbl_dir in splits:
        if not os.path.exists(src_lbl_dir):
            continue
            
        dst_img_dir = os.path.join(YOLO_DST_DIR, "images", split_name)
        dst_lbl_dir = os.path.join(YOLO_DST_DIR, "labels", split_name)
        os.makedirs(dst_img_dir, exist_ok=True)
        os.makedirs(dst_lbl_dir, exist_ok=True)
        
        print(f"开始处理 {split_name} 集...")
        
        for lbl_filename in os.listdir(src_lbl_dir):
            if not lbl_filename.endswith(".txt"):
                continue
                
            file_id = os.path.splitext(lbl_filename)[0] # 例如 '0040'
            src_lbl_path = os.path.join(src_lbl_dir, lbl_filename)
            dst_lbl_path = os.path.join(dst_lbl_dir, lbl_filename)
            
            # 拷贝对应的图片
            img_filename = f"{file_id}.jpg"
            src_img_path = os.path.join(src_img_dir, img_filename)
            dst_img_path = os.path.join(dst_img_dir, img_filename)
            
            if os.path.exists(src_img_path):
                shutil.copy2(src_img_path, dst_img_path)
                total_processed_imgs += 1
                
            # 处理标签内容
            with open(src_lbl_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                
            new_lines = []
            for i, line in enumerate(lines):
                line = line.strip()
                if not line:
                    continue # 跳过空行
                    
                parts = line.split()
                # i 是从 0 开始的，水马编号是从 1 开始的
                instance_index = i + 1 
                qwen_key = f"{file_id}_{instance_index}" # 组合出 '0040_1'
                
                # 查找对应的状态
                if qwen_key in qwen_dict:
                    original_status = qwen_dict[qwen_key]
                    # 【核心操作】将 1~5 转换为 0~4
                    new_class_id = original_status - 1 
                    parts[0] = str(new_class_id)
                    total_modified_instances += 1
                else:
                    print(f"警告: 找不到 {qwen_key}.json 的状态记录，将其默认设为类别 4")
                    parts[0] = "4"
                    
                new_lines.append(" ".join(parts) + "\n")
                
            # 写入新的 txt 文件（如果原文件为空，这里写入的也是空的）
            with open(dst_lbl_path, 'w', encoding='utf-8') as f:
                f.writelines(new_lines)

    # ================= 4. 生成全新的 data.yaml =================
    yaml_path = os.path.join(YOLO_DST_DIR, "data.yaml")
    yaml_content = {
        "path": YOLO_DST_DIR,
        "train": "images/train",
        "val": "images/val",
        "nc": 5,
        "names": CLASS_NAMES
    }
    
    with open(yaml_path, 'w', encoding='utf-8') as f:
        yaml.dump(yaml_content, f, allow_unicode=True, sort_keys=False)

    print("\n" + "="*40)
    print("转换任务完成！")
    print(f"共拷贝图片: {total_processed_imgs} 张")
    print(f"共重写水马实体标签: {total_modified_instances} 个")
    print(f"新数据集与配置文件已保存至: {YOLO_DST_DIR}")
    print("="*40)

if __name__ == "__main__":
    main()