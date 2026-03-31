import os
import json
import shutil
from collections import Counter

# ================= 1. 配置参数 =================
ORIGIN_IMG_DIR = r"E:\GraduationThesis\data\01_raw\qwen\images"
ORIGIN_LBL_DIR = r"E:\GraduationThesis\data\01_raw\qwen\reasons"

OUTPUT_DIR = r"E:\GraduationThesis\data\02_interim\pipline\qwen"
TRAIN_IMG_DIR = os.path.join(OUTPUT_DIR, "train", "images")
TRAIN_LBL_DIR = os.path.join(OUTPUT_DIR, "train", "reasons")
TEST_IMG_DIR = os.path.join(OUTPUT_DIR, "test", "images")
TEST_LBL_DIR = os.path.join(OUTPUT_DIR, "test", "reasons")

TEST_RATIO = 0.2

# 【核心新增参数】：最大连续块大小 (单位: 样本数)
# 设定为 15，意味着最多只让相近的 15 个水马强制绑定。
# 这样能保证长视频片段被切碎，均匀撒入训练集和测试集。
MAX_CHUNK_SIZE = 15  

for d in [TRAIN_IMG_DIR, TRAIN_LBL_DIR, TEST_IMG_DIR, TEST_LBL_DIR]:
    os.makedirs(d, exist_ok=True)

# ================= 2. 主流程 =================
def main():
    print("正在扫描数据集并提取信息...")
    
    dataset = []
    global_counts = Counter()
    
    json_files = [f for f in os.listdir(ORIGIN_LBL_DIR) if f.endswith('.json')]
    
    for json_name in json_files:
        file_prefix = os.path.splitext(json_name)[0]
        try:
            parts = file_prefix.split('_')
            frame_id = int(parts[0])
            obj_id = int(parts[1]) if len(parts) > 1 else 0
        except:
            continue
            
        json_path = os.path.join(ORIGIN_LBL_DIR, json_name)
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            status_type = data.get("status_type", -1)
            
        dataset.append((frame_id, obj_id, file_prefix, status_type))
        global_counts[status_type] += 1

    dataset.sort(key=lambda x: (x[0], x[1]))
    total_samples = len(dataset)
    test_size_target = int(total_samples * TEST_RATIO)
    target_counts = {k: v * TEST_RATIO for k, v in global_counts.items()}
    
    # ================= 3. 断点分块 + 强制子切分 =================
    print("\n正在根据空缺帧和最大长度进行分块...")
    raw_chunks = []
    current_chunk = []
    last_frame_id = -1
    
    for item in dataset:
        frame_id = item[0]
        if last_frame_id == -1:
            current_chunk.append(item)
        else:
            if frame_id > last_frame_id + 1:
                raw_chunks.append(current_chunk)
                current_chunk = [item]
            else:
                current_chunk.append(item)
        last_frame_id = frame_id
        
    if current_chunk:
        raw_chunks.append(current_chunk)
        
    # 【新增逻辑】：将过长的大块强行切分为微小块 (Micro-Chunks)
    final_chunks = []
    for chunk in raw_chunks:
        if len(chunk) > MAX_CHUNK_SIZE:
            # 以 MAX_CHUNK_SIZE 为步长切片
            for i in range(0, len(chunk), MAX_CHUNK_SIZE):
                final_chunks.append(chunk[i : i + MAX_CHUNK_SIZE])
        else:
            final_chunks.append(chunk)

    print(f"成功将数据集切分为 {len(final_chunks)} 个微小片段 (Micro-Blocks)。")

    # ================= 4. 贪心背包分配策略 =================
    print("正在执行贪心分配，以最优化类别均衡...")
    
    # 打乱块的顺序（但不打乱块内部的连续性），避免总是把视频前半段放进Train
    import random
    random.seed(42) # 固定随机种子保证可复现
    random.shuffle(final_chunks) 
    
    # 优先分配大一点的微块，有助于控制类别
    final_chunks.sort(key=lambda chunk: len(chunk), reverse=True)
    
    test_prefixes = set()
    current_test_counts = Counter()
    current_test_total = 0
    
    for chunk in final_chunks:
        chunk_counts = Counter(item[3] for item in chunk)
        chunk_size = len(chunk)
        can_add = True
        
        if current_test_total + chunk_size > test_size_target * 1.15:
            can_add = False
            
        if can_add:
            for stype, count in chunk_counts.items():
                future_count = current_test_counts[stype] + count
                ideal_count = target_counts.get(stype, 0)
                if future_count > ideal_count * 1.3 and (future_count - ideal_count) > 3:
                    can_add = False
                    break
                    
        if can_add or current_test_total < test_size_target * 0.5:
            current_test_total += chunk_size
            for stype, count in chunk_counts.items():
                current_test_counts[stype] += count
            for item in chunk:
                test_prefixes.add(item[2])

    # ================= 5. 打印统计并拷贝文件 =================
    test_size_actual = len(test_prefixes)
    train_size_actual = total_samples - test_size_actual
    print(f"\n========= 分配结果 =========")
    print(f"训练集: {train_size_actual} 个 | 测试集: {test_size_actual} 个")
    
    print("\n开始清空并重新拷贝文件...")
    # 可选：如果你之前生成过，建议在脚本开头加上清空文件夹的逻辑，或者保证直接覆盖
    copied_count = 0
    for item in dataset:
        file_prefix = item[2]
        is_test = file_prefix in test_prefixes
        
        dest_img_dir = TEST_IMG_DIR if is_test else TRAIN_IMG_DIR
        dest_lbl_dir = TEST_LBL_DIR if is_test else TRAIN_LBL_DIR
        
        img_src = os.path.join(ORIGIN_IMG_DIR, f"{file_prefix}.jpg")
        lbl_src = os.path.join(ORIGIN_LBL_DIR, f"{file_prefix}.json")
        img_dst = os.path.join(dest_img_dir, f"{file_prefix}.jpg")
        lbl_dst = os.path.join(dest_lbl_dir, f"{file_prefix}.json")
        
        if os.path.exists(img_src):
            shutil.copy2(img_src, img_dst)
            copied_count += 1
        if os.path.exists(lbl_src):
            shutil.copy2(lbl_src, lbl_dst)

    print(f"成功拷贝 {copied_count} 组数据至: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()