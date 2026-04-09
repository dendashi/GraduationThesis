import os
import csv
from ultralytics import YOLO

# ================= 1. 配置参数 =================
MODEL_PATH = r"E:\GraduationThesis\results\baseline_exp4\yolo\train\weights\best.pt"  
VAL_IMG_DIR = r"E:\GraduationThesis\data\02_interim\baseline_exp4\yolo\images\val"
VAL_LBL_DIR = r"E:\GraduationThesis\data\02_interim\baseline_exp4\yolo\labels\val"
OUTPUT_CSV_PATH = r"E:\GraduationThesis\results\baseline_exp4\yolo\yolo_evaluation.csv"

os.makedirs(os.path.dirname(OUTPUT_CSV_PATH), exist_ok=True)

STATUS_MAP = {
    1: "不合格", # status 1: 倒下
    2: "不合格", # status 2: 直立孤立非关键
    3: "合格",   # status 3: 直立连续
    4: "合格",   # status 4: 直立孤立关键
    5: "无法判断" # status 5: 无法判断
}

# ================= 2. 辅助函数：计算 IoU =================
def calculate_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    
    union_area = box1_area + box2_area - inter_area
    if union_area == 0:
        return 0
    return inter_area / union_area

# ================= 3. 推理与评估主流程 =================
def main():
    print(f"正在加载模型: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    
    img_files = [f for f in os.listdir(VAL_IMG_DIR) if f.endswith(('.jpg', '.png'))]
    print(f"共发现 {len(img_files)} 张测试图片，开始推理与评估...\n")
    
    results_data = []
    
    # 统计数据
    total_gt = 0
    total_preds = 0
    total_missed = 0      # 漏检 (False Negative)
    total_false_pos = 0   # 误检 (False Positive)
    
    for img_name in img_files:
        file_id = os.path.splitext(img_name)[0]
        img_path = os.path.join(VAL_IMG_DIR, img_name)
        lbl_path = os.path.join(VAL_LBL_DIR, f"{file_id}.txt")
        
        # 1. 读取真值 (Ground Truth)
        gt_instances = []
        if os.path.exists(lbl_path):
            with open(lbl_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                for i, line in enumerate(lines):
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        gt_yolo_cls = int(parts[0])
                        cx, cy, w, h = map(float, parts[1:5])
                        x1, y1 = cx - w/2, cy - h/2
                        x2, y2 = cx + w/2, cy + h/2
                        
                        gt_status_type = gt_yolo_cls + 1
                        gt_final_result = STATUS_MAP.get(gt_status_type, "未知")
                        
                        gt_instances.append({
                            "instance_id": f"{file_id}_{i+1}",
                            "box": [x1, y1, x2, y2],
                            "status": gt_status_type,
                            "final": gt_final_result
                        })
        
        # 2. 运行 YOLO 推理
        preds = model.predict(source=img_path, conf=0.25, verbose=False)[0]
        pred_instances = []
        if len(preds.boxes) > 0:
            boxes_norm = preds.boxes.xyxyn.cpu().numpy() 
            classes = preds.boxes.cls.cpu().numpy()
            for i, (box, cls) in enumerate(zip(boxes_norm, classes)):
                pred_status_type = int(cls) + 1
                pred_final_result = STATUS_MAP.get(pred_status_type, "未知")
                pred_instances.append({
                    "pred_id": f"{file_id}_pred_{i+1}",
                    "box": box,
                    "status": pred_status_type,
                    "final": pred_final_result
                })
                
        total_gt += len(gt_instances)
        total_preds += len(pred_instances)
                
        # 3. IoU 贪心双向匹配
        IOU_THRESHOLD = 0.45 
        matched_pred_indices = set() # 记录已经被匹配掉的预测框
        
        # --- 步骤 3.1: 检查所有真实标签 (找正样本和漏检) ---
        for gt in gt_instances:
            best_iou = 0
            best_pred_idx = -1
            
            # 在所有尚未匹配的预测框中找 IoU 最大的
            for p_idx, pred in enumerate(pred_instances):
                if p_idx in matched_pred_indices:
                    continue
                iou = calculate_iou(gt["box"], pred["box"])
                if iou > best_iou:
                    best_iou = iou
                    best_pred_idx = p_idx
            
            row = {
                "水马编号": gt["instance_id"],
                "状态真值": gt["status"],
                "最终结果真值": gt["final"]
            }
            
            if best_iou >= IOU_THRESHOLD and best_pred_idx != -1:
                # 匹配成功 (True Positive 候选)
                matched_pred_indices.add(best_pred_idx)
                matched_pred = pred_instances[best_pred_idx]
                
                row["状态预测值"] = matched_pred["status"]
                row["最终结果预测值"] = matched_pred["final"]
                row["状态判定正误"] = 1 if row["状态真值"] == row["状态预测值"] else 0
                row["最终结果判定正误"] = 1 if row["最终结果真值"] == row["最终结果预测值"] else 0
            else:
                # 真实水马没被框出来 -> 漏检 (False Negative)
                row["状态预测值"] = "漏检"
                row["最终结果预测值"] = "漏检"
                row["状态判定正误"] = 0
                row["最终结果判定正误"] = 0
                total_missed += 1
                
            results_data.append(row)
            
        # --- 步骤 3.2: 清算剩余的预测框 (找误检/幽灵框) ---
        for p_idx, pred in enumerate(pred_instances):
            if p_idx not in matched_pred_indices:
                # 这个预测框没对应的真实标签 -> 误检 (False Positive)
                row = {
                    "水马编号": pred["pred_id"] + " (误检框)",
                    "状态真值": "无/背景",
                    "最终结果真值": "无/背景",
                    "状态预测值": pred["status"],
                    "最终结果预测值": pred["final"],
                    "状态判定正误": 0,       # 无中生有，必错
                    "最终结果判定正误": 0    # 无中生有，必错
                }
                results_data.append(row)
                total_false_pos += 1

    # ================= 4. 写入 CSV 文件 =================
    print(f"\n正在将评估结果写入 CSV 文件: {OUTPUT_CSV_PATH}")
    with open(OUTPUT_CSV_PATH, 'w', newline='', encoding='utf-8-sig') as csvfile:
        fieldnames = ["水马编号", "状态真值", "最终结果真值", "状态预测值", "最终结果预测值", "状态判定正误", "最终结果判定正误"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        writer.writeheader()
        for data in results_data:
            writer.writerow(data)

    # ================= 5. 打印快速统计概览 =================
    total_eval_rows = len(results_data)
    status_correct = sum(1 for d in results_data if d["状态判定正误"] == 1)
    final_correct = sum(1 for d in results_data if d["最终结果判定正误"] == 1)
    
    print("\n" + "="*50)
    print("纯 YOLO (Baseline) 评估报告生成完毕！")
    print(f"真实水马总数 (GT): {total_gt}")
    print(f"模型预测框总数 (Preds): {total_preds}")
    print("-" * 50)
    print(f"⚠️ 漏检数量 (False Negatives - 没框出来): {total_missed}")
    print(f"⚠️ 误检数量 (False Positives - 无中生有): {total_false_pos}")
    print("-" * 50)
    
    # 这里的准确率是严格业务层面的准确率（包含了惩罚项）
    if total_eval_rows > 0:
        print(f"--> [5分类] 状态判断综合准确率: {status_correct / total_eval_rows * 100:.2f}%")
        print(f"--> [2分类] 最终合格判断综合准确率: {final_correct / total_eval_rows * 100:.2f}%")
    print("="*50)

if __name__ == "__main__":
    main()