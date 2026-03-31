import os
from ultralytics import YOLO

def check_overlap(box1, box2):
    """
    检查两个框是否有重叠 (交集 > 0)
    box 格式: [x1, y1, x2, y2]
    """
    b1_x1, b1_y1, b1_x2, b1_y2 = box1
    b2_x1, b2_y1, b2_x2, b2_y2 = box2

    # 计算交集的宽高
    inter_w = min(b1_x2, b2_x2) - max(b1_x1, b2_x1)
    inter_h = min(b1_y2, b2_y2) - max(b1_y1, b2_y1)

    # 只要宽高都大于0，就说明有重合
    return inter_w > 0 and inter_h > 0

def custom_evaluate_yolo():
    # ================= 配置路径 =================
    weights_path = r"E:\GraduationThesis\results\pipline\yolo\train\weights\best.pt"
    
    # ⚠️ 请将这里的路径替换为你真实的 val 文件夹路径
    val_images_dir = r"E:\GraduationThesis\data\02_interim\pipline\yolo\images\val" 
    val_labels_dir = r"E:\GraduationThesis\data\02_interim\pipline\yolo\labels\val"
    # ============================================

    print(f"正在加载模型: {weights_path} ...")
    model = YOLO(weights_path)

    TP = 0  # 真正例（正确检测出水马）
    FP = 0  # 假正例（误检：报了水马但那里没有）
    FN = 0  # 假负例（漏检：有水马但没检测出来）

    # 遍历验证集中的所有图片
    image_files = [f for f in os.listdir(val_images_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
    print(f"找到 {len(image_files)} 张验证集图片，开始测试...\n")

    for img_name in image_files:
        img_path = os.path.join(val_images_dir, img_name)
        label_name = os.path.splitext(img_name)[0] + '.txt'
        label_path = os.path.join(val_labels_dir, label_name)

        # 1. 使用 YOLO 进行推理 (verbose=False 关掉每张图的打印，保持控制台整洁)
        results = model(img_path, conf=0.25, verbose=False)
        result = results[0]
        
        # 获取图片的原始宽高，用于将 GT 的归一化坐标还原为像素坐标
        img_h, img_w = result.orig_shape

        # 2. 获取预测框 (转换为 [x1, y1, x2, y2] 像素坐标列表)
        pred_boxes = result.boxes.xyxy.cpu().numpy().tolist()

        # 3. 读取并解析 GT (Ground Truth) 标签
        gt_boxes = []
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        # cls_id = int(parts[0])  # 这里我们默认全是水马(0)，直接取坐标
                        x_c, y_c, w, h = map(float, parts[1:5])
                        
                        # YOLO 格式 (中心点相对坐标) 转 像素绝对坐标 [x1, y1, x2, y2]
                        x1 = (x_c - w / 2) * img_w
                        y1 = (y_c - h / 2) * img_h
                        x2 = (x_c + w / 2) * img_w
                        y2 = (y_c + h / 2) * img_h
                        gt_boxes.append([x1, y1, x2, y2])

        # 4. 核心逻辑：匹配预测框和GT框
        matched_gt_indices = set()
        matched_pred_indices = set()

        for p_idx, p_box in enumerate(pred_boxes):
            for g_idx, g_box in enumerate(gt_boxes):
                # 如果这个 GT 已经被其他预测框匹配过了，跳过
                if g_idx in matched_gt_indices:
                    continue
                
                # 如果有重合，则视为正确检测！
                if check_overlap(p_box, g_box):
                    matched_pred_indices.add(p_idx)
                    matched_gt_indices.add(g_idx)
                    break # 一个预测框只匹配一个GT，匹配成功就跳出GT循环

        # 5. 统计当前图片的指标
        TP += len(matched_pred_indices)
        FP += len(pred_boxes) - len(matched_pred_indices)
        FN += len(gt_boxes) - len(matched_gt_indices)

    # ================= 输出最终结果 =================
    print("-" * 30)
    print("📊 宽松指标评估结果 (只要有重叠即算正确):")
    print("-" * 30)
    print(f"✅ 正确检测 (TP): {TP}")
    print(f"❌ 误检 (FP): {FP}")
    print(f"🙈 漏检 (FN): {FN}")
    print("-" * 30)
    
    # 防止分母为0
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    
    print(f"🎯 精确率 Precision (查准率): {precision:.4f}  (预测的框里有多少是真的)")
    print(f"🎯 召回率 Recall    (查全率): {recall:.4f}  (所有的水马找出来多少)")

if __name__ == "__main__":
    custom_evaluate_yolo()