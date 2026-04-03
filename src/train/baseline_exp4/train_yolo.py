from ultralytics import YOLO
import os


def train_yolo(weights_path: str, dataset_path: str, imgsz: int = 640, batch_size: int = 8, epochs: int = 25, device: str = '0'):

    # 设置数据配置文件路径
    data_yaml = f"{dataset_path}/data.yaml"

    # 显式地加载本地权重并禁用自动下载
    print(f"加载模型权重: {weights_path}")
    model = YOLO(weights_path)  # 加载本地权重，避免自动下载

    # 开始训练
    print("开始训练模型...")
    results = model.train(
        imgsz=imgsz,              # 图像尺寸
        batch=batch_size,         # 批次大小
        epochs=epochs,            # 训练轮数
        data=data_yaml,           # 数据配置文件路径
        device=device,            # 设备 ('cpu' 或 '0' 表示第一块 GPU)
        project=r"E:\GraduationThesis\results\baseline_exp4\yolo",  # 训练结果保存目录
        name="train",    # 训练实验名称
        save=True,                # 是否保存训练好的模型权重
        resume=False,             # 禁止从以前的检查点恢复训练
        pretrained=True,         # 禁止下载预训练权重
        workers=0,
        warmup_epochs=5.0,      # 延长预热，稳定前期梯度
        lr0=0.001,              # 稍微降低初始学习率，适合小数据集微调

        augment=True,             
        #mosaic=1.0,               # [保留] 马赛克依然是神，保留 100%
        mixup=0.0,                # ❌ [关闭] 严禁对小目标使用图像混合，会导致目标变半透明消失
        erasing=0.0,              # ❌ [关闭] 严禁对小目标使用擦除，容易把目标直接挖掉
        copy_paste=0.1,           # [调低] 稍微保留一点点复制粘贴即可 (10%)
        degrees=5.0,              # [调低] 旋转 5 度即可，水马通常不会底朝天
        translate=0.1,            # [保留] 轻微平移
        scale=0.2,                # [调低] 缩放控制在 20% 以内，防止目标变得太小
        fliplr=0.5,               # [保留] 50% 左右翻转
    )

    print("训练完成！")

if __name__ == "__main__":
    # 训练配置
    weights_path = r"E:\GraduationThesis\src\train\baseline_exp4\yolo11x.pt"  # 本地权重路径
    dataset_path = r"E:\GraduationThesis\data\02_interim\baseline_exp4\yolo"                # 数据集路径

    # 调用训练函数
    train_yolo(weights_path, dataset_path, imgsz=640, batch_size=12, epochs=500, device='0')
