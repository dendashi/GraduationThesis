总共六个实验，两个传统 baseline，分别是 **yolo 检测 + resnet50 分类**和**纯 yolo 检测分类**。

一个 pipline ，先用 yolo 做目标检测，再根据检测结果进行算法裁剪，然后再将裁剪结果给经过长推理数据集微调过的 qwen3VL4B 进行推理，最后得到水马的状态结果。

这个 pipline 有三个模块，A：利用 yolo 做目标检测；B：算法裁剪；C：长推理数据集微调。

因此需要做三个消融实验。

实验一：消融 C，留下 A + B。将长推理数据变成单一结果数据进行训练，以证明长推理数据真的让模型学到了判断思路，是必要的。

实验二：消融 B，留下 A + C。将算法裁剪去掉，不再喂 qwen 裁剪后的图，而是将 yolo 目标检测结果可视化在图像让 qwen 逐一判断框中水马状态。以证明裁剪能够让 qwen 更专注于具体水马而不是杂乱的环境。

实验三：消融 A，留下 B + C。去除 yolo 的目标检测，训练 qwen 让其自己具备 grounding 能力，自己 grounding + 裁剪 + 判断。证明 yolo 在水马这种小目标尺度上做目标检测比 qwen 更具优势。



# 1. pipline

## 1.1. 数据准备

这里需要训练 yolo 和 qwen 两个模块，所以需要准备两套数据

yolo：全图(.jpg) + yolo 格式的坐标(.txt)

qwen: 基于 yolo 数据集的 GT 坐标，算法裁剪出单个/群水马图，人工标注这些水马图，得到对应的长推理文本数据(.json)

yolo 原始数据集存放在：data\01_raw\yolo

qwen 原始数据集存放在：data\01_raw\qwen

利用 src\data_process\pipline\qwen_train_test.py 函数将 qwen 数据集划分训练集和测试集。划分后数据集存放在：data\02_interim\pipline\qwen

然后基于 qwen 的数据划分，再完成 yolo 的 train 和 test。运行函数 src\data_process\pipline\yolo_train_test.py ,将 pipline 中 yolo 的数据集存放在：data\02_interim\pipline\yolo

再利用 src\data_process\pipline\yolo_add_backgrounds.py 函数为 yolo 数据集增加负样本。

## 1.2. yolo 训练
运行 src\train\pipline\train_yolo.py ，启动 yolo 的训练。

训练结果存放至 results\pipline\yolo 

## 1.3. Qwen 训练
CUDA_VISIBLE_DEVICES=0 llamafactory-cli webui

训练结果权重存放至 models\checkpoints\pipline\qwen_longreasons

# 2. 实验一：消融 C
## 2.1. 数据准备
利用 src\data_process\pipline\qwen_noreasons.py 函数将之前的 qwen 数据中的长推理清洗成短推理。

CUDA_VISIBLE_DEVICES=0 llamafactory-cli webui 进行训练

训练结果存放至 models\checkpoints\pipline\qwen_noreasons

# 3. 实验二：消融 B

# 4. 实验三：消融 A

# 5. 实验四：纯 yolo 检查 + 分类
## 5.1. 数据准备
利用 src\data_process\baseline_exp4\yolo_train_test.py 函数将水马划分为五种类别状态插入到 yolo 数据集标签中。
例如：
`
0 0.438542 0.720370 0.055208 0.085185
`
`
0 0.497656 0.301389 0.027604 0.034259
`
`
0 0.514844 0.292130 0.011979 0.045370
`
转换为：
`
2 0.438542 0.720370 0.055208 0.085185
`
`
3 0.497656 0.301389 0.027604 0.034259
`
`
3 0.514844 0.292130 0.011979 0.045370
`

生成的数据集存放至 data\02_interim\baseline_exp4\yolo

## 训练
运行 src\train\baseline_exp4\train_yolo.py 开始训练

## 测试




