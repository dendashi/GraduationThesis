import os
import json

# 定义原始长推理数据集所在的文件夹路径
input_dir = r"E:\GraduationThesis\data\02_interim\pipline\qwen\train\reasons"
# 定义精简后数据集的保存路径（自动在同级目录下创建一个新文件夹）
output_dir = r"E:\GraduationThesis\data\02_interim\pipline\qwen\train\noreasons"

# 如果输出文件夹不存在，则自动创建
if not os.path.exists(output_dir):
    os.makedirs(output_dir)
    print(f"已创建输出文件夹: {output_dir}")

# 统计处理了多少个文件
processed_count = 0

# 遍历输入文件夹中的所有文件
for filename in os.listdir(input_dir):
    # 确保只处理 json 文件
    if filename.endswith(".json"):
        input_filepath = os.path.join(input_dir, filename)
        output_filepath = os.path.join(output_dir, filename)

        try:
            # 读取原始 JSON 文件
            with open(input_filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 提取 "final_prediction" 字段
            # 使用 .get() 可以防止万一有的文件缺失该字段而导致程序报错
            final_prediction = data.get("final_prediction", "未知")

            # 构建新的精简版字典
            short_data = {
                "final_prediction": final_prediction
            }

            # 将新的字典写入到输出文件夹中
            with open(output_filepath, 'w', encoding='utf-8') as f:
                # ensure_ascii=False 保证中文正常显示，indent=4 保持格式美观
                json.dump(short_data, f, ensure_ascii=False, indent=4)
            
            processed_count += 1
            
        except json.JSONDecodeError:
            print(f"警告：文件 {filename} 不是有效的 JSON 格式，已跳过。")
        except Exception as e:
            print(f"处理文件 {filename} 时发生错误: {e}")

print(f"转换完成！共成功处理了 {processed_count} 个文件。")
print(f"精简后的文件已保存在: {output_dir}")