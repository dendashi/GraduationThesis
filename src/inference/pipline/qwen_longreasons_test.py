import json
import re

def extract_core_logic(text):
    """
    提取文本中的核心逻辑点。
    """
    logic_points = {}
    
    # 提取各个步骤及其紧跟的核心判定词
    step_pattern = r"(步骤\d+)[：:]([\u4e00-\u9fa5/]+)"
    steps = re.findall(step_pattern, text)
    for s_name, s_content in steps:
        # 取核心判断前4个字符
        logic_points[s_name] = s_content.strip()[:4]

    # 提取最终结论核心词
    conclusion_match = re.search(r"综合结论[：:]([\u4e00-\u9fa5]{2,3})", text)
    if conclusion_match:
        logic_points["结论"] = conclusion_match.group(1).strip()
    
    return logic_points

def main():
    file_path = "/root/autodl-tmp/code/LLaMA-Factory/saves/Qwen3-VL-4B-Instruct/full/eval_2026-03-26-16-39-21/generated_predictions.jsonl"
    
    total_count = 0
    step_correct = 0
    final_correct = 0

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                
                data = json.loads(line)
                predict_text = data.get("predict", "")
                label_text = data.get("label", "")
                
                pred_logic = extract_core_logic(predict_text)
                label_logic = extract_core_logic(label_text)
                
                # --- A. 计算推导过程准确度 ---
                label_steps = {k: v for k, v in label_logic.items() if "步骤" in k}
                if label_steps:
                    is_match = True
                    for step, val in label_steps.items():
                        # 比对步骤核心词是否一致
                        if pred_logic.get(step) != val:
                            is_match = False
                            break
                    if is_match:
                        step_correct += 1
                
                # --- B. 计算最终结论准确度 ---
                if pred_logic.get("结论") == label_logic.get("结论") and "结论" in label_logic:
                    final_correct += 1
                
                total_count += 1

        # 输出结果（修复了引号问题）
        if total_count > 0:
            separator = "=" * 30
            line_sep = "-" * 30
            print(f"\n{separator}")
            print(f"文件路径: {file_path}")
            print(f"总处理样本数: {total_count}")
            print(f"{line_sep}")
            print(f"1. 推导过程准确度 (Reasoning Acc): {(step_correct/total_count)*100:.2f}%")
            print(f"2. 最终结论准确度 (Final Result Acc): {(final_correct/total_count)*100:.2f}%")
            print(f"{separator}\n")
        else:
            print("文件中没有找到有效数据。")

    except FileNotFoundError:
        print(f"错误：未找到文件，请检查路径。")
    except Exception as e:
        print(f"运行出错: {e}")

if __name__ == "__main__":
    main()