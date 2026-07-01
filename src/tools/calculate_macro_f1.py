"""
从summary.json文件中提取并重新计算正确的宏平均F1分数
排除__unknown__类别，仅基于6个实际情感类别计算
"""

import json
import sys
from pathlib import Path


def load_summary(summary_path: str) -> dict:
    """加载summary.json文件

    Args:
        summary_path: summary.json文件路径

    Returns:
        解析后的JSON数据字典
    """
    with open(summary_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def extract_emotion_f1_scores(data: dict) -> dict:
    """提取6个情感类别的F1分数

    Args:
        data: summary.json的数据字典

    Returns:
        包含6个情感类别F1分数的字典
    """
    report = data['metrics']['classification_report']

    # 定义6个实际情感类别（排除__unknown__）
    emotion_classes = [
        'Excitation',
        'Fear',
        'Neutral',
        'Relaxation',
        'Sadness',
        'Tension'
    ]

    # 提取每个类别的F1分数
    emotion_f1 = {}
    for emotion in emotion_classes:
        if emotion in report:
            emotion_f1[emotion] = report[emotion]['f1-score']
        else:
            raise ValueError(f"未在分类报告中找到类别: {emotion}")

    return emotion_f1


def calculate_macro_f1(emotion_f1: dict) -> float:
    """计算6类情感的宏平均F1分数

    Args:
        emotion_f1: 包含6个情感类别F1分数的字典

    Returns:
        宏平均F1分数（算术平均）
    """
    f1_values = list(emotion_f1.values())
    macro_f1 = sum(f1_values) / len(f1_values)
    return macro_f1


def display_results(data: dict, emotion_f1: dict, macro_f1: float):
    """格式化显示结果

    Args:
        data: summary.json的完整数据
        emotion_f1: 6个情感类别的F1分数
        macro_f1: 计算得到的宏平均F1
    """
    experiment_name = data.get('experiment', 'Unknown')

    print("=" * 70)
    print(f"实验: {experiment_name}")
    print("=" * 70)

    # 显示表格
    print(f"\n{'情感类别':<15} {'F1分数':>12}")
    print("-" * 30)

    for emotion, f1_score in emotion_f1.items():
        print(f"{emotion:<15} {f1_score:>12.4f}")

    print("-" * 30)
    print(f"{'Macro-F1 (6类)':<15} {macro_f1:>12.4f}")
    print("=" * 70)

    # 对比sklearn原始值（7类包含__unknown__）
    sklearn_macro_f1 = data['metrics']['classification_report']['macro avg']['f1-score']
    print(f"\n对比:")
    print(f"  sklearn报告值 (7类，含__unknown__): {sklearn_macro_f1:.4f}")
    print(f"  正确计算值 (6类，排除__unknown__):   {macro_f1:.4f}")
    print(f"  差值: {macro_f1 - sklearn_macro_f1:+.4f}")
    print("=" * 70)


def save_to_csv(emotion_f1: dict, macro_f1: float, output_path: str):
    """将结果保存为CSV文件

    Args:
        emotion_f1: 6个情感类别的F1分数
        macro_f1: 宏平均F1分数
        output_path: 输出CSV文件路径
    """
    import csv

    with open(output_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)

        # 写入表头
        writer.writerow(['情感类别', 'F1分数'])

        # 写入各类别数据
        for emotion, f1_score in emotion_f1.items():
            writer.writerow([emotion, f'{f1_score:.4f}'])

        # 写入宏平均
        writer.writerow([])
        writer.writerow(['Macro-F1 (6类)', f'{macro_f1:.4f}'])

    print(f"\n结果已保存到: {output_path}")


def main():
    """主函数"""
    # 检查命令行参数
    if len(sys.argv) < 2:
        print("用法: python calculate_macro_f1.py <summary.json路径>")
        print(
            "示例: python calculate_macro_f1.py outputs/Exp5_Fine-tuned-Eval(Video Only)/20260428_132402/summary.json")
        sys.exit(1)

    summary_path = sys.argv[1]

    # 验证文件存在
    if not Path(summary_path).exists():
        print(f"错误: 文件不存在 - {summary_path}")
        sys.exit(1)

    try:
        # 加载数据
        print(f"正在加载: {summary_path}\n")
        data = load_summary(summary_path)

        # 提取F1分数
        emotion_f1 = extract_emotion_f1_scores(data)

        # 计算宏平均F1
        macro_f1 = calculate_macro_f1(emotion_f1)

        # 显示结果
        display_results(data, emotion_f1, macro_f1)

        # 保存到CSV（与summary.json同目录）
        summary_dir = Path(summary_path).parent
        csv_path = summary_dir / "corrected_macro_f1.csv"
        save_to_csv(emotion_f1, macro_f1, str(csv_path))

    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
