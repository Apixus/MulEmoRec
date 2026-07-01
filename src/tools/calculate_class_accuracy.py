"""
从predictions.csv文件中计算各个情感类别的准确率（Accuracy）
仅计算6个实际情感类别，排除其他非标准类别
"""

import csv
import sys
from pathlib import Path
from collections import defaultdict


def load_predictions(csv_path: str) -> list:
    """加载predictions.csv文件

    Args:
        csv_path: predictions.csv文件路径

    Returns:
        包含预测结果的列表，每个元素为字典{'video_id', 'true_label', 'pred_label'}
    """
    predictions = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            predictions.append({
                'video_id': row['video_id'],
                'true_label': row['true_label'],
                'pred_label': row['pred_label']
            })
    return predictions


def calculate_class_accuracy(predictions: list) -> dict:
    """计算各个类别的准确率

    Args:
        predictions: 预测结果列表

    Returns:
        包含各类别准确率的字典，格式为:
        {
            'class_name': {'correct': int, 'total': int, 'accuracy': float},
            ...
        }
    """
    # 定义6个标准情感类别
    emotion_classes = [
        'Excitation',
        'Fear',
        'Neutral',
        'Relaxation',
        'Sadness',
        'Tension'
    ]

    # 统计每个类别的正确预测数和总数
    class_stats = {}
    for emotion in emotion_classes:
        class_stats[emotion] = {'correct': 0, 'total': 0}

    # 遍历所有预测结果
    for pred in predictions:
        true_label = pred['true_label']
        pred_label = pred['pred_label']

        # 只统计6个标准类别
        if true_label in emotion_classes:
            class_stats[true_label]['total'] += 1
            if true_label == pred_label:
                class_stats[true_label]['correct'] += 1

    # 计算准确率
    for emotion in emotion_classes:
        total = class_stats[emotion]['total']
        correct = class_stats[emotion]['correct']
        accuracy = correct / total if total > 0 else 0.0
        class_stats[emotion]['accuracy'] = accuracy

    return class_stats


def calculate_overall_accuracy(predictions: list) -> float:
    """计算整体准确率

    Args:
        predictions: 预测结果列表

    Returns:
        整体准确率（0-1之间）
    """
    if not predictions:
        return 0.0

    correct = sum(1 for pred in predictions if pred['true_label'] == pred['pred_label'])
    overall_accuracy = correct / len(predictions)
    return overall_accuracy


def display_results(class_stats: dict, overall_accuracy: float):
    """格式化显示结果

    Args:
        class_stats: 各类别统计信息
        overall_accuracy: 整体准确率
    """
    print("=" * 70)
    print("各类别准确率（Accuracy）统计")
    print("=" * 70)

    print(f"\n{'情感类别':<15} {'正确数':>8} {'总数':>8} {'准确率':>12}")
    print("-" * 50)

    for emotion, stats in class_stats.items():
        print(f"{emotion:<15} {stats['correct']:>8} {stats['total']:>8} {stats['accuracy']:>12.4f}")

    print("-" * 50)
    print(f"{'Overall':<15} {'':>8} {'':>8} {overall_accuracy:>12.4f}")
    print("=" * 70)


def save_to_csv(class_stats: dict, overall_accuracy: float, output_path: str):
    """将结果保存为CSV文件

    Args:
        class_stats: 各类别统计信息
        overall_accuracy: 整体准确率
        output_path: 输出CSV文件路径
    """
    with open(output_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)

        # 写入表头
        writer.writerow(['情感类别', '正确数', '总数', '准确率'])

        # 写入各类别数据
        for emotion, stats in class_stats.items():
            writer.writerow([
                emotion,
                stats['correct'],
                stats['total'],
                f"{stats['accuracy']:.4f}"
            ])

        # 写入空行
        writer.writerow([])

        # 写入整体准确率
        writer.writerow(['Overall', '', '', f'{overall_accuracy:.4f}'])

    print(f"\n结果已保存到: {output_path}")


def main():
    """主函数"""
    # 检查命令行参数
    if len(sys.argv) < 2:
        print("用法: python calculate_class_accuracy.py <predictions.csv路径>")
        print(
            "示例: python calculate_class_accuracy.py outputs/Exp1_Baseline-Eval(Video Only)/20260514_124806/predictions.csv")
        sys.exit(1)

    predictions_path = sys.argv[1]

    # 验证文件存在
    if not Path(predictions_path).exists():
        print(f"错误: 文件不存在 - {predictions_path}")
        sys.exit(1)

    try:
        # 加载预测结果
        print(f"正在加载: {predictions_path}\n")
        predictions = load_predictions(predictions_path)
        print(f"共加载 {len(predictions)} 条预测记录\n")

        # 计算各类别准确率
        class_stats = calculate_class_accuracy(predictions)

        # 计算整体准确率
        overall_accuracy = calculate_overall_accuracy(predictions)

        # 显示结果
        display_results(class_stats, overall_accuracy)

        # 保存到CSV（与predictions.csv同目录）
        output_dir = Path(predictions_path).parent
        output_path = output_dir / "class_accuracy.csv"
        save_to_csv(class_stats, overall_accuracy, str(output_path))

    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
