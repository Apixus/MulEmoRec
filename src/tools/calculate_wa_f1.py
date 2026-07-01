"""
从predictions.csv文件中计算各个情感类别的F1分数和加权平均F1（WA-F1）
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


def calculate_class_f1(predictions: list) -> dict:
    """计算各个类别的F1分数

    Args:
        predictions: 预测结果列表

    Returns:
        包含各类别F1分数的字典，格式为:
        {
            'class_name': {'precision': float, 'recall': float, 'f1': float, 'support': int},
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

    # 统计每个类别的TP、FP、FN
    class_metrics = {}
    for emotion in emotion_classes:
        class_metrics[emotion] = {'tp': 0, 'fp': 0, 'fn': 0, 'support': 0}

    # 遍历所有预测结果
    for pred in predictions:
        true_label = pred['true_label']
        pred_label = pred['pred_label']

        # 只统计6个标准类别
        if true_label in emotion_classes:
            class_metrics[true_label]['support'] += 1

            if true_label == pred_label:
                # 真正例（True Positive）
                class_metrics[true_label]['tp'] += 1
            else:
                # 假负例（False Negative）- 真实是该类但预测错了
                class_metrics[true_label]['fn'] += 1

                # 假正例（False Positive）- 预测是该类但真实不是
                if pred_label in emotion_classes:
                    class_metrics[pred_label]['fp'] += 1

    # 计算每个类别的Precision、Recall和F1
    for emotion in emotion_classes:
        tp = class_metrics[emotion]['tp']
        fp = class_metrics[emotion]['fp']
        fn = class_metrics[emotion]['fn']

        # 精确率（Precision）= TP / (TP + FP)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0

        # 召回率（Recall）= TP / (TP + FN)
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        # F1分数 = 2 * Precision * Recall / (Precision + Recall)
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        class_metrics[emotion]['precision'] = precision
        class_metrics[emotion]['recall'] = recall
        class_metrics[emotion]['f1'] = f1

    return class_metrics


def calculate_weighted_avg_f1(class_metrics: dict) -> float:
    """计算加权平均F1（WA-F1）

    加权平均F1 = Σ(F1_i * support_i) / Σ(support_i)
    其中support_i是第i类的样本数量

    Args:
        class_metrics: 各类别的指标统计

    Returns:
        加权平均F1分数
    """
    total_support = sum(metrics['support'] for metrics in class_metrics.values())

    if total_support == 0:
        return 0.0

    weighted_sum = sum(
        metrics['f1'] * metrics['support']
        for metrics in class_metrics.values()
    )

    wa_f1 = weighted_sum / total_support
    return wa_f1


def display_results(class_metrics: dict, wa_f1: float):
    """格式化显示结果

    Args:
        class_metrics: 各类别指标统计
        wa_f1: 加权平均F1
    """
    print("=" * 85)
    print("各类别F1分数及加权平均F1（WA-F1）统计")
    print("=" * 85)

    print(f"\n{'情感类别':<15} {'精确率':>10} {'召回率':>10} {'F1分数':>10} {'样本数':>10}")
    print("-" * 65)

    for emotion, metrics in class_metrics.items():
        print(f"{emotion:<15} {metrics['precision']:>10.4f} {metrics['recall']:>10.4f} "
              f"{metrics['f1']:>10.4f} {metrics['support']:>10}")

    print("-" * 65)
    print(f"{'WA-F1':<15} {'':>10} {'':>10} {wa_f1:>10.4f}")
    print("=" * 85)


def save_to_csv(class_metrics: dict, wa_f1: float, output_path: str):
    """将结果保存为CSV文件

    Args:
        class_metrics: 各类别指标统计
        wa_f1: 加权平均F1
        output_path: 输出CSV文件路径
    """
    # 计算总样本数
    total_samples = sum(metrics['support'] for metrics in class_metrics.values())
    
    with open(output_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)

        # 写入表头
        writer.writerow(['情感类别', '精确率', '召回率', 'F1分数', '样本数'])

        # 写入各类别数据
        for emotion, metrics in class_metrics.items():
            writer.writerow([
                emotion,
                f"{metrics['precision']:.4f}",
                f"{metrics['recall']:.4f}",
                f"{metrics['f1']:.4f}",
                metrics['support']
            ])

        # 写入空行
        writer.writerow([])

        # 写入总样本数
        writer.writerow(['总样本数', '', '', '', total_samples])
        
        # 写入加权平均F1
        writer.writerow(['WA-F1', '', '', f'{wa_f1:.4f}', ''])

    print(f"\n结果已保存到: {output_path}")


def main():
    """主函数"""
    # 检查命令行参数
    if len(sys.argv) < 2:
        print("用法: python calculate_wa_f1.py <predictions.csv路径>")
        print("示例: python calculate_wa_f1.py outputs/Exp1_Baseline-Eval(Video Only)/20260514_124806/predictions.csv")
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

        # 计算各类别F1
        class_metrics = calculate_class_f1(predictions)

        # 计算加权平均F1
        wa_f1 = calculate_weighted_avg_f1(class_metrics)

        # 显示结果
        display_results(class_metrics, wa_f1)

        # 保存到CSV（与predictions.csv同目录）
        output_dir = Path(predictions_path).parent
        output_path = output_dir / "class_wa_f1.csv"
        save_to_csv(class_metrics, wa_f1, str(output_path))

    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
