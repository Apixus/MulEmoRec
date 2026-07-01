"""Plot confusion matrices and simple bar charts for experiment outputs."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def plot_confusion_matrix(
        cm: list[list[float]],
        labels: list[str],
        out_path: Path,
        title: str = "Confusion matrix",
) -> None:
    """绘制混淆矩阵热力图并保存为图片文件。

    参数:
        cm: 混淆矩阵数据，二维列表形式，每个元素表示预测结果的数量
        labels: 类别标签列表，用于坐标轴标注
        out_path: 输出图片的保存路径（支持png、jpg等格式）
        title: 图表标题，默认为"Confusion matrix"
    """
    # 将混淆矩阵转换为numpy数组，便于后续处理
    arr = np.array(cm, dtype=float)

    # 创建画布，设置图像尺寸为10x8英寸
    plt.figure(figsize=(10, 8))

    # 使用seaborn绘制热力图
    sns.heatmap(
        arr,
        annot=True,  # 在格子中显示数值
        fmt=".0f",  # 数值格式化为整数（无小数位）
        cmap="Blues",  # 使用蓝色渐变色系
        xticklabels=labels,  # X轴刻度标签为类别名称
        yticklabels=labels,  # Y轴刻度标签为类别名称
    )

    # 设置坐标轴标签和标题
    plt.ylabel("True")  # Y轴标签：真实标签
    plt.xlabel("Predicted")  # X轴标签：预测标签
    plt.title(title)  # 图表标题

    # 自动调整布局，避免标签被裁剪
    plt.tight_layout()

    # 确保输出目录存在，如果不存在则递归创建
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 保存图片，分辨率为150 DPI
    plt.savefig(out_path, dpi=150)

    # 关闭图形，释放内存
    plt.close()


def plot_bar_metrics(
        metrics_path: Path,
        out_path: Path,
        title: str = "Experiment comparison",
) -> None:
    """根据指标JSON文件绘制柱状图，用于实验结果对比。

    支持两种JSON格式：
    1. 单个实验结果字典（包含accuracy字段）
    2. 多个实验结果的列表（每个元素包含name和accuracy字段）

    参数:
        metrics_path: 指标数据JSON文件路径
        out_path: 输出图片的保存路径
        title: 图表标题，默认为"Experiment comparison"
    """
    # 读取并解析JSON文件
    data = json.loads(metrics_path.read_text(encoding="utf-8"))

    # 判断数据格式并提取实验名称和准确率
    if isinstance(data, dict) and "accuracy" in data:
        # 单个实验结果：使用父目录名作为实验名称
        names = [metrics_path.parent.name]
        accs = [data["accuracy"]]
    elif isinstance(data, list):
        # 多个实验结果列表：提取每个实验的名称和准确率
        names = [d.get("name", f"run{i}") for i, d in enumerate(data)]
        accs = [d["accuracy"] for d in data]
    else:
        # 不支持的数据格式，直接返回
        return

    # 创建画布，宽度根据实验数量动态调整（最少6英寸）
    plt.figure(figsize=(max(6, len(names) * 1.2), 4))

    # 绘制柱状图，使用钢蓝色
    plt.bar(names, accs, color="steelblue")

    # 设置坐标轴标签和标题
    plt.ylabel("Accuracy")  # Y轴标签：准确率
    plt.title(title)  # 图表标题

    # 设置X轴刻度标签旋转25度，右对齐，避免重叠
    plt.xticks(rotation=25, ha="right")

    # 自动调整布局
    plt.tight_layout()

    # 确保输出目录存在
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 保存图片
    plt.savefig(out_path, dpi=150)

    # 关闭图形
    plt.close()


def plot_loss_curve(loss_json_path: Path, out_path: Path, title: str = "Training loss", num_epochs: int = 5) -> None:
    """绘制训练损失曲线图，按epoch计算损失总和。

    参数:
        loss_json_path: 包含训练损失数据的JSON文件路径
                       格式应为列表，每个元素包含"step"和"loss"字段
        out_path: 输出图片的保存路径
        title: 图表标题，默认为"Training loss"
        num_epochs: epoch数量，默认为5
    """
    # 读取并解析JSON文件
    data = json.loads(loss_json_path.read_text(encoding="utf-8"))

    # 如果数据为空，直接返回
    if not data:
        return

    # 提取训练步数和对应的损失值
    steps = [d["step"] for d in data]
    losses = [d["loss"] for d in data]

    total_steps = len(data)
    steps_per_epoch = total_steps // num_epochs

    # 按epoch计算损失总和
    epoch_sums = []
    epoch_numbers = []

    for epoch in range(num_epochs):
        start_idx = epoch * steps_per_epoch
        end_idx = (epoch + 1) * steps_per_epoch if epoch < num_epochs - 1 else total_steps
        
        epoch_losses = losses[start_idx:end_idx]
        epoch_sum = sum(epoch_losses)
        
        epoch_sums.append(epoch_sum)
        epoch_numbers.append(epoch + 1)

    # 创建画布，设置图像尺寸为10x6英寸
    plt.figure(figsize=(10, 6))

    # 绘制折线图，使用圆点标记和实线，颜色为钢蓝色
    plt.plot(epoch_numbers, epoch_sums, marker='o', linestyle='-', 
             color='steelblue', linewidth=2.5, markersize=10)

    # 在每个点上标注具体数值
    for epoch, loss_sum in zip(epoch_numbers, epoch_sums):
        plt.annotate(f'{loss_sum:.2f}', 
                    xy=(epoch, loss_sum),
                    xytext=(0, 12),
                    textcoords='offset points',
                    ha='center',
                    fontsize=11,
                    fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.4', facecolor='yellow', alpha=0.7))

    # 设置坐标轴标签和标题
    plt.xlabel('Epoch', fontsize=12, fontweight='bold')
    plt.ylabel('Total Loss', fontsize=12, fontweight='bold')
    plt.title(title, fontsize=14, fontweight='bold', pad=20)
    plt.xticks(epoch_numbers)
    plt.grid(True, alpha=0.3, linestyle='--')

    # 自动调整布局
    plt.tight_layout()

    # 确保输出目录存在
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 保存图片
    plt.savefig(out_path, dpi=150, bbox_inches='tight')

    # 关闭图形
    plt.close()
