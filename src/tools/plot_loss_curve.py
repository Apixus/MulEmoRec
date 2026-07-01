"""
从 loss_curve.json 绘制训练损失曲线

【功能说明】
读取训练过程中保存的损失数据，计算每轮损失总和并绘制折线图。

【输入文件】
- loss_curve.json: 包含训练步数和对应损失值的 JSON 数组

【输出文件】
- loss_curve.svg: SVG 矢量格式的损失曲线图
- loss_summary.json: 每轮损失统计摘要

【设计规范】
- 字体: Times New Roman（全局）
- 坐标轴标题: 加粗，20pt
- 刻度标签: 18pt
- 折线点数值标注: 18pt
- 折线宽度: 2.5pt
- 线条颜色: 蓝色
- 无边框背景
- 无图表标题
- 输出格式: SVG 矢量图
- X轴: Epoch（轮次），损失值为每轮的总和（sum）

【使用示例】
python src/tools/plot_loss_curve.py './outputs/Exp3_LoRA-Fine-tune(Video Only)/20260514_143321/loss_curve.json'
"""

import sys
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# 全局字体设置
plt.rcParams["font.family"] = "Times New Roman"

# 训练配置：总共5轮，每轮11,569步
TOTAL_EPOCHS = 5
STEPS_PER_EPOCH = 11569


def load_loss_data(json_path: str) -> tuple:
    """加载损失曲线数据

    Args:
        json_path: loss_curve.json 文件路径

    Returns:
        tuple[list[int], list[float]]: (epochs, epoch_losses)
            - epochs: 轮次列表 [1, 2, 3, 4, 5]
            - epoch_losses: 每轮损失总和列表
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    losses = [item['loss'] for item in data]

    # 将step级别的损失聚合到epoch级别（求和）
    epochs = []
    epoch_losses = []

    for epoch in range(1, TOTAL_EPOCHS + 1):
        start_idx = (epoch - 1) * STEPS_PER_EPOCH
        end_idx = epoch * STEPS_PER_EPOCH

        if end_idx <= len(losses):
            epoch_loss = sum(losses[start_idx:end_idx])
        else:
            epoch_loss = sum(losses[start_idx:])

        epochs.append(epoch)
        epoch_losses.append(epoch_loss)

    return epochs, epoch_losses


def save_summary(epochs: list[int], epoch_losses: list[float], out_path: Path) -> None:
    """保存损失统计摘要到JSON文件

    Args:
        epochs: 轮次列表
        epoch_losses: 每轮损失总和列表
        out_path: 输出JSON文件路径
    """
    summary = {
        "total_epochs": TOTAL_EPOCHS,
        "steps_per_epoch": STEPS_PER_EPOCH,
        "epochs": epochs,
        "loss_sum_per_epoch": epoch_losses,
        "loss_mean_per_step": [loss / STEPS_PER_EPOCH for loss in epoch_losses],
        "total_loss": sum(epoch_losses)
    }

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


def plot_loss_curve(epochs: list[int], epoch_losses: list[float], out_path: Path) -> None:
    """绘制损失折线图

    Args:
        epochs: 轮次列表
        epoch_losses: 每轮损失总和列表
        out_path: 输出文件路径（SVG格式）
    """
    fig, ax = plt.subplots(figsize=(10, 7))

    # 绘制折线
    ax.plot(epochs, epoch_losses, color='#1E90FF', linewidth=2.5,
            marker='o', markersize=12, markerfacecolor='#1E90FF',
            markeredgecolor='white', markeredgewidth=2)

    # 在每个点上标注数值（保留两位小数，添加白色背景避免与折线重叠）
    for x, y in zip(epochs, epoch_losses):
        ax.annotate(f'{y:.2f}',
                    xy=(x, y),
                    xytext=(0, 20),
                    textcoords='offset points',
                    ha='center',
                    fontsize=18,
                    fontweight='bold',
                    color='#1E90FF',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='none', alpha=0.8))

    # 设置坐标轴标题
    ax.set_xlabel("Epoch", fontsize=20, fontweight='bold')
    ax.set_ylabel("Loss (Sum)", fontsize=20, fontweight='bold')

    # 设置刻度标签字体大小（与折线点数值标注一致）
    ax.tick_params(axis='both', labelsize=18)

    # 设置X轴范围和刻度
    ax.set_xlim(0.5, TOTAL_EPOCHS + 0.5)
    ax.set_xticks(range(1, TOTAL_EPOCHS + 1, 1))

    # 设置网格（浅色虚线）
    ax.grid(True, linestyle='--', alpha=0.4)

    # 移除顶部和右侧边框
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # 调整布局
    plt.tight_layout()

    # 确保输出目录存在
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 保存为 SVG 矢量图
    plt.savefig(out_path, format="svg", bbox_inches='tight')
    plt.close()


def main():
    """主入口"""
    if len(sys.argv) < 2:
        print("用法: python plot_loss_curve.py <loss_curve.json路径>")
        print(
            "示例: python plot_loss_curve.py './outputs/Exp3_LoRA-Fine-tune(Video Only)/20260427_101215/loss_curve.json'")
        sys.exit(1)

    json_path = sys.argv[1]

    if not Path(json_path).exists():
        print(f"错误: 文件不存在 - {json_path}")
        sys.exit(1)

    try:
        print(f"正在加载: {json_path}\n")

        # 加载数据（每轮损失求和）
        epochs, epoch_losses = load_loss_data(json_path)
        print(f"Epoch数量: {len(epochs)}")
        print(f"每轮损失总和: {[f'{loss:.2f}' for loss in epoch_losses]}\n")

        # 生成输出路径
        run_dir = Path(json_path).parent
        svg_path = run_dir / "loss_curve.svg"
        json_summary_path = run_dir / "loss_summary.json"

        # 保存统计摘要
        save_summary(epochs, epoch_losses, json_summary_path)
        print(f"✓ 统计摘要已保存到: {json_summary_path}")

        # 绘图并保存
        plot_loss_curve(epochs, epoch_losses, svg_path)

        print(f"✓ 损失曲线已保存到: {svg_path}")
        print(f"✓ 图表尺寸: 10×7 英寸")
        print(f"✓ 格式: SVG矢量图")

    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
