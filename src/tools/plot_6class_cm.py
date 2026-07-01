"""
从predictions.csv生成不含__unknown__类别的混淆矩阵图

==========================================================================================
【字体大小对照表】
------------------------------------------------------------------------------------------
| 元素               | 变量/参数              | 当前字号 |
==========================================================================================
| 矩阵内数字（annot）| annot_kws={"size": 18}| 18pt    |
| 坐标轴标题         | fontsize=20            | 20pt    |
| X轴刻度标签        | plt.xticks(fontsize=18)| 18pt    |
| Y轴刻度标签        | plt.yticks(fontsize=18)| 18pt    |
| 右侧colorbar刻度   | tick_params(labelsize) | 18pt    |
==========================================================================================

【设计原则】
- 坐标轴标题 (20pt) > 矩阵内数字 (18pt) = 刻度标签 (18pt) = colorbar (18pt)
- 形成清晰的视觉层次：标题最醒目，注释数字次之，辅助信息最小
"""

import sys
from pathlib import Path

import matplotlib

# 使用非交互式后端（Agg），适合无GUI环境下的文件输出（如服务器、Docker容器）
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# ==========================================================================================
# 全局字体设置
# ==========================================================================================
# 设置全局默认字体为 Times New Roman
# 注意：此设置对整个 matplotlib 会话生效，所有文本元素均使用该字体
plt.rcParams["font.family"] = "Times New Roman"


def load_predictions(csv_path: str) -> tuple:
    """从CSV文件加载真实标签与预测标签

    predictions.csv 文件格式（无表头行，直接从第二行开始是数据）：
        video_id,true_label,pred_label
        00011998,Excitation,Tension
        00013768,Excitation,Relaxation
        ...

    Args:
        csv_path: predictions.csv 文件的完整路径或相对路径

    Returns:
        tuple[list[str], list[str]]:
            - y_true: 真实情感标签列表，顺序与输入CSV一致
            - y_pred: 模型预测情感标签列表，顺序与输入CSV一致

    Note:
        - 使用逗号分隔解析CSV，若某行字段数少于3则跳过该行
        - 返回的两个列表长度相等，可直接通过 zip() 配对使用
    """
    y_true = []
    y_pred = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        # 跳过表头行（video_id,true_label,pred_label）
        header = f.readline()
        for line in f:
            parts = line.strip().split(',')
            # 过滤掉格式异常的行（如空行或字段数不足）
            if len(parts) >= 3:
                y_true.append(parts[1])  # 第二列：真实标签
                y_pred.append(parts[2])  # 第三列：预测标签
    return y_true, y_pred


def compute_confusion_matrix(y_true, y_pred, labels):
    """根据真实标签与预测标签计算混淆矩阵

    混淆矩阵的定义：行表示真实类别（True），列表示预测类别（Predicted）
    matrix[i][j] 表示真实为 labels[i] 但被预测为 labels[j] 的样本数量

    Args:
        y_true: 真实情感标签列表
        y_pred: 预测情感标签列表
        labels: 情感类别名称列表，定义了矩阵的行/列顺序

    Returns:
        numpy.ndarray: shape 为 (n, n) 的整数数组，其中 n = len(labels)
                       对角线元素表示正确分类的样本数

    Example:
        labels = ['Excitation', 'Fear', 'Neutral']
        y_true = ['Excitation', 'Excitation', 'Fear']
        y_pred = ['Excitation', 'Fear', 'Fear']
        # 结果矩阵：
        # [[1, 0, 0],   # Excitation: 1正确, 0误判为Fear, 0误判为Neutral
        #  [0, 1, 0],   # Fear: 0误判为Excitation, 1正确, 0误判为Neutral
        #  [0, 0, 0]]   # Neutral: 无真实样本
    """
    n = len(labels)
    # 初始化全零矩阵，数据类型为int保证计数准确性
    cm = np.zeros((n, n), dtype=int)
    # 建立标签到索引的映射，加速查找
    label_to_idx = {label: i for i, label in enumerate(labels)}

    # 遍历所有样本，更新混淆矩阵
    for true, pred in zip(y_true, y_pred):
        # 仅处理存在于定义类别中的标签（过滤掉 __unknown__ 等未定义类别）
        if true in label_to_idx and pred in label_to_idx:
            cm[label_to_idx[true]][label_to_idx[pred]] += 1

    return cm


def plot_6class_confusion_matrix(
        cm: list[list[float]],
        labels: list[str],
        out_path: Path,
) -> None:
    """绘制6类情感混淆矩阵热力图并保存为SVG矢量图

    使用 seaborn heatmap 绘制混淆矩阵，具备以下特性：
    - 方形单元格（square=True），保证视觉上每格等大
    - 色彩映射使用 Blues 色阶，数值越大颜色越深
    - 矩阵内每个单元格显示具体数值（annot=True）
    - Y轴标签竖直显示（rotation=90），X轴标签水平居中显示

    Args:
        cm: 6×6 混淆矩阵，二维列表或 numpy 数组
        labels: 6个情感类别名称列表，顺序与混淆矩阵的行列对应
        out_path: 输出 SVG 文件的保存路径（包含文件名）

    SVG 输出说明:
        - 矢量格式，无限缩放不失真，适合论文、报告使用
        - bbox_inches='tight' 自动调整边距，避免标签被截断
    """
    # 将输入数据转换为 numpy 数组，便于后续处理
    arr = np.array(cm, dtype=float)

    # ======================================================================================
    # 创建画布
    # ======================================================================================
    # figsize 单为英寸，1英寸 = 2.54厘米
    # 9×8 英寸的画布比例适合 6×6 矩阵，保证标签有足够空间且留白适中
    plt.figure(figsize=(9, 8))

    # ======================================================================================
    # 绘制热力图
    # ======================================================================================
    # sns.heatmap() 返回一个 matplotlib Axes 对象，用于后续精细调控
    ax = sns.heatmap(
        data=arr,  # 混淆矩阵数据
        annot=True,  # 在每个单元格中显示数值
        fmt=".0f",  # 数值格式：保留0位小数（整数显示）
        cmap="Blues",  # 色彩映射：从浅蓝到深蓝，数值越大颜色越深
        xticklabels=labels,  # X轴（Predicted）刻度标签
        yticklabels=labels,  # Y轴（True）刻度标签
        annot_kws={"size": 18},  # 单元格内数字的字体大小 = 18pt
        square=True,  # 强制每个单元格为正方形（视觉上更规整）
    )

    # ======================================================================================
    # 设置坐标轴标签（标题）
    # ======================================================================================
    # Y轴标签：表示真实类别（True）
    plt.ylabel("True", fontsize=20, fontweight='bold')
    # X轴标签：表示预测类别（Predicted）
    plt.xlabel("Predicted", fontsize=20, fontweight='bold')

    # ======================================================================================
    # 设置刻度标签样式
    # ======================================================================================
    # X轴（底部）：情感类别标签水平居中显示，不旋转
    # - fontsize=18: 刻度标签字体大小 = 18pt
    # - rotation=0: 标签水平显示（不倾斜）
    # - ha='center': 水平对齐方式为居中
    plt.xticks(fontsize=18, rotation=0, ha='center')

    # Y轴（左侧）：情感类别标签竖直显示
    # - fontsize=18: 刻度标签字体大小 = 18pt
    # - rotation=90: 标签逆时针旋转90度，竖直显示
    # - va='center': 垂直对齐方式为居中
    plt.yticks(fontsize=18, rotation=90, va='center')

    # ======================================================================================
    # 定制右侧 Colorbar 样式
    # ======================================================================================
    # heatmap 返回的 ax.collections[0] 是 QuadMesh 对象，从中获取 colorbar
    cbar = ax.collections[0].colorbar
    # 设置 colorbar 刻度数字的字体大小 = 13pt
    cbar.ax.tick_params(labelsize=18)

    # ======================================================================================
    # 保存图像
    # ======================================================================================
    # tight_layout() 再次调用确保标签不被裁剪
    plt.tight_layout()

    # 确保输出目录存在（如不存在则自动创建）
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 保存为 SVG 矢量格式
    # - format="svg": 指定输出格式为 SVG
    # - bbox_inches='tight': 自动调整视图范围，包含所有标签
    plt.savefig(out_path, format="svg", bbox_inches='tight')
    plt.close()  # 关闭图像释放内存


def main():
    """脚本主入口函数

    命令行参数：
        sys.argv[1]: predictions.csv 文件路径（必需）

    使用示例：
        python plot_6class_cm.py '.\outputs\Exp1_Baseline-Eval(Video Only)\20260422_235010\predictions.csv'

    输出：
        在输入 CSV 文件同目录下生成 confusion_matrix_6class.svg
    """
    # ======================================================================================
    # 参数校验
    # ======================================================================================
    # 检查是否提供了必需的 CSV 文件路径参数
    if len(sys.argv) < 2:
        print("用法: python plot_6class_cm.py <predictions.csv路径>")
        print("示例: python plot_6class_cm.py outputs/Exp1_Baseline-Eval(Video Only)/20260422_235010/predictions.csv")
        sys.exit(1)

    csv_path = sys.argv[1]

    # 验证 CSV 文件是否存在
    if not Path(csv_path).exists():
        print(f"错误: 文件不存在 - {csv_path}")
        sys.exit(1)

    # ======================================================================================
    # 执行主逻辑
    # ======================================================================================
    try:
        print(f"正在加载: {csv_path}\n")

        # 1. 从 CSV 文件加载真实标签和预测标签
        y_true, y_pred = load_predictions(csv_path)

        # 2. 定义6个情感类别（不含 __unknown__）
        # 注意：类别顺序必须与后续计算混淆矩阵时的顺序一致
        emotion_classes = [
            'Excitation',  # 兴奋
            'Fear',  # 恐惧
            'Neutral',  # 中性
            'Relaxation',  # 放松
            'Sadness',  # 悲伤
            'Tension'  # 紧张
        ]

        # 3. 计算6×6混淆矩阵
        cm = compute_confusion_matrix(y_true, y_pred, emotion_classes)

        # 4. 打印统计信息供用户确认
        print(f"类别: {', '.join(emotion_classes)}")
        print(f"矩阵形状: {cm.shape}\n")
        print(f"混淆矩阵:\n{cm}\n")

        # 5. 生成输出路径：与输入 CSV 同目录，文件名固定为 confusion_matrix_6class.svg
        out_path = Path(csv_path).parent / "confusion_matrix_6class.svg"

        # 6. 绘制并保存混淆矩阵
        plot_6class_confusion_matrix(cm, emotion_classes, out_path)

        # 7. 打印完成信息
        print(f"✓ 混淆矩阵已保存到: {out_path}")
        print(f"✓ 图表尺寸: 9×8 英寸")
        print(f"✓ 格式: SVG矢量图")

    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    # 仅当脚本直接执行时调用 main()
    # 导入为模块时不会自动执行，便于在其他 Python 代码中复用函数
    main()
