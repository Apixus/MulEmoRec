"""数据集分析可视化工具

用于绘制数据集的分布统计图表，包括：
- 数据集划分饼图
- 情感标签分布柱状图
- 按数据集划分的情感分布对比图
"""

import json
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from src.utils.load_config import load_yaml_config


def plot_dataset_analysis():
    """绘制数据集分析图表并保存为PNG文件
    
    从配置文件中读取labels_json路径，加载数据后生成三个独立的可视化图表：
    1. 数据集划分饼图 (dataset_split_pie.png)
    2. 情感分布柱状图 (emotion_distribution_bar.png)
    3. 按数据集划分的情感分布对比图 (label_distribution_by_split.png)
    
    所有图表保存到项目根目录下的 data/img 目录。
    """
    
    # 获取项目根目录（src 的父目录）
    project_root = Path(__file__).resolve().parent.parent.parent
    
    # 加载配置获取labels_json路径
    base_config = load_yaml_config("configs/base_config.yaml", key="base")
    json_path = base_config["labels_json"]
    
    # 验证文件是否存在
    if not Path(json_path).exists():
        raise FileNotFoundError(f"标签文件不存在: {json_path}")
    
    # 加载JSON文件
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 转换为DataFrame（参考notebook中的正确方式）
    records = []
    for video_id, info in data['database'].items():
        records.append({
            'video_id': video_id,
            'split': info['subset'],
            'label': info['annotations']['label']
        })
    
    df = pd.DataFrame(records)
    
    # 设置图像质量参数
    plt.rcParams['figure.dpi'] = 300
    plt.rcParams['savefig.dpi'] = 300
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['axes.labelsize'] = 12
    
    # 创建输出目录（项目根目录下的 data/img）
    output_dir = project_root / "data" / "img"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 创建第一个图：数据集划分饼图
    fig1, ax1 = plt.subplots(figsize=(8, 6))
    split_counts = df['split'].value_counts()
    colors = ['#ff9999', '#66b3ff', '#99ff99']
    wedges, texts, autotexts = ax1.pie(split_counts.values,
                                       labels=split_counts.index,
                                       colors=colors,
                                       autopct='%1.1f%%',
                                       startangle=90,
                                       textprops={'fontsize': 12})
    ax1.set_title('Dataset Split Ratio', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    save_path1 = output_dir / "dataset_split_pie.png"
    plt.savefig(save_path1, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"已保存: {save_path1}")
    
    # 创建第二个图：标签分布柱状图
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    label_counts = df['label'].value_counts()
    bars = ax2.bar(range(len(label_counts)), label_counts.values, color='skyblue', edgecolor='black')
    ax2.set_title('Emotion Distribution', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Emotion', fontsize=12)
    ax2.set_ylabel('Count', fontsize=12)
    ax2.set_xticks(range(len(label_counts)))
    ax2.set_xticklabels(label_counts.index, rotation=45, ha='right')
    
    # 添加数值标签
    for bar, count in zip(bars, label_counts.values):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                 str(count), ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    save_path2 = output_dir / "emotion_distribution_bar.png"
    plt.savefig(save_path2, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"已保存: {save_path2}")
    
    # 创建第三个图：各数据集的标签分布对比
    fig3, ax3 = plt.subplots(figsize=(12, 6))
    # 创建交叉表
    crosstab = pd.crosstab(df['label'], df['split'])
    crosstab.plot(kind='bar', ax=ax3, color=['#66b3ff', '#ff9999'], edgecolor='black')
    ax3.set_title('Label Distribution by Split', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Emotion', fontsize=12)
    ax3.set_ylabel('Count', fontsize=12)
    ax3.legend(title='Split')
    ax3.tick_params(axis='x', rotation=45)
    
    # 为分组柱状图添加数字标签
    for i, (label, row) in enumerate(crosstab.iterrows()):
        training_count = row['training']
        validation_count = row['validation']
        # 在training柱子上方添加数字
        ax3.text(i - 0.15, training_count + 5, str(training_count),
                 ha='center', va='bottom', fontsize=9)
        # 在validation柱子上方添加数字
        ax3.text(i + 0.15, validation_count + 5, str(validation_count),
                 ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    save_path3 = output_dir / "label_distribution_by_split.png"
    plt.savefig(save_path3, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"已保存: {save_path3}")


if __name__ == "__main__":
    plot_dataset_analysis()
