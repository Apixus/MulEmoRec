"""
================================================================================
eMotions 数据集均衡采样脚本（一体化版本）
功能：
    1. 扫描原始 parquet 文件，建立视频索引（video_id -> 文件位置映射）
    2. 从原始 parquet 文件中按类别均衡采样，保持训练/验证集划分
    3. 流式处理，边读边写，避免内存爆炸

核心思路：
    阶段一 - 建立索引：
        1. 遍历所有 parquet 文件，记录每个 video_id 所在的文件和行索引
        2. 保存索引为 pickle 文件，避免重复扫描
    
    阶段二 - 均衡采样：
        1. 读取原始标注 JSON，知道每个视频的标签和属于训练集还是验证集
        2. 按类别和子集进行分层采样，使每类样本数量均衡
        3. 根据建立的索引，快速定位视频数据
        4. 逐文件读取，边读边写，避免一次性加载所有数据到内存
        5. 输出分块的 parquet 文件，每块包含 CHUNK_SIZE 条数据
================================================================================
"""

# ============================================================================
# 第一步：导入必要的库
# ============================================================================
import os  # 文件和目录操作
import json  # 读取和写入 JSON 文件
import pickle  # 序列化和反序列化索引文件
import pandas as pd  # 处理 parquet 文件和数据框
import numpy as np  # 随机采样
from collections import defaultdict  # 创建默认字典，避免键不存在时报错
from tqdm import tqdm  # 显示进度条
from pathlib import Path  # 路径处理

# ============================================================================
# 第二步：配置参数（所有可调整的设置都集中在这里）
# ============================================================================

# ---------------------- 文件路径配置 ----------------------
# 原始 parquet 文件所在目录（包含 138 个 chunk 文件，每个约 1GB）
DATA_PATH = r"../../data/Conna/eMotions/data"

# 原始标注 JSON 文件路径（包含所有视频的标签和训练/验证划分）
JSON_PATH = r"../../data/Conna/eMotions/eMotions6_01_all.json"

# 视频索引缓存文件路径（存储 video_id -> 文件位置映射）
# 格式：{video_id: (parquet文件路径, 在文件中的行索引)}
INDEX_FILE = r"../../data/cache/video_index.pkl"

# 输出目录（采样后的数据将保存到这里）
OUTPUT_DIR = r"../../data/eMotions_balanced"

# 输出 JSON 文件名（采样后的视频列表，记录用了哪些视频）
OUTPUT_JSON = "../../data/eMotions_balanced/eMotions6_balanced.json"

# ---------------------- 采样配置 ----------------------
# 训练集采样数量配置
# 说明：Fear 类只有 763 个样本，所以全部保留；其他类各取 1600
TRAINING_SAMPLE_CONFIG = {
    "Excitation": 1600,  # 兴奋类，目标 1600 条
    "Neutral": 1600,  # 中性类，目标 1600 条
    "Relaxation": 1600,  # 放松类，目标 1600 条
    "Tension": 1600,  # 紧张类，目标 1600 条
    "Sadness": 1600,  # 悲伤类，目标 1600 条
    "Fear": 763  # 恐惧类，只有 763 条，全部保留
}

# 验证集采样数量配置
VALIDATION_SAMPLE_CONFIG = {
    "Excitation": 400,  # 兴奋类，目标 400 条
    "Neutral": 400,  # 中性类，目标 400 条
    "Relaxation": 400,  # 放松类，目标 400 条
    "Tension": 400,  # 紧张类，目标 400 条
    "Sadness": 400,  # 悲伤类，目标 400 条
    "Fear": 191  # 恐惧类，只有 191 条，全部保留
}

# ---------------------- 输出配置 ----------------------
CHUNK_SIZE = 128  # 每个输出 parquet 文件包含多少条数据（128 条适合低内存环境）
RANDOM_SEED = 42  # 随机种子，保证每次运行采样结果一致


# ============================================================================
# 第三步：定义核心函数
# ============================================================================

def build_video_index(data_path, index_file):
    """
    ========================================================================
    函数 0（新增）：建立视频索引
    ========================================================================
    功能：扫描所有 parquet 文件，建立 video_id 到文件位置的映射
    为什么需要索引：
        - 原始数据分散在多个 parquet 文件中
        - 直接查找某个视频需要遍历所有文件，效率极低
        - 建立索引后，可以通过 video_id 直接定位到具体文件和行号
    
    处理流程：
        1. 遍历 data_path 目录下所有 .parquet 文件
        2. 对每个文件，读取 video_id 列
        3. 记录每个 video_id 所在的文件路径和行索引
        4. 保存索引为 pickle 文件
    
    输入：
        data_path: 原始 parquet 文件所在目录
        index_file: 索引文件保存路径
    
    输出：
        video_index: 字典，格式为 {video_id: (file_path, row_idx)}
    
    注意：
        - 此过程可能需要较长时间（取决于文件数量）
        - 索引文件会被缓存，后续运行可直接加载
    ========================================================================
    """
    print("\n" + "=" * 70)
    print("阶段一：建立视频索引")
    print("=" * 70)
    
    # 检查索引文件是否已存在
    if os.path.exists(index_file):
        print(f"✓ 发现已有索引文件: {index_file}")
        print("  如需重新生成，请删除该文件后重试")
        
        # 询问用户是否使用现有索引
        choice = input("  是否使用现有索引？(y/n): ").strip().lower()
        if choice == 'y':
            print("  跳过索引生成，直接加载现有索引")
            return None  # 返回 None 表示不需要重新生成
        else:
            print("  将重新生成索引...")
    
    print(f"正在扫描目录: {data_path}")
    
    # 获取所有 parquet 文件
    data_dir = Path(data_path)
    parquet_files = list(data_dir.glob("*.parquet"))
    
    if not parquet_files:
        raise FileNotFoundError(f"在 {data_path} 中未找到任何 parquet 文件")
    
    print(f"✓ 找到 {len(parquet_files)} 个 parquet 文件")
    
    # 建立索引
    video_index = {}
    print("\n开始建立索引（这可能需要几分钟）...")
    
    for file_path in tqdm(parquet_files, desc="扫描文件"):
        try:
            # 读取 parquet 文件的 video_id 列
            df = pd.read_parquet(file_path, columns=['video_id'])
            
            # 遍历每一行，记录位置
            for row_idx, video_id in enumerate(df['video_id']):
                video_index[video_id] = (str(file_path), row_idx)
            
            # 释放内存
            del df
            
        except Exception as e:
            print(f"\n⚠️  读取文件 {file_path.name} 失败: {e}")
            continue
    
    print(f"\n✓ 索引建立完成，共包含 {len(video_index):,} 个视频")
    
    # 保存索引文件
    os.makedirs(os.path.dirname(index_file), exist_ok=True)
    with open(index_file, 'wb') as f:
        pickle.dump(video_index, f)
    
    file_size = os.path.getsize(index_file) / (1024 * 1024)
    print(f"✓ 索引已保存到: {index_file}")
    print(f"  文件大小: {file_size:.2f} MB")
    
    return video_index


def load_video_index(index_file):
    """
    ========================================================================
    函数 1：加载视频索引
    ========================================================================
    功能：从之前保存的 pickle 文件中加载视频索引
    输入：
        index_file: 索引文件路径（如 data/cache/video_index.pkl）
    输出：
        video_index: 字典，格式为 {video_id: (file_path, row_idx)}
                     其中 file_path 是视频所在的 parquet 文件路径，
                     row_idx 是该视频在文件中的行索引（0-based）
    ========================================================================
    """
    print("\n" + "=" * 70)
    print("阶段二：加载视频索引")
    print("=" * 70)

    # 检查索引文件是否存在，如果不存在则报错
    if not os.path.exists(index_file):
        raise FileNotFoundError(
            f"索引文件不存在: {index_file}\n"
            f"请先运行索引生成步骤，或确保已执行过 build_video_index()"
        )

    print(f"正在加载索引文件: {index_file}")

    # 使用 pickle 加载索引（pickle 是 Python 的序列化格式）
    with open(index_file, 'rb') as f:
        video_index = pickle.load(f)

    print(f"✓ 索引加载完成，共包含 {len(video_index):,} 个视频")
    return video_index


def load_original_labels(json_path):
    """
    ========================================================================
    函数 2：加载原始标注信息
    ========================================================================
    功能：从原始 JSON 文件中读取每个视频的标签和子集划分
    输入：
        json_path: 原始标注 JSON 文件路径
    输出：
        video_info: 字典，格式为 {video_id: {"label": str, "subset": str}}
                    label: 情感类别（Excitation/Neutral/...）
                    subset: 数据集划分（training/validation）
    ========================================================================
    """
    print("\n" + "=" * 70)
    print("步骤 1：加载原始标注信息")
    print("=" * 70)

    # 检查 JSON 文件是否存在
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"JSON 文件不存在: {json_path}")

    print(f"正在加载标注文件: {json_path}")

    # 读取 JSON 文件
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 提取每个视频的信息
    # data["database"] 包含了所有视频，键是 video_id，值是视频的详细信息
    video_info = {}
    for video_id, info in data["database"].items():
        video_info[video_id] = {
            "label": info["annotations"]["label"],  # 情感标签
            "subset": info["subset"]  # training 或 validation
        }

    print(f"✓ 标注信息加载完成，共包含 {len(video_info):,} 个视频")

    # 打印原始数据的分布统计（用于参考）
    # 这里会统计每个子集和每个类别的数量
    print("\n原始数据分布统计：")
    subset_count = defaultdict(int)
    label_count = defaultdict(int)
    for info in video_info.values():
        subset_count[info["subset"]] += 1
        label_count[info["label"]] += 1
    print(f"  子集分布: {dict(subset_count)}")
    print(f"  标签分布: {dict(label_count)}")

    return video_info


def stratified_sampling(video_info, train_config, val_config, random_seed):
    """
    ========================================================================
    函数 3：执行分层采样
    ========================================================================
    功能：按照配置的数量，从训练集和验证集中分别对每个类别进行采样
    采样策略：
        - 如果某类样本数 >= 目标数，则随机采样目标数量（无放回）
        - 如果某类样本数 < 目标数，则全部保留（样本不足）
    输入：
        video_info: 所有视频的标注信息 {video_id: {"label": str, "subset": str}}
        train_config: 训练集采样配置 {类别: 目标数量}
        val_config: 验证集采样配置 {类别: 目标数量}
        random_seed: 随机种子，保证结果可重复
    输出：
        sampled_videos: 采样后的视频列表 {video_id: {"label": str, "subset": str}}
    ========================================================================
    """
    print("\n" + "=" * 70)
    print("步骤 2：执行分层采样")
    print("=" * 70)

    # 设置随机种子，保证每次运行结果一致
    np.random.seed(random_seed)
    print(f"随机种子已设置为: {random_seed}")

    # 第一步：按子集和类别对视频进行分组
    # grouped[subset][label] = [video_id1, video_id2, ...]
    grouped = defaultdict(lambda: defaultdict(list))
    for video_id, info in video_info.items():
        grouped[info["subset"]][info["label"]].append(video_id)

    sampled_videos = {}  # 存储采样结果

    # ---------------------- 处理训练集 ----------------------
    print("\n--- 训练集采样 ---")
    for label, target_count in train_config.items():
        # 获取该类别的所有视频 ID
        available = grouped["training"].get(label, [])
        actual_count = len(available)

        if actual_count == 0:
            print(f"  ⚠️  {label}: 无可用样本")
            continue

        # 决定采样数量
        if actual_count <= target_count:
            # 样本不足，全部保留
            selected = available.copy()
            print(f"  {label:<12}: 目标 {target_count:>4}, 实际 {actual_count:>4} (不足，全部保留)")
        else:
            # 随机采样 target_count 个（无放回）
            selected = list(np.random.choice(available, target_count, replace=False))
            print(f"  {label:<12}: 目标 {target_count:>4}, 实际 {actual_count:>4} (采样 {target_count:>4})")

        # 记录采样结果
        for video_id in selected:
            sampled_videos[video_id] = {"label": label, "subset": "training"}

    # ---------------------- 处理验证集 ----------------------
    print("\n--- 验证集采样 ---")
    for label, target_count in val_config.items():
        available = grouped["validation"].get(label, [])
        actual_count = len(available)

        if actual_count == 0:
            print(f"  ⚠️  {label}: 无可用样本")
            continue

        if actual_count <= target_count:
            selected = available.copy()
            print(f"  {label:<12}: 目标 {target_count:>4}, 实际 {actual_count:>4} (不足，全部保留)")
        else:
            selected = list(np.random.choice(available, target_count, replace=False))
            print(f"  {label:<12}: 目标 {target_count:>4}, 实际 {actual_count:>4} (采样 {target_count:>4})")

        for video_id in selected:
            sampled_videos[video_id] = {"label": label, "subset": "validation"}

    print(f"\n✓ 采样完成，共选中 {len(sampled_videos):,} 个视频")
    return sampled_videos


def verify_sampling_distribution(sampled_videos, train_config, val_config):
    """
    ========================================================================
    函数 4：验证采样后的数据分布
    ========================================================================
    功能：统计采样后的数据分布，并与目标配置进行对比
    输入：
        sampled_videos: 采样后的视频列表
        train_config: 训练集目标配置
        val_config: 验证集目标配置
    输出：
        打印分布对比表格，显示是否达标
    ========================================================================
    """
    print("\n" + "=" * 70)
    print("步骤 3：验证采样分布")
    print("=" * 70)

    # 统计实际分布
    actual_dist = defaultdict(lambda: defaultdict(int))
    for info in sampled_videos.values():
        actual_dist[info["subset"]][info["label"]] += 1

    # ---------------------- 验证训练集 ----------------------
    print("\n--- 训练集分布验证 ---")
    print(f"{'类别':<15} {'目标':<8} {'实际':<8} {'状态'}")
    print("-" * 45)

    train_actual_total = 0
    train_target_total = 0
    for label in train_config.keys():
        target = train_config[label]
        actual = actual_dist["training"].get(label, 0)
        train_actual_total += actual
        train_target_total += target

        # 判断状态
        if actual == target:
            status = "✅ 达标"
        elif actual < target:
            status = "⚠️ 不足"
        else:
            status = "⚠️ 超额"
        print(f"{label:<15} {target:<8} {actual:<8} {status}")

    print(f"\n训练集总计: 实际 {train_actual_total:,} / 目标 {train_target_total:,}")

    # ---------------------- 验证验证集 ----------------------
    print("\n--- 验证集分布验证 ---")
    print(f"{'类别':<15} {'目标':<8} {'实际':<8} {'状态'}")
    print("-" * 45)

    val_actual_total = 0
    val_target_total = 0
    for label in val_config.keys():
        target = val_config[label]
        actual = actual_dist["validation"].get(label, 0)
        val_actual_total += actual
        val_target_total += target

        if actual == target:
            status = "✅ 达标"
        elif actual < target:
            status = "⚠️ 不足"
        else:
            status = "⚠️ 超额"
        print(f"{label:<15} {target:<8} {actual:<8} {status}")

    print(f"\n验证集总计: 实际 {val_actual_total:,} / 目标 {val_target_total:,}")
    print(f"\n总计: {train_actual_total + val_actual_total:,} 个视频")


def save_sampled_json(sampled_videos, output_dir, output_filename):
    """
    ========================================================================
    函数 5：保存采样后的视频列表为 JSON 文件
    ========================================================================
    功能：将采样后的视频信息保存为 JSON 文件，格式与原始 JSON 保持一致
    用途：
        - 记录最终用了哪些视频
        - 后续可以根据这个 JSON 快速获取视频的标签信息
        - 方便复现实验
    输入：
        sampled_videos: 采样后的视频列表 {video_id: {"label": str, "subset": str}}
        output_dir: 输出目录
        output_filename: 输出文件名（如 eMotions6_balanced.json）
    输出：
        JSON 文件
    ========================================================================
    """
    print("\n" + "=" * 70)
    print("步骤 4：保存采样列表为 JSON 文件")
    print("=" * 70)

    # 创建输出目录（如果不存在）
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, output_filename)

    # 构建与原始 JSON 相同格式的数据结构
    output_data = {
        "labels": ["Excitation", "Fear", "Neutral", "Relaxation", "Sadness", "Tension"],
        "database": {}
    }

    # 填充数据库
    for video_id, info in sampled_videos.items():
        output_data["database"][video_id] = {
            "subset": info["subset"],
            "annotations": {"label": info["label"]}
        }

    # 写入 JSON 文件（带缩进，便于阅读）
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    # 打印文件信息
    file_size = os.path.getsize(output_path) / 1024
    print(f"✓ JSON 文件已保存: {output_path}")
    print(f"  文件大小: {file_size:.2f} KB")
    print(f"  包含视频数: {len(sampled_videos):,}")


def extract_and_save_streaming(sampled_videos, video_index, output_dir, chunk_size=1000):
    """
    ========================================================================
    函数 6（核心函数）：流式提取并保存视频数据
    ========================================================================
    功能：根据采样列表和索引，从原始 parquet 文件中读取视频数据，边读边写
    为什么用流式：
        - 原始数据有 138 个文件，每个 1GB，总大小 138GB
        - 如果一次性读取所有数据，内存会爆炸
        - 所以采用"按文件读取 -> 提取需要的行 -> 立即保存 -> 释放内存"的策略
    处理流程：
        1. 按文件分组：将采样的视频 ID 按照它们所在的文件分组
        2. 逐文件处理：对于每个文件，只读取一次，提取该文件中所有需要的行
        3. 边读边写：每积累到 chunk_size 条数据，就保存为一个文件
        4. 分别收集训练/验证数据，最后再单独保存
    输入：
        sampled_videos: 采样后的视频列表
        video_index: 视频位置索引 {video_id: (file_path, row_idx)}
        output_dir: 输出目录
        chunk_size: 每个输出文件包含的数据条数
    输出：
        all_output_files: 保存的所有分块文件路径列表
    ========================================================================
    """
    print("\n" + "=" * 70)
    print("步骤 5（流式优化版）：边读边写提取数据")
    print("=" * 70)

    # ---------------------- 第一步：按文件分组 ----------------------
    # 目的：将采样的视频按所在文件分组，这样每个文件只需要读取一次
    # file_to_videos[file_path] = [{video_id, row_idx, label, subset}, ...]
    print("正在按文件分组...")
    file_to_videos = defaultdict(list)

    missing_count = 0  # 记录不在索引中的视频数量
    for video_id, info in sampled_videos.items():
        # 检查视频是否在索引中
        if video_id not in video_index:
            missing_count += 1
            continue

        # 获取视频在原始文件中的位置
        file_path, row_idx = video_index[video_id]

        # 将该视频添加到对应文件的列表中
        file_to_videos[file_path].append({
            'video_id': video_id,
            'row_idx': row_idx,
            'label': info['label'],
            'subset': info['subset']
        })

    if missing_count > 0:
        print(f"⚠️  警告: {missing_count} 个视频不在索引中，已跳过")

    print(f"✓ 分组完成，共 {len(file_to_videos)} 个文件需要读取")

    # ---------------------- 第二步：准备输出 ----------------------
    os.makedirs(output_dir, exist_ok=True)

    # 用于统计和存储
    all_output_files = []  # 记录所有保存的文件路径
    current_chunk_data = []  # 当前分块的数据缓存
    chunk_counter = 0  # 分块计数器
    total_processed = 0  # 已处理的视频总数

    # 这些是训练集和验证集单独保存时的分块大小
    TRAIN_CHUNK_SIZE = 5000  # 训练集每块 5000 条
    VAL_CHUNK_SIZE = 2000  # 验证集每块 2000 条

    # ---------------------- 第三步：逐文件处理（核心循环） ----------------------
    print("\n开始流式处理...")

    # tqdm 显示进度条，按文件显示
    for file_path, video_list in tqdm(file_to_videos.items(), desc="处理文件"):
        try:
            # 【关键操作】读取整个 parquet 文件（约 1GB）
            df = pd.read_parquet(file_path)

            # 获取该文件中需要提取的行索引列表
            row_indices = [item['row_idx'] for item in video_list]

            # 【批量提取】一次性提取所有需要的行（比逐行读取快得多）
            batch_data = df.iloc[row_indices].to_dict('records')

            # 处理每一条提取的数据
            for item, row_data in zip(video_list, batch_data):
                # 添加额外信息（视频ID、子集、原始标签）
                row_data['video_id'] = item['video_id']
                row_data['subset'] = item['subset']
                row_data['original_label'] = item['label']

                # 添加到当前分块缓存
                current_chunk_data.append(row_data)
                total_processed += 1

                # 分别收集训练/验证数据（用于最后单独保存）

                # 当缓存达到 chunk_size 时，保存为文件
                if len(current_chunk_data) >= chunk_size:
                    # 转换为 DataFrame
                    chunk_df = pd.DataFrame(current_chunk_data)
                    # 生成文件名（4位数字编号，便于排序）
                    output_file = os.path.join(output_dir, f"balanced_emotions_chunk_{chunk_counter:04d}.parquet")
                    # 保存为 parquet 文件
                    chunk_df.to_parquet(output_file, index=False)
                    all_output_files.append(output_file)

                    # 清空缓存，准备下一个分块
                    current_chunk_data = []
                    chunk_counter += 1

                    # 定期打印进度（每 2000 条打印一次）
                    if total_processed % 2000 == 0:
                        print(f"\n  已处理 {total_processed} 条，已保存 {chunk_counter} 个文件...")

            # 释放 DataFrame 内存（重要！避免内存累积）
            del df

        except Exception as e:
            # 如果某个文件读取失败，记录错误但继续处理其他文件
            print(f"\n❌ 读取文件 {os.path.basename(file_path)} 失败: {e}")
            continue

    # ---------------------- 第四步：保存剩余数据 ----------------------
    # 处理最后一批不足 chunk_size 的数据
    if len(current_chunk_data) > 0:
        chunk_df = pd.DataFrame(current_chunk_data)
        output_file = os.path.join(output_dir, f"balanced_emotions_chunk_{chunk_counter:04d}.parquet")
        chunk_df.to_parquet(output_file, index=False)
        all_output_files.append(output_file)
        chunk_counter += 1

    print(f"\n✓ 成功处理 {total_processed:,} 条视频数据")
    print(f"✓ 已保存 {chunk_counter} 个分块文件")

    # ---------------------- 第五步：保存分离的训练集和验证集 ----------------------
    # 目的：为了方便使用，将训练集和验证集分别保存为单独的文件
    # print("\n" + "=" * 70)
    # print("步骤 7：保存分离的训练集和验证集")
    # print("=" * 70)

    # 保存训练集（分块保存，避免内存问题）
    # if train_data:
    #     print(f"正在保存训练集 ({len(train_data):,} 条)...")
    #     train_chunks = (len(train_data) + TRAIN_CHUNK_SIZE - 1) // TRAIN_CHUNK_SIZE
    #
    #     for i in range(train_chunks):
    #         start = i * TRAIN_CHUNK_SIZE
    #         end = min((i + 1) * TRAIN_CHUNK_SIZE, len(train_data))
    #         chunk_df = pd.DataFrame(train_data[start:end])
    #
    #         # 如果只有一块，直接叫 training_set.parquet；否则分块命名
    #         if train_chunks == 1:
    #             output_file = os.path.join(output_dir, "training_set.parquet")
    #         else:
    #             output_file = os.path.join(output_dir, f"training_set_part_{i:03d}.parquet")
    #
    #         chunk_df.to_parquet(output_file, index=False)
    #         print(f"  ✓ 已保存: {os.path.basename(output_file)} ({end - start} 条)")
    #
    # # 保存验证集（分块保存）
    # if val_data:
    #     print(f"正在保存验证集 ({len(val_data):,} 条)...")
    #     val_chunks = (len(val_data) + VAL_CHUNK_SIZE - 1) // VAL_CHUNK_SIZE
    #
    #     for i in range(val_chunks):
    #         start = i * VAL_CHUNK_SIZE
    #         end = min((i + 1) * VAL_CHUNK_SIZE, len(val_data))
    #         chunk_df = pd.DataFrame(val_data[start:end])
    #
    #         if val_chunks == 1:
    #             output_file = os.path.join(output_dir, "validation_set.parquet")
    #         else:
    #             output_file = os.path.join(output_dir, f"validation_set_part_{i:03d}.parquet")
    #
    #         chunk_df.to_parquet(output_file, index=False)
    #         print(f"  ✓ 已保存: {os.path.basename(output_file)} ({end - start} 条)")

    # 计算并打印总文件大小
    total_size = sum(os.path.getsize(f) for f in all_output_files) / (1024 * 1024)
    print(f"\n✓ 所有数据保存完成！")
    print(f"  分块文件数: {len(all_output_files)}")
    print(f"  总大小: {total_size:.2f} MB")
    print(f"  输出目录: {output_dir}")

    return all_output_files


# ============================================================================
# 第四步：主函数（协调所有步骤）
# ============================================================================

def main():
    """
    ========================================================================
    主函数：按顺序执行所有步骤
    ========================================================================
    执行流程：
        阶段一 - 建立索引（可选，如果索引已存在可跳过）：
            0. 扫描 parquet 文件，建立 video_id -> 文件位置映射
        
        阶段二 - 均衡采样：
            1. 加载视频索引（快速定位视频位置）
            2. 加载原始标注信息（获取标签和子集）
            3. 执行分层采样（按配置选择视频）
            4. 验证采样分布（检查是否达标）
            5. 保存采样列表为 JSON（记录用了哪些视频）
            6. 流式提取视频数据并保存为分块 parquet（核心耗时代码）
    ========================================================================
    """
    print("\n" + "=" * 70)
    print("eMotions 数据集均衡采样工具（一体化版本）")
    print("=" * 70)
    print(f"配置信息:")
    print(f"  - 原始数据路径: {DATA_PATH}")
    print(f"  - 输出目录: {OUTPUT_DIR}")
    print(f"  - 训练集采样: 每类 1600 (Fear: 763)")
    print(f"  - 验证集采样: 每类 400 (Fear: 191)")
    print(f"  - 每块大小: {CHUNK_SIZE} 条")
    print(f"  - 随机种子: {RANDOM_SEED}")
    print("=" * 70)

    try:
        # 阶段一：建立索引（如果不存在或用户选择重新生成）
        video_index = build_video_index(DATA_PATH, INDEX_FILE)
        
        # 如果 build_video_index 返回 None，说明使用了现有索引，需要加载
        if video_index is None:
            video_index = load_video_index(INDEX_FILE)

        # 阶段二：均衡采样
        
        # 步骤 1：加载标注
        video_info = load_original_labels(JSON_PATH)

        # 步骤 2：执行采样
        sampled_videos = stratified_sampling(
            video_info,
            TRAINING_SAMPLE_CONFIG,
            VALIDATION_SAMPLE_CONFIG,
            RANDOM_SEED
        )

        # 步骤 3：验证分布
        verify_sampling_distribution(
            sampled_videos,
            TRAINING_SAMPLE_CONFIG,
            VALIDATION_SAMPLE_CONFIG
        )

        # 步骤 4：保存 JSON
        save_sampled_json(sampled_videos, OUTPUT_DIR, OUTPUT_JSON)

        # 步骤 5：流式提取并保存（边读边写）
        extract_and_save_streaming(sampled_videos, video_index, OUTPUT_DIR, CHUNK_SIZE)

        # 完成
        print("\n" + "=" * 70)
        print("🎉 所有任务完成！")
        print("=" * 70)

    except Exception as e:
        print(f"\n❌ 程序执行出错: {e}")
        import traceback
        traceback.print_exc()


# ============================================================================
# 第五步：程序入口
# ============================================================================

if __name__ == "__main__":
    main()
