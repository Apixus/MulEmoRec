# ============================================================================
# Parquet 视频数据解码工具
# 功能：从 parquet 文件中提取二进制视频数据，保存为独立的 MP4 文件
# 适用场景：将 eMotions_balanced 采样后的数据集转换为可直接使用的视频文件
# ============================================================================

import pandas as pd  # 读取和处理 parquet 文件
import os  # 文件和目录操作
import time  # 性能计时
import glob  # 文件路径模式匹配
from pathlib import Path  # 现代化路径处理

# ========== 在这里修改参数 ==========
# 输入路径：可以是单个 parquet 文件路径，或包含多个 parquet 文件的文件夹
input_path = r'../../data/eMotions/data'

# 输出文件夹：所有解码后的视频将保存到此目录
output_dir = r"../../data/eMotions_balanced_video"


# ==================================

def decode_parquet_videos(parquet_path, output_dir):
    """
    ========================================================================
    函数：解码单个 parquet 文件中的所有视频
    ========================================================================
    
    功能说明：
        从指定的 parquet 文件中读取二进制视频数据（bytes 格式），
        将其逐个提取并保存为独立的 .mp4 文件到输出目录。
    
    处理流程：
        1. 读取 parquet 文件为 DataFrame
        2. 自动检测包含视频数据的列（video_data/video/bytes 等）
        3. 遍历每一行，提取 bytes 数据
        4. 根据原始文件名或索引生成输出文件名
        5. 将 bytes 写入 .mp4 文件
        6. 统计成功/失败数量及耗时
    
    输入参数：
        parquet_path (str): parquet 文件的完整路径
        output_dir (str): 视频输出目录路径
    
    返回值：
        dict: 包含处理统计信息的字典，键包括：
            - 'file': 处理的文件名
            - 'videos': 成功解码的视频数量
            - 'failed': 失败的数量
            - 'size_mb': 输出总大小（MB）
            - 'avg_kb': 平均每个视频大小（KB）
            - 'decode_time': 解码耗时（秒）
            - 'read_time': 读取 parquet 耗时（秒）
            - 'output_dir': 输出目录路径
        
        如果读取文件失败，返回 None
    
    异常处理：
        - parquet 文件损坏或格式错误
        - 视频数据列不存在
        - 文件写入权限不足
        - 磁盘空间不足
    
    注意事项：
        - 所有视频都保存到同一个输出目录，不进行子目录分类
        - 如果文件名冲突，会自动添加 _1, _2 等后缀
        - 每处理 50 个视频打印一次进度
    ========================================================================
    """
    print(f"\n{'=' * 60}")
    print(f"正在处理: {os.path.basename(parquet_path)}")
    print(f"{'=' * 60}")

    # 创建输出目录（如果不存在）
    # exist_ok=True 表示目录已存在时不会报错
    os.makedirs(output_dir, exist_ok=True)

    # 读取 parquet 文件并计时
    read_start = time.time()
    try:
        df = pd.read_parquet(parquet_path)
        read_time = time.time() - read_start
    except Exception as e:
        # 捕获所有读取异常（文件损坏、格式错误、权限问题等）
        print(f"错误: 无法读取文件 {parquet_path}: {e}")
        return None

    print(f"读取耗时: {read_time:.2f}秒")
    print(f"数据形状: {df.shape}")

    # ---------------------- 自动检测视频数据列 ----------------------
    # 目的：找到包含二进制视频数据（bytes 类型）的列
    # 策略：按优先级检查常见列名，然后遍历所有列查找 bytes 类型

    col_name = None  # 存储找到的列名

    # 优先级1：检查标准列名
    if 'video_data' in df.columns:
        col_name = 'video_data'
    elif 'video' in df.columns:
        col_name = 'video'
    elif 'bytes' in df.columns:
        col_name = 'bytes'
    else:
        # 优先级2：遍历所有列，查找第一个 bytes 类型的列
        for col in df.columns:
            # 检查列的数据类型是否为 object（pandas 中 bytes 存储为 object）
            # 并且第一行的数据确实是 bytes 类型
            if df[col].dtype == 'object' and isinstance(df[col].iloc[0], bytes):
                col_name = col
                break

    # 如果仍未找到合适的列，报错退出
    if col_name is None:
        print(f"错误: 在 {parquet_path} 中未找到视频数据列")
        print(f"可用列: {df.columns.tolist()}")
        return None

    print(f"使用列: {col_name}")

    # ---------------------- 检测文件名列 ----------------------
    # 目的：如果有原始文件名列，则使用该名称；否则使用索引生成文件名

    name_col = None  # 存储文件名列的名称

    if 'file_name' in df.columns:
        name_col = 'file_name'
    elif 'filename' in df.columns:
        name_col = 'filename'
    elif 'name' in df.columns:
        name_col = 'name'

    if name_col is None:
        print(f"警告: 没有找到文件名列，将使用索引作为文件名")

    # ---------------------- 解码并保存视频 ----------------------
    decode_start = time.time()  # 开始计时

    total_bytes = 0  # 累计输出的字节数
    video_count = 0  # 成功保存的视频数量
    failed_count = 0  # 失败的数量

    # 遍历 DataFrame 的每一行
    for idx, row in df.iterrows():
        # 获取当前行的视频数据
        video_bytes = row[col_name]

        # 检查数据类型：必须是 bytes 且非空
        if isinstance(video_bytes, bytes) and len(video_bytes) > 0:
            # 确定输出文件名
            if name_col and name_col in row:
                # 如果有文件名列，使用原始文件名
                file_name = str(row[name_col])
            else:
                # 否则使用索引生成文件名（6位数字，便于排序）
                file_name = f"video_{idx:06d}.mp4"

            # 确保文件扩展名是视频格式
            # 如果已有其他扩展名则保留，否则添加 .mp4
            if not file_name.lower().endswith(('.mp4', '.avi', '.mov', '.mkv', '.webm')):
                file_name = file_name + '.mp4'

            # 构建完整的输出路径
            output_path = os.path.join(output_dir, file_name)

            # 处理文件名冲突：如果文件已存在，添加 _1, _2 等后缀
            counter = 1
            original_path = output_path
            while os.path.exists(output_path):
                name, ext = os.path.splitext(original_path)
                output_path = f"{name}_{counter}{ext}"
                counter += 1

            # 写入文件
            try:
                with open(output_path, 'wb') as f:
                    f.write(video_bytes)

                # 更新统计信息
                total_bytes += len(video_bytes)
                video_count += 1

                # 每处理 50 个视频打印一次进度
                if (idx + 1) % 50 == 0:
                    print(f"  已处理: {idx + 1}/{len(df)} 个视频")

            except Exception as e:
                # 捕获写入异常（磁盘满、权限不足等）
                print(f"  错误: 无法保存视频 {file_name}: {e}")
                failed_count += 1

        else:
            # 数据无效的情况
            if isinstance(video_bytes, bytes) and len(video_bytes) == 0:
                # 空的 bytes 数据
                print(f"  警告: 第{idx}行视频数据为空，已跳过")
            else:
                # 数据类型不是 bytes（可能是字符串、None 等）
                print(f"  警告: 第{idx}行数据类型是{type(video_bytes)}，不是bytes")
            failed_count += 1

    # 计算解码耗时
    decode_time = time.time() - decode_start

    # ---------------------- 计算统计信息 ----------------------
    output_size_mb = total_bytes / 1024 / 1024  # 转换为 MB
    avg_video_size = total_bytes / video_count / 1024 if video_count > 0 else 0  # 平均每个视频的 KB 数

    # 构建统计字典
    stats = {
        'file': os.path.basename(parquet_path),
        'videos': video_count,
        'failed': failed_count,
        'size_mb': output_size_mb,
        'avg_kb': avg_video_size,
        'decode_time': decode_time,
        'read_time': read_time,
        'output_dir': output_dir
    }

    # 打印本文件的处理结果
    print(f"\n文件处理完成:")
    print(f"  成功: {video_count} 个视频")
    print(f"  失败: {failed_count} 个")
    print(f"  解码耗时: {decode_time:.2f}秒")
    print(f"  输出大小: {output_size_mb:.2f} MB")

    return stats


def main():
    """
    ========================================================================
    主函数：批量处理所有 parquet 文件
    ========================================================================
    
    功能说明：
        1. 检测输入路径是单个文件还是文件夹
        2. 获取所有需要处理的 parquet 文件列表
        3. 逐个调用 decode_parquet_videos() 处理每个文件
        4. 汇总所有文件的统计信息并打印总体报告
    
    执行流程：
        步骤1：创建输出目录
        步骤2：收集 parquet 文件列表
        步骤3：循环处理每个文件
        步骤4：打印总体统计和各文件详细统计
    
    输入：
        无（从全局变量 input_path 和 output_dir 读取配置）
    
    输出：
        控制台打印处理进度和统计信息
        所有视频文件保存到 output_dir 目录
    
    支持的输入形式：
        - 单个文件：input_path 指向具体的 .parquet 文件
        - 文件夹：input_path 指向包含多个 .parquet 文件的目录
    
    注意事项：
        - 所有文件的视频都保存到同一个输出目录
        - 文件按字母顺序处理（glob 后排序）
        - 某个文件处理失败不会影响其他文件
    ========================================================================
    """

    # 创建输出目录（如果不存在）
    os.makedirs(output_dir, exist_ok=True)

    # 记录总开始时间
    start_total = time.time()

    # ---------------------- 获取所有 parquet 文件 ----------------------
    if os.path.isfile(input_path):
        # 情况1：输入是单个文件
        parquet_files = [input_path]

    elif os.path.isdir(input_path):
        # 情况2：输入是文件夹，查找所有 parquet 文件
        # 支持 .parquet 和 .parq 两种扩展名
        parquet_files = glob.glob(os.path.join(input_path, "*.parquet"))
        parquet_files.extend(glob.glob(os.path.join(input_path, "*.parq")))
        parquet_files.sort()  # 排序以保证处理顺序一致（便于断点续传和调试）

    else:
        # 情况3：路径不存在
        print(f"错误: 路径不存在 - {input_path}")
        return

    # 检查是否找到文件
    if not parquet_files:
        print(f"错误: 在 {input_path} 中没有找到parquet文件")
        return

    print(f"找到 {len(parquet_files)} 个parquet文件")
    print(f"输出目录: {os.path.abspath(output_dir)}")

    # ---------------------- 处理每个文件 ----------------------
    all_stats = []  # 存储所有文件的统计信息
    total_videos = 0  # 累计视频总数
    total_size = 0  # 累计输出大小（MB）
    total_decode_time = 0  # 累计解码耗时（秒）

    # 遍历所有 parquet 文件
    for i, parquet_file in enumerate(parquet_files, 1):
        print(f"\n[{i}/{len(parquet_files)}] 处理文件: {os.path.basename(parquet_file)}")

        # 调用解码函数处理单个文件
        stats = decode_parquet_videos(parquet_file, output_dir)

        # 如果处理成功，累加统计信息
        if stats:
            all_stats.append(stats)
            total_videos += stats['videos']
            total_size += stats['size_mb']
            total_decode_time += stats['decode_time']

    # 计算总耗时
    total_time = time.time() - start_total

    # ---------------------- 打印总体统计 ----------------------
    print("\n" + "=" * 60)
    print("所有文件处理完成!")
    print("=" * 60)
    print(f"处理文件数: {len(parquet_files)}")
    print(f"成功处理: {len(all_stats)} 个文件")
    print(f"总视频数: {total_videos}")
    print(f"总输出大小: {total_size:.2f} MB")
    print(f"总解码耗时: {total_decode_time:.2f}秒")
    print(f"总耗时: {total_time:.2f}秒")
    print(f"输出目录: {os.path.abspath(output_dir)}")

    # ---------------------- 打印各文件详细统计 ----------------------
    # 只有当处理了多个文件时才显示详细统计
    if len(all_stats) > 1:
        print("\n各文件详细统计:")
        print("-" * 60)
        for stats in all_stats:
            print(f"{stats['file']}:")
            print(f"  视频数: {stats['videos']}, 大小: {stats['size_mb']:.2f}MB, "
                  f"耗时: {stats['decode_time']:.2f}秒")

    print("=" * 60)


# ============================================================================
# 程序入口
# ============================================================================

if __name__ == "__main__":
    main()
