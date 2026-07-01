"""
运行目录管理模块

功能：
- 创建带时间戳的输出目录
- 确保重复运行不会覆盖结果
- 为每个运行生成元数据文件

使用场景：
- 实验运行时创建结果存储目录
- 保存模型输出、评测指标和其他实验相关文件
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any
import cv2
from PIL import Image
import numpy as np
import logging
import os
import warnings

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def make_run_dir(root: Path | str, experiment_tag: str) -> Path:
    """创建带时间戳的运行目录

    为每次实验运行创建一个唯一的目录，包含时间戳，确保不会覆盖之前的结果
    同时生成一个元数据文件，记录实验标签和目录路径

    Args:
        root: 根目录路径
        experiment_tag: 实验标签，用于标识实验类型

    Returns:
        Path: 创建的运行目录路径
    """
    # 转换为 Path 对象
    root = Path(root)

    # 生成当前时间戳，格式为：年-月-日_时-分-秒
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 构建运行目录路径：root/runs/experiment_tag_timestamp
    run = root / experiment_tag / ts

    # 创建目录，包括所有父目录
    run.mkdir(parents=True, exist_ok=True)

    # 创建元数据文件，记录实验信息
    (run / "meta.json").write_text(
        json.dumps({"experiment": experiment_tag, "path": str(run.resolve())}, indent=2),
        encoding="utf-8",
    )

    return run


def save_run_summary(run_dir: Path, payload: dict[str, Any]) -> None:
    """将实验运行摘要保存为JSON文件。

    参数:
        run_dir: 实验输出目录路径，summary.json将保存在此目录下
        payload: 要保存的摘要数据字典，可以是任意结构的可序列化数据
    """
    # 构建summary.json文件的完整路径
    p = run_dir / "summary.json"

    # 将数据序列化为格式化的JSON字符串并写入文件
    # ensure_ascii=False: 允许非ASCII字符（如中文）正常显示
    # indent=2: 使用2空格缩进，提高可读性
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def compute_metrics(
        y_true: List[str],
        y_pred: List[Optional[str]],
        label_names: List[str],
) -> Dict[str, Any]:
    """计算分类评估指标

    未知预测（None）被映射到一个特殊字符串，以便使用sklearn计算指标

    Args:
        y_true: 真实标签列表
        y_pred: 预测标签列表，可能包含None值
        label_names: 所有可能的标签名称列表

    Returns:
        Dict[str, Any]: 包含准确率、混淆矩阵、分类报告等指标的字典
    """
    # 处理未知预测：将None值映射为特殊标记字符串
    # 这样可以在sklearn的指标计算中统一处理无法识别的预测结果
    unknown_label = "__unknown__"
    y_true_processed = y_true
    y_pred_processed = [(p if p is not None else unknown_label) for p in y_pred]
    all_labels = list(label_names) + [unknown_label]

    # 计算评估指标
    # 1. 计算整体准确率：正确预测的样本数占总样本数的比例
    accuracy = accuracy_score(y_true_processed, y_pred_processed)

    # 2. 计算混淆矩阵：展示每个类别的真实值与预测值的对应关系
    # 使用labels参数确保矩阵包含所有可能的标签（包括未知标签）
    confusion_mat = confusion_matrix(y_true_processed, y_pred_processed, labels=all_labels)

    # 3. 生成分类报告：包含每个类别的精确率、召回率、F1分数和支持度
    # output_dict=True：返回字典格式而非字符串，便于后续处理和JSON序列化
    # zero_division=0：当分母为零时（某类别无样本），指标值设为0而非报错
    class_report = classification_report(
        y_true_processed, y_pred_processed, labels=all_labels, output_dict=True, zero_division=0
    )

    # 统计未知预测的数量：记录模型无法识别的样本数
    # 这有助于评估模型的覆盖能力和鲁棒性
    unknown_count = int(sum(1 for p in y_pred if p is None))

    # 返回包含所有评估指标的字典
    # 所有值都转换为JSON可序列化的类型（float、list、dict等）
    return {
        "accuracy": float(accuracy),  # 整体准确率
        "confusion_matrix": confusion_mat.tolist(),  # 混淆矩阵（转换为列表格式）
        "confusion_labels": all_labels,  # 混淆矩阵对应的标签顺序
        "classification_report": class_report,  # 详细的分类报告（按类别的指标）
        "n_unknown_pred": unknown_count,  # 未知预测的数量
    }


# 全局缓存：存储转录文本数据，避免重复加载
_transcription_cache: Optional[Dict[str, str]] = None


def load_transcriptions(transcription_file: str | Path | None = None) -> Dict[str, str]:
    """加载所有转录文本到内存缓存

    首次调用时读取整个 JSONL 文件并构建字典索引，后续调用直接返回缓存
    查找时间复杂度从 O(n) 降低到 O(1)

    Args:
        transcription_file: 转录文件路径，默认为 data/transcriptions.jsonl

    Returns:
        Dict[str, str]: 以视频ID为键、转录文本为值的字典
    """
    global _transcription_cache

    # 如果缓存已存在，直接返回
    if _transcription_cache is not None:
        return _transcription_cache

    # 确定文件路径
    if transcription_file is None:
        project_root = Path(__file__).parent.parent.parent
        transcription_file = project_root / "data" / "transcriptions.jsonl"

    transcription_file = Path(transcription_file)

    if not transcription_file.exists():
        raise FileNotFoundError(f"转录文件不存在: {transcription_file}")

    # 一次性加载所有数据到字典
    cache = {}
    with open(transcription_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                vid = data.get("vid")
                transcription = data.get("transcription")
                if vid is not None and transcription is not None:
                    cache[vid] = transcription
            except json.JSONDecodeError:
                # 跳过无效的 JSON 行
                continue

    # 存入全局缓存
    _transcription_cache = cache

    return cache


def get_transcription(vid: str, transcription_file: str | Path | None = None) -> str | None:
    """根据视频ID快速获取转录文本（使用缓存）

    首次调用时会加载整个文件到内存，后续查找速度极快（O(1)）

    Args:
        vid: 视频 ID
        transcription_file: 转录文件路径，默认为 data/transcriptions.jsonl

    Returns:
        str | None: 转录文本，如果未找到则返回 None
    """
    cache = load_transcriptions(transcription_file)
    return cache.get(vid)


def clear_transcription_cache() -> None:
    """清除转录文本缓存

    如果需要重新加载数据（例如文件已更新），可以调用此函数清除缓存
    """
    global _transcription_cache
    _transcription_cache = None


def configure_quiet_video_decoding() -> None:
    """配置静默视频解码环境

    该函数会：
    1. 过滤掉不影响功能的警告信息
    2. 降低 FFmpeg 相关的日志级别
    3. 优化线程配置以减少资源竞争
    4. 降低第三方库的日志噪声

    调用时机：
    - 在导入模型或处理视频前调用一次
    - 建议在实验开始时调用
    """
    # 过滤 transformers / torchvision 的弃用与 torchcodec 提示（不影响功能）
    # 这些警告通常是关于API弃用的提示，不会影响视频处理的功能
    warnings.filterwarnings("ignore", message=".*torchcodec.*", category=UserWarning)
    warnings.filterwarnings("ignore", message=".*torchvision.*deprecated.*", category=UserWarning)
    warnings.filterwarnings("ignore", message=".*video decoding is deprecated.*", category=UserWarning)

    # 降低 libav / ffmpeg 相关日志级别（若已加载 PyAV）
    # PyAV 是 FFmpeg 的 Python 绑定，用于视频解码
    try:
        import av
        # 将日志级别设置为 ERROR，只显示错误信息
        av.logging.set_level(av.logging.ERROR)
    except Exception:
        # 如果 PyAV 未安装或导入失败，忽略此步骤
        pass

    # 部分环境下可减少底层线程争抢（可按需由用户在 shell 中覆盖）
    # 设置 OMP_NUM_THREADS 为 1 可以减少 OpenMP 线程的竞争
    # 这在容器环境中特别有用，因为容器通常有资源限制
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    # 降低第三方 logger 噪声
    # 这些库在处理视频时可能会产生大量日志信息
    # 将它们的日志级别设置为 ERROR，只显示错误信息
    for name in ("libav", "libavcodec", "PIL", "transformers.video_utils"):
        logging.getLogger(name).setLevel(logging.ERROR)


def extract_frames_from_local(video_path, num_frames):
    """从本地视频文件抽帧"""
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)

    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(frame_rgb))

    cap.release()
    return frames


if __name__ == '__main__':
    # from src.utils.utils import get_transcription, load_transcriptions, clear_transcription_cache

    # 方式1：直接查找（推荐，最简单）
    # transcription = get_transcription("00000899")
    # print(transcription)  # "优优独播剧场——YoYo Television Series Exclusive"
    # all_data = load_transcriptions()
    # for vid in ["00000005", "00000006", "00000010"]:
    #     print(f"{vid}: {all_data[vid]}")
    frames = extract_frames_from_local(
        "D:/Users/Tom/Documents/MyDocuments/Project/Python/MulEmoRecognition/Demo/data/eMotions_balanced_video/00000005.mp4",
        num_frames=16)
    print(f"✅ 抽取了 {len(frames)} 帧")
