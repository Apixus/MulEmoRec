from dataclasses import dataclass


@dataclass(frozen=True)
class Video:
    """视频标注数据

    Attributes:
        video_id: 视频唯一标识符
        video_path: 视频文件的绝对路径
        label: 情感标签
        subset: 数据集子集 (training/validation/test)
    """
    video_id: str
    video_path: str
    label: str
    subset: str
