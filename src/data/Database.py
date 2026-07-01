"""
情感数据集模块

加载 eMotions 风格的 JSON 标注文件,提供训练/验证数据的访问接口。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterator

from src.data.Video import Video


class Database:
    """情感数据集数据库

    管理视频标注数据,支持按子集过滤和路径解析。
    """

    def __init__(self, args: argparse.Namespace):
        """初始化数据库

        Args:
            labels_json: 标签 JSON 文件路径
            video_dir: 视频文件目录
        """
        self.args = args
        self.video_dir = Path(self.args.video_dir)
        self.label_names, self.database = self._load_label_json(self.args.labels_json)

    def _resolve_video_path(self, vid: str) -> Path:
        """解析视频文件路径

        Args:
            vid: 视频 ID

        Returns:
            视频文件的完整路径
        """
        name = vid if vid.endswith(".mp4") else f"{vid}.mp4"
        return self.video_dir / name

    def _load_label_json(self, path: str | Path) -> tuple[list[str], dict]:
        """从 JSON 文件加载标签数据库

        Args:
            path: JSON 标注文件路径

        Returns:
            (标签列表, 数据库字典)
        """
        with Path(path).open("r", encoding="utf-8") as f:
            root = json.load(f)
        return root["labels"], root["database"]

    def _create_video(self, vid: str, meta: dict) -> Video:
        """创建视频标注对象

        Args:
            vid: 视频 ID
            meta: 标注元数据

        Returns:
            视频标注对象
        """
        video_path = self._resolve_video_path(vid)
        return Video(
            video_id=str(vid),
            video_path=str(video_path.resolve()),
            label=meta["annotations"]["label"],
            subset=str(meta.get("subset", "unknown")),
        )

    def _iter_split(self, subset: str) -> Iterator[Video]:
        """迭代指定子集的标注

        Args:
            subset: 子集名称 (如 "training")

        Yields:
            视频标注
        """
        for vid, meta in self.database.items():
            if meta.get("subset") == subset:
                yield self._create_video(vid, meta)

    def list_train(self) -> list[Video]:
        """获取训练集标注列表"""
        return list(self._iter_split("training"))

    def list_validation(self) -> list[Video]:
        """获取验证集标注列表 (非 training 的所有样本)"""
        return [
            self._create_video(vid, meta)
            for vid, meta in self.database.items()
            if meta.get("subset") != "training"
        ]
