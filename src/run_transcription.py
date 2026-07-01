#!/usr/bin/env python3
"""
批量转写视频音频脚本

使用Whisper模型转写指定目录下的所有视频文件，并将结果保存为JSONL文件。
"""

import argparse
from pathlib import Path
from src.tools.whisper_transcribe import batch_transcribe_videos
from src.utils import load_yaml_config


def main():
    """主函数"""
    config = load_yaml_config("../configs/base_config.yaml")
    parser = argparse.ArgumentParser(description='批量转写视频音频')
    parser.add_argument('--video-dir', type=str, default=config["video_dir"],
                        help='视频文件目录路径')
    parser.add_argument('--output-jsonl', type=str, default="../data/transcriptions.jsonl",
                        help='输出JSONL文件路径')
    parser.add_argument('--model-path', type=str, default=config["model_whisper"],
                        help='Whisper模型路径')
    parser.add_argument('--max-duration', type=int, default=None,
                        help='最大音频处理时长（秒），None表示处理完整音频')
    parser.add_argument('--max-tokens', type=int, default=448,
                        help='最大生成token数')
    parser.add_argument('--ffmpeg-path', type=str, default=None,
                        help='FFmpeg可执行文件路径')
    parser.add_argument('--enable-voice-detection', type=bool, default=True,
                        help='是否启用人声检测，默认True')
    parser.add_argument('--voice-detection-threshold', type=float, default=0.1,
                        help='人声检测阈值，默认0.1（10%%的帧活跃则认为是人声）')

    args = parser.parse_args()

    print(f"开始批量转写视频音频...")
    print(f"视频目录: {args.video_dir}")
    print(f"模型路径: {args.model_path}")
    print(f"输出文件: {args.output_jsonl}")
    print(f"启用人声检测: {args.enable_voice_detection}")

    try:
        batch_transcribe_videos(
            video_dir=args.video_dir,
            output_jsonl=args.output_jsonl,
            model_name_or_path=args.model_path,
            max_audio_duration=args.max_duration,
            max_generate_tokens=args.max_tokens,
            ffmpeg_path=args.ffmpeg_path,
            enable_voice_detection=args.enable_voice_detection,
            voice_detection_threshold=args.voice_detection_threshold,
        )
        print("转写任务完成！")
    except Exception as e:
        print(f"转写过程中发生错误: {str(e)}")


if __name__ == '__main__':
    main()
