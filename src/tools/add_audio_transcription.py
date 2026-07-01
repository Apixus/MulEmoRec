"""
为 predictions.csv 添加音频转录文本列

从 model_outputs.jsonl 读取正确的 audio_transcription，
追加到 predictions.csv 中。

【使用场景】
当 predictions.csv 中缺少或错误 audio_transcription 列时，
使用本脚本从正确的 model_outputs.jsonl 中提取并补充。

【输入文件】
- predictions.csv: 包含 video_id, true_label, pred_label 三列
- model_outputs.jsonl: 包含每条样本的完整信息（含 audio_transcription）

【输出文件】
- predictions.csv: 在原基础上增加 audio_transcription 列

【使用示例】
python src/tools/add_audio_transcription.py '.\outputs\Exp6_Fine-tuned-Eval(Video + Audio)\20260516_093308\'
"""

import sys
import csv
import json
from pathlib import Path


def add_audio_transcription(predictions_path: Path, jsonl_path: Path) -> None:
    """从 model_outputs.jsonl 提取音频转录并追加到 predictions.csv

    Args:
        predictions_path: predictions.csv 文件路径
        jsonl_path: model_outputs.jsonl 文件路径
    """
    if not predictions_path.exists():
        raise FileNotFoundError(f"predictions.csv 不存在: {predictions_path}")
    if not jsonl_path.exists():
        raise FileNotFoundError(f"model_outputs.jsonl 不存在: {jsonl_path}")

    jsonl_records = {}
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            jsonl_records[record["video_id"]] = record.get("audio_transcription", "")

    temp_path = predictions_path.with_suffix(".csv.tmp")
    with predictions_path.open("r", encoding="utf-8") as inf, \
         temp_path.open("w", newline="", encoding="utf-8") as outf:

        reader = csv.reader(inf)
        writer = csv.writer(outf)

        header = next(reader)
        if "audio_transcription" in header:
            print("predictions.csv 已包含 audio_transcription 列，无需补充。")
            return

        new_header = header + ["audio_transcription"]
        writer.writerow(new_header)

        for row in reader:
            if len(row) >= 1:
                video_id = row[0]
                audio_text = jsonl_records.get(video_id, "")
                writer.writerow(row + [audio_text])

    temp_path.replace(predictions_path)
    print(f"✓ 已添加 audio_transcription 列到: {predictions_path}")


def main():
    """主入口"""
    if len(sys.argv) < 2:
        print("用法: python add_audio_transcription.py <实验结果目录>")
        print("示例: python add_audio_transcription.py '.\\outputs\\Exp6_Fine-tuned-Eval(Video + Audio)\\20260516_093308\\'")
        sys.exit(1)

    run_dir = Path(sys.argv[1])
    predictions_path = run_dir / "predictions.csv"
    jsonl_path = run_dir / "model_outputs.jsonl"

    try:
        add_audio_transcription(predictions_path, jsonl_path)
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
