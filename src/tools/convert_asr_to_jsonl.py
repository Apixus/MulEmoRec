"""
将 asr_results.json 转换为 transcriptions.jsonl 格式

asr_results.json 格式:
{
  "00000001": {
    "text": "转录文本",
    "error": null
  },
  ...
}

transcriptions.jsonl 格式:
{"vid": "00000001", "transcription": "转录文本"}
{"vid": "00000002", "transcription": ""}
...
"""

import json
from pathlib import Path


def convert_asr_to_jsonl(input_file: str, output_file: str):
    """
    将 ASR 结果的 JSON 文件转换为 JSONL 格式

    Args:
        input_file: 输入的 JSON 文件路径 (asr_results.json)
        output_file: 输出的 JSONL 文件路径 (transcriptions.jsonl)
    """
    input_path = Path(input_file)
    output_path = Path(output_file)

    # 检查输入文件是否存在
    if not input_path.exists():
        raise FileNotFoundError(f"输入文件不存在: {input_file}")

    print(f"读取文件: {input_file}")

    # 读取 JSON 文件
    with open(input_path, 'r', encoding='utf-8') as f:
        asr_data = json.load(f)

    print(f"共找到 {len(asr_data)} 条转录记录")

    # 转换为 JSONL 格式并写入
    count = 0

    with open(output_path, 'w', encoding='utf-8') as f:
        for vid in sorted(asr_data.keys()):  # 按视频ID排序
            data = asr_data[vid]

            # 获取转录文本，如果为 None 则设为空字符串
            text = data.get('text') or ''

            # 写入简洁的 JSONL 格式
            record = {
                "vid": vid,
                "transcription": text
            }
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
            count += 1

    print(f"\n转换完成!")
    print(f"总共转换: {count} 条记录")
    print(f"输出文件: {output_file}")


if __name__ == '__main__':
    # 设置文件路径
    project_root = Path(__file__).parent.parent
    input_file = project_root / "data" / "asr_results.json"
    output_file = project_root / "data" / "transcriptions.jsonl"

    # 执行转换
    convert_asr_to_jsonl(str(input_file), str(output_file))
