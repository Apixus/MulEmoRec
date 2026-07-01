"""
Qwen3-ASR-1.7B 批量音频转写脚本
- 自动跳过已处理文件，支持断点续跑
- 每处理一个文件立即写入 JSON，防止中途崩溃丢失结果
- 输出: ./asr_results.json  {video_id: {"text": "...", "error": null}, ...}

Usage:
    python src/asr_batch.py
    python src/asr_batch.py --audio_dir ./audios --output ./asr_results.json
"""

import os
import json
import glob
import argparse
import traceback
from pathlib import Path

import torch
import librosa
from tqdm import tqdm
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq, pipeline

MODEL_ID = "Qwen/Qwen3-ASR-1.7B"
CACHE_DIR = "./models"
SAMPLE_RATE = 16000


def load_pipeline(cache_dir: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    print(f"  设备: {device}  精度: {dtype}")
    pipe = pipeline(
        task="automatic-speech-recognition",
        model=MODEL_ID,
        torch_dtype=dtype,
        device=device,
        model_kwargs={
            "cache_dir": cache_dir,
            "attn_implementation": "flash_attention_2"
            if torch.cuda.is_available() else "eager",
        },
        generate_kwargs={"language": "zh", "task": "transcribe"},
    )
    return pipe


def load_results(path: str) -> dict:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_results(results: dict, path: str):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)  # 原子写入，防止写一半时崩溃损坏文件


def transcribe(pipe, audio_path: str) -> str:
    waveform, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
    result = pipe(
        {"sampling_rate": SAMPLE_RATE, "raw": waveform},
        return_timestamps=False,
    )
    return result["text"].strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio_dir", default="./emotions/audios")
    parser.add_argument("--output", default="./asr_results.json")
    parser.add_argument("--cache_dir", default=CACHE_DIR)
    parser.add_argument("--ext", default="mp3",
                        help="音频扩展名，默认 mp3")
    args = parser.parse_args()

    # ====== 加载已有结果 ======
    results = load_results(args.output)
    done = {vid for vid, v in results.items() if v.get("error") is None}

    # ====== 收集待处理文件 ======
    audio_files = sorted(glob.glob(
        os.path.join(args.audio_dir, f"*.{args.ext}")
    ))
    remaining = [f for f in audio_files
                 if Path(f).stem not in done]

    print(f"共 {len(audio_files)} 个文件，已完成 {len(done)}，待处理 {len(remaining)}")

    if not remaining:
        print("全部已处理，无需重跑。")
        return

    # ====== 加载模型 ======
    print(f"\n加载模型 {MODEL_ID} ...")
    pipe = load_pipeline(args.cache_dir)
    print("模型加载完成\n")

    # ====== 批量转写 ======
    errors = 0
    for audio_path in tqdm(remaining, desc="ASR"):
        vid = Path(audio_path).stem
        try:
            text = transcribe(pipe, audio_path)
            results[vid] = {"text": text, "error": None}
        except Exception:
            err_msg = traceback.format_exc().strip().splitlines()[-1]
            results[vid] = {"text": "", "error": err_msg}
            errors += 1
            tqdm.write(f"  [错误] {vid}: {err_msg}")

        save_results(results, args.output)  # 实时持久化

    print(f"\n完成。成功 {len(remaining) - errors} / {len(remaining)}，"
          f"失败 {errors}。结果已保存至 {args.output}")


if __name__ == "__main__":
    main()
