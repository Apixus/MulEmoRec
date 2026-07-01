"""基于Whisper的视频音频转写模块。

本模块提供从视频文件中提取音频并转写为文本的功能：
- 使用OpenAI Whisper模型进行语音识别
- 自动处理音频提取、重采样和归一化
- 支持GPU加速推理
- 使用临时文件策略降低内存占用
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional
import glob

import numpy as np
import torch
from transformers import WhisperProcessor, WhisperForConditionalGeneration


def _get_ffmpeg_path() -> str:
    """获取FFmpeg可执行文件路径
    
    优先使用imageio_ffmpeg提供的FFmpeg，如果不可用则回退到系统PATH中的ffmpeg
    
    返回:
        FFmpeg可执行文件的完整路径
        
    异常:
        RuntimeError: 当找不到可用的FFmpeg时抛出
    """
    # 尝试使用imageio_ffmpeg（跨平台兼容性好）
    try:
        import imageio_ffmpeg
        ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
        if os.path.exists(ffmpeg_path):
            return ffmpeg_path
    except (ImportError, Exception):
        pass

    # 回退到系统PATH中的ffmpeg
    return 'ffmpeg'


def _detect_voice_activity(
        video_path: str | Path,
        ffmpeg_path: str,
        energy_threshold: float = 0.01,
        speech_ratio_threshold: float = 0.1,
        sample_duration: Optional[int] = None,
) -> bool:
    """
    检测视频中是否有人声。

    使用能量阈值法检测语音活动：
    1. 从视频中提取音频样本
    2. 计算音频能量
    3. 统计能量超过阈值的帧比例
    4. 如果超过阈值的帧比例大于设定值，则认为有人声

    参数:
        video_path: 视频文件路径
        ffmpeg_path: FFmpeg可执行文件路径
        energy_threshold: 能量阈值，默认0.01。高于此值的帧被认为是"活跃"的
        speech_ratio_threshold: 语音比例阈值，默认0.1。如果超过10%的帧是活跃的，则认为有人声
        sample_duration: 采样时长（秒），默认None（采样前30秒）

    返回:
        True表示检测到人声，False表示没有人声
    """
    video_path = Path(video_path)
    if not video_path.exists():
        return False

    tmp_wav_path = None
    try:
        # 创建临时文件用于保存提取的音频
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_wav:
            tmp_wav_path = tmp_wav.name

        # 使用FFmpeg命令行工具提取音频
        cmd = [
            ffmpeg_path, '-i', str(video_path),
            '-vn', '-ac', '1', '-ar', '16000',
            '-codec:a', 'pcm_s16le',
        ]

        # 限制采样时长（默认采样前30秒）
        if sample_duration is not None:
            cmd.extend(['-t', str(sample_duration)])

        cmd.extend(['-y', tmp_wav_path])

        # 执行FFmpeg命令
        run_kwargs = {'capture_output': True, 'text': True}
        if os.name == 'nt':
            run_kwargs['creationflags'] = subprocess.CREATE_NO_WINDOW

        result = subprocess.run(cmd, **run_kwargs)
        if result.returncode != 0:
            return False

        # 检查临时音频文件是否成功创建
        if not os.path.exists(tmp_wav_path) or os.path.getsize(tmp_wav_path) == 0:
            return False

        # 读取音频数据
        import soundfile as sf
        audio_data, sample_rate = sf.read(tmp_wav_path)

        # 如果采样率不是16kHz，则进行重采样
        if sample_rate != 16000:
            import resampy
            audio_data = resampy.resample(audio_data, sample_rate, 16000)

        # 转换为float32
        audio_data = audio_data.astype(np.float32)

        # 计算音频能量
        # 将音频分成多帧，计算每帧的均方根能量
        frame_length = int(0.025 * 16000)  # 25ms帧长
        hop_length = int(0.010 * 16000)  # 10ms帧移

        num_frames = max(1, (len(audio_data) - frame_length) // hop_length + 1)
        active_frames = 0

        for i in range(num_frames):
            start = i * hop_length
            end = start + frame_length
            if end > len(audio_data):
                break
            frame = audio_data[start:end]
            # 计算均方根能量
            rms = np.sqrt(np.mean(frame ** 2))
            if rms > energy_threshold:
                active_frames += 1

        # 计算活跃帧比例
        speech_ratio = active_frames / num_frames if num_frames > 0 else 0

        return speech_ratio >= speech_ratio_threshold

    except Exception:
        return False
    finally:
        # 清理临时文件
        if tmp_wav_path and os.path.exists(tmp_wav_path):
            try:
                os.unlink(tmp_wav_path)
            except Exception:
                pass


class WhisperTranscriber:
    """使用Whisper模型对视频文件中的音频进行转写。
    
    该类封装了完整的音频转写流程：
    1. 从视频中提取音频（使用FFmpeg）
    2. 预处理音频（重采样、归一化、截断）
    3. 使用Whisper模型进行语音识别
    4. 返回转写文本
    """

    def __init__(
            self,
            model_name_or_path: str,
            max_audio_duration: Optional[int] = None,
            max_generate_tokens: int = 448,
            ffmpeg_path: Optional[str] = None,
            enable_voice_detection: bool = True,
            voice_detection_threshold: float = 0.1,
    ):
        """
        初始化Whisper转写器。

        参数:
            model_name_or_path: Whisper模型名称或本地路径，默认为配置中指定的模型
            max_audio_duration: 最大音频处理时长（秒），None表示不限制（处理完整音频）
            max_generate_tokens: 最大生成token数，默认448个（支持更长文本）
            ffmpeg_path: FFmpeg可执行文件路径，如为None则自动检测
            enable_voice_detection: 是否启用人声检测，默认True
            voice_detection_threshold: 人声检测阈值，默认0.1（10%的帧活跃则认为是人声）
        """
        # 加载Whisper处理器（用于音频特征提取和文本解码）
        self.processor = WhisperProcessor.from_pretrained(model_name_or_path)
        # 加载Whisper条件生成模型
        self.model = WhisperForConditionalGeneration.from_pretrained(model_name_or_path)
        # 自动检测设备：优先使用GPU
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # 将模型移动到指定设备
        self.model.to(self.device)

        # 可配置的处理参数
        self.max_audio_duration = max_audio_duration  # None表示不限制
        self.max_generate_tokens = max_generate_tokens

        # 人声检测参数
        self.enable_voice_detection = enable_voice_detection
        self.voice_detection_threshold = voice_detection_threshold

        # 配置FFmpeg路径
        self.ffmpeg_path = ffmpeg_path or _get_ffmpeg_path()
        # 验证FFmpeg是否可用
        self._verify_ffmpeg()

    def _verify_ffmpeg(self):
        """验证FFmpeg是否可用"""
        try:
            result = subprocess.run(
                [self.ffmpeg_path, '-version'],
                capture_output=True,
                text=True,
                timeout=5,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
            )
            if result.returncode != 0:
                raise RuntimeError(f"FFmpeg执行失败: {result.stderr[:200]}")
        except FileNotFoundError:
            raise RuntimeError(
                f"找不到FFmpeg可执行文件: '{self.ffmpeg_path}'\n\n"
                f"解决方法:\n"
                f"  1. 安装imageio-ffmpeg: pip install imageio-ffmpeg\n"
                f"  2. 或者手动安装FFmpeg并添加到系统PATH\n"
                f"  3. 或者在创建WhisperTranscriber时指定ffmpeg_path参数"
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError("FFmpeg验证超时，请检查FFmpeg安装是否正常")

    def transcribe_video(self, video_path: str | Path) -> str:
        """
        从视频文件中提取音频并转写为文本。

        处理流程：
        1. 使用FFmpeg从视频中提取音频到临时WAV文件
        2. 读取音频数据并进行预处理（重采样、归一化、截断）
        3. 使用Whisper模型进行推理
        4. 清理临时文件和内存

        参数:
            video_path: 视频文件路径

        返回:
            转写后的文本字符串，若失败则返回空字符串

        异常:
            内部捕获所有异常并记录，返回空字符串表示失败
        """
        video_path = Path(video_path)
        # 检查视频文件是否存在
        if not video_path.exists():
            return ""

        # 人声检测：如果没有检测到人声，直接返回空字符串
        if self.enable_voice_detection:
            has_voice = _detect_voice_activity(
                video_path=video_path,
                ffmpeg_path=self.ffmpeg_path,
                speech_ratio_threshold=self.voice_detection_threshold,
            )
            if not has_voice:
                return ""

        tmp_wav_path = None
        try:
            # 创建临时文件用于保存提取的音频（避免内存溢出）
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_wav:
                tmp_wav_path = tmp_wav.name

            # 使用FFmpeg命令行工具提取音频
            cmd = [
                self.ffmpeg_path, '-i', str(video_path),  # 输入视频文件
                '-vn',  # 不处理视频流，只提取音频
                '-ac', '1', '-ar', '16000',  # 转换为单声道，采样率16kHz（Whisper要求）
                '-codec:a', 'pcm_s16le',  # 确保音频编码正确
            ]

            # 如果设置了时长限制，才添加-t参数
            if self.max_audio_duration is not None:
                cmd.extend(['-t', str(self.max_audio_duration)])

            cmd.extend(['-y', tmp_wav_path])  # 输出到临时文件，覆盖已存在的文件

            # 执行FFmpeg命令，隐藏输出窗口（Windows）并检查执行结果
            run_kwargs = {
                'capture_output': True,
                'text': True,
            }
            # Windows下隐藏控制台窗口
            if os.name == 'nt':
                run_kwargs['creationflags'] = subprocess.CREATE_NO_WINDOW

            result = subprocess.run(cmd, **run_kwargs)
            if result.returncode != 0:
                # FFmpeg执行失败，记录详细错误信息
                raise RuntimeError(
                    f"FFmpeg提取音频失败 (exit code {result.returncode}): "
                    f"{result.stderr[:500]}"  # 限制错误信息长度
                )

            # 检查临时音频文件是否成功创建且不为空
            if not os.path.exists(tmp_wav_path) or os.path.getsize(tmp_wav_path) == 0:
                return ""

            # 使用soundfile库读取音频数据
            import soundfile as sf
            audio_data, sample_rate = sf.read(tmp_wav_path)

            # 如果采样率不是16kHz，则进行重采样
            if sample_rate != 16000:
                import resampy
                audio_data = resampy.resample(audio_data, sample_rate, 16000)

            # 如果设置了时长限制，则截断音频
            if self.max_audio_duration is not None:
                max_audio_length = self.max_audio_duration * 16000
                if len(audio_data) > max_audio_length:
                    audio_data = audio_data[:max_audio_length]

            # 将音频数据转换为float32类型（Whisper模型要求）
            audio_data = audio_data.astype(np.float32)
            # 归一化音频：缩放到[-1, 1]范围，提升模型鲁棒性
            max_abs = np.max(np.abs(audio_data))
            if max_abs > 0:
                audio_data /= max_abs

            # 再次检查音频数据是否有效（防止处理后为空）
            if len(audio_data) == 0:
                return ""

            # 使用Whisper处理器提取音频特征
            inputs = self.processor(audio_data, sampling_rate=16000, return_tensors="pt")
            # 将输入张量移动到指定设备（GPU或CPU）
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            # 确保输入数据类型与模型精度一致（如float16或float32）
            model_dtype = self.model.dtype
            inputs = {k: v.to(model_dtype) for k, v in inputs.items()}

            # 禁用梯度计算以节省内存并加速推理
            with torch.no_grad():
                # 自动检测语言并转写，使用更宽松的生成参数
                predicted_ids = self.model.generate(
                    **inputs,
                    max_length=self.max_generate_tokens,
                    task="transcribe",  # 转写任务（而非翻译）
                    num_beams=5,  # 增加beam search以提高准确性
                    no_repeat_ngram_size=3,  # 防止重复
                    early_stopping=False  # 禁用早停，确保完整转写
                )

            # 解码生成的token序列为人类可读的文本
            transcription = self.processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]

            return transcription

        except Exception as e:
            # 发生异常时记录详细错误信息并重新抛出，便于调用方诊断问题
            import traceback
            error_msg = f"音频转写失败: {str(e)}\n{traceback.format_exc()}"
            raise RuntimeError(error_msg) from e
        finally:
            # 无论成功与否，都清理临时文件
            if tmp_wav_path and os.path.exists(tmp_wav_path):
                try:
                    os.unlink(tmp_wav_path)
                except Exception:
                    pass

            # 清理内存资源
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


# 全局转写器实例（延迟加载，首次使用时才创建）
_transcriber: Optional[WhisperTranscriber] = None


def get_transcriber(
        model_name_or_path: str,
        max_audio_duration: Optional[int] = None,
        max_generate_tokens: int = 448,
        ffmpeg_path: Optional[str] = None,
        enable_voice_detection: bool = True,
        voice_detection_threshold: float = 0.1,
) -> WhisperTranscriber:
    """
    获取或创建全局Whisper转写器单例。

    使用单例模式避免重复加载模型，节省内存和初始化时间。
    首次调用时会加载模型到内存，后续调用直接返回已有实例。

    参数:
        model_name_or_path: Whisper模型名称或本地路径
        max_audio_duration: 最大音频处理时长（秒），None表示不限制
        max_generate_tokens: 最大生成token数
        ffmpeg_path: FFmpeg可执行文件路径（仅在首次调用时有效）
        enable_voice_detection: 是否启用人声检测，默认True
        voice_detection_threshold: 人声检测阈值，默认0.1

    返回:
        WhisperTranscriber实例
    """
    global _transcriber
    if _transcriber is None:
        _transcriber = WhisperTranscriber(
            model_name_or_path=model_name_or_path,
            max_audio_duration=max_audio_duration,
            max_generate_tokens=max_generate_tokens,
            ffmpeg_path=ffmpeg_path,
            enable_voice_detection=enable_voice_detection,
            voice_detection_threshold=voice_detection_threshold,
        )
    return _transcriber


def transcribe_video(
        video_path: str | Path,
        model_name_or_path: str,
        max_audio_duration: Optional[int] = None,
        max_generate_tokens: int = 448,
        ffmpeg_path: Optional[str] = None,
        enable_voice_detection: bool = True,
        voice_detection_threshold: float = 0.1,
) -> str:
    """
    便捷函数：转写视频文件中的音频。

    这是对WhisperTranscriber.transcribe_video()的简单封装，
    自动管理全局转写器实例，适合快速调用。

    参数:
        video_path: 视频文件路径
        model_name_or_path: Whisper模型名称或本地路径
        max_audio_duration: 最大音频处理时长（秒），None表示处理完整音频
        max_generate_tokens: 最大生成token数
        ffmpeg_path: FFmpeg可执行文件路径（可选，仅在首次调用时有效）
        enable_voice_detection: 是否启用人声检测，默认True
        voice_detection_threshold: 人声检测阈值，默认0.1

    返回:
        转写后的文本字符串，若失败则抛出RuntimeError异常
    """
    transcriber = get_transcriber(
        model_name_or_path=model_name_or_path,
        max_audio_duration=max_audio_duration,
        max_generate_tokens=max_generate_tokens,
        ffmpeg_path=ffmpeg_path,
        enable_voice_detection=enable_voice_detection,
        voice_detection_threshold=voice_detection_threshold,
    )
    return transcriber.transcribe_video(video_path)


def batch_transcribe_videos(
        video_dir: str | Path,
        output_jsonl: str | Path,
        model_name_or_path: str,
        max_audio_duration: Optional[int] = None,
        max_generate_tokens: int = 448,
        ffmpeg_path: Optional[str] = None,
        enable_voice_detection: bool = True,
        voice_detection_threshold: float = 0.1,
) -> None:
    """
    批量转写视频目录下的所有视频文件，并将结果保存为JSONL文件。

    参数:
        video_dir: 视频文件目录路径
        output_jsonl: 输出JSONL文件路径
        model_name_or_path: Whisper模型名称或本地路径
        max_audio_duration: 最大音频处理时长（秒），None表示处理完整音频
        max_generate_tokens: 最大生成token数
        ffmpeg_path: FFmpeg可执行文件路径（可选，仅在首次调用时有效）
        enable_voice_detection: 是否启用人声检测，默认True
        voice_detection_threshold: 人声检测阈值，默认0.1

    返回:
        无
    """
    video_dir = Path(video_dir)
    output_jsonl = Path(output_jsonl)

    # 确保输出目录存在
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    # 获取目录下的所有视频文件
    video_extensions = ['.mp4', '.avi', '.mov', '.wmv', '.flv', '.mkv']
    video_files = []
    for ext in video_extensions:
        video_files.extend(glob.glob(str(video_dir / f'*{ext}')))

    # 去重并排序
    video_files = sorted(list(set(video_files)))

    # 获取转写器实例
    transcriber = get_transcriber(
        model_name_or_path=model_name_or_path,
        max_audio_duration=max_audio_duration,
        max_generate_tokens=max_generate_tokens,
        ffmpeg_path=ffmpeg_path,
        enable_voice_detection=enable_voice_detection,
        voice_detection_threshold=voice_detection_threshold,
    )

    # 开始转写并保存结果
    total_videos = len(video_files)
    start_time = time.time()
    with open(output_jsonl, 'w', encoding='utf-8') as f:
        for i, video_path in enumerate(video_files):
            try:
                # 提取视频ID（假设文件名就是ID，如00028123.mp4）
                vid = Path(video_path).stem
                # 转写音频
                transcription = transcriber.transcribe_video(video_path)
                # 构建JSON对象
                result = {
                    "vid": vid,
                    "transcription": transcription
                }
                # 写入JSONL文件
                f.write(json.dumps(result, ensure_ascii=False) + '\n')
            except Exception as e:
                # 记录失败信息
                # 写入空结果
                vid = Path(video_path).stem
                result = {
                    "vid": vid,
                    "transcription": ""
                }
                f.write(json.dumps(result, ensure_ascii=False) + '\n')
            finally:
                # 计算时间信息
                elapsed_time = time.time() - start_time
                progress = (i + 1) / total_videos
                remaining_videos = total_videos - (i + 1)

                if i > 0:
                    avg_time_per_video = elapsed_time / (i + 1)
                    estimated_remaining = avg_time_per_video * remaining_videos

                    # 格式化时间
                    def format_time(seconds):
                        mins, secs = divmod(int(seconds), 60)
                        hours, mins = divmod(mins, 60)
                        if hours > 0:
                            return f"{hours}h{mins}m{secs}s"
                        elif mins > 0:
                            return f"{mins}m{secs}s"
                        else:
                            return f"{secs}s"

                    elapsed_str = format_time(elapsed_time)
                    remaining_str = format_time(estimated_remaining)

                    # 显示进度
                    print(
                        f"转写进度: {progress * 100:.1f}% ({i + 1}/{total_videos}) | 已用: {elapsed_str} | 预计剩余: {remaining_str}",
                        end="\r")
                else:
                    # 第一次迭代，还无法计算平均时间
                    print(f"转写进度: {progress * 100:.1f}% ({i + 1}/{total_videos}) | 已用: 计算中...", end="\r")

    print(f"批量转写完成，结果保存在: {output_jsonl}")
