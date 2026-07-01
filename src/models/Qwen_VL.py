"""
Qwen3-VL 模型加载模块

功能：
- 加载 Qwen3-VL 基础模型
- 加载带有 LoRA 适配器的 Qwen3-VL 模型
- 配置模型的训练和推理参数

使用场景：
- 基线评测时加载原始模型
- LoRA 微调时加载带适配器的模型
- 微调后评测时加载训练好的适配器
"""
from __future__ import annotations

from typing import List, Union, Any, Dict

import numpy as np
import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

from src.utils import load_yaml_config
from src.utils.utils import extract_frames_from_local


def load_qwen_vl(
        model_name_or_path: str,
        *,
        torch_dtype: torch.dtype | str | None = None,
        device_map: str | dict | None = "auto",
        trust_remote_code: bool = True,
        gradient_checkpointing: bool = False,
) -> Qwen3VLForConditionalGeneration:
    """加载 Qwen3-VL 基础模型

    Args:
        model_name_or_path: 模型名称或路径
        torch_dtype: 模型数据类型，默认为 None（使用 torch.bfloat16）
        device_map: 设备映射，默认为 "auto"
        trust_remote_code: 是否信任远程代码，默认为 True
        gradient_checkpointing: 是否启用梯度 checkpointing，默认为 False

    Returns:
        Qwen3VLForConditionalGeneration: 加载的 Qwen3-VL 模型
    """
    # 设置默认数据类型为 bfloat16
    dtype = torch_dtype or torch.bfloat16

    # 从预训练模型加载
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_name_or_path,
        torch_dtype=dtype,
        device_map=device_map,
        trust_remote_code=trust_remote_code,
    )

    # 如果启用梯度 checkpointing
    if gradient_checkpointing:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable()

    return model


def load_qwen_vl_peft(
        model_name_or_path: str,
        torch_dtype: torch.dtype | str | None = None,
        device_map: str | dict | None = "auto",
        adapter_path: str | None = None,
        is_trainable: bool = True,
        gradient_checkpointing: bool = True,
) -> PeftModel | Qwen3VLForConditionalGeneration:
    """加载带有 LoRA 适配器的 Qwen3-VL 模型

    Args:
        model_name_or_path: 模型名称或路径
        torch_dtype: 模型数据类型，默认为 None（使用 torch.bfloat16）
        device_map: 设备映射，默认为 "auto"
        adapter_path: 适配器路径，若设置则加载预训练的适配器
        is_trainable: 适配器是否可训练，默认为 True
        gradient_checkpointing: 是否启用梯度 checkpointing，默认为 True

    Returns:
        PeftModel | Qwen3VLForConditionalGeneration: 加载的模型
    """

    # 加载基础模型
    base = load_qwen_vl(
        model_name_or_path,
        torch_dtype=torch_dtype,
        device_map=device_map,
        gradient_checkpointing=gradient_checkpointing,
    )

    # 如果提供了适配器路径，加载预训练的适配器
    if adapter_path:
        model = PeftModel.from_pretrained(
            base,
            adapter_path,
            is_trainable=is_trainable
        )
        return model

    # 8. 冻结主干网络
    print("\n🔒 冻结主干网络...")
    for param in base.parameters():
        param.requires_grad = False
    # 使用默认 LoRA 配置
    lora = load_yaml_config("../../configs/lora_config.yaml", "lora")
    # 否则，创建新的 LoRA 适配器
    peft_cfg = LoraConfig(
        r=lora["r"],  # LoRA 秩
        lora_alpha=lora["lora_alpha"],  # LoRA 缩放因子
        lora_dropout=lora["lora_dropout"],  # LoRA dropout 率
        bias=lora["bias"],  # 偏置处理方式
        task_type=TaskType.CAUSAL_LM,  # 任务类型：因果语言模型
        target_modules=lora["target_modules"],  # 目标模块
    )

    # 获取带有 LoRA 适配器的模型
    return get_peft_model(base, peft_cfg)


def prompt(label_names: list[str]) -> str:
    """生成分类任务的指令文本（仅输出标签）

    Args:
        label_names: 情感标签列表

    Returns:
        str: 格式化的指令文本
    """
    joined = ", ".join(label_names)
    return (
        "任务：对短视频中表达的主导情感进行分类。\n\n"
        "指令：\n"
        "1. 理解整个视频的内容。\n"
        "2. 识别主要的情感基调和氛围。\n"
        "3. 考虑面部表情、肢体语言和整体上下文。\n"
        "4. 将观察到的情感与提供的标签之一匹配。\n\n"
        f"可用标签：{joined}\n\n"
        "输出格式：请仅输出一个标签，不要输出任何其他内容。"
    )


def build_user_messages(
        video_input: Union[str, np.ndarray],
        label_names: List[str],
        num_frames: int,
        audio_transcription: str = None,
        is_training: bool = False,
) -> List[Dict[str, Any]]:
    """构建用户消息

    创建包含视频、分类指令和可选音频转写内容的用户消息

    Args:
        video_input: 视频路径或预采样的视频数组
        label_names: 情感标签列表
        num_frames: 视频采样帧数
        audio_transcription: 音频转写内容，默认为 None

    Returns:
        List[Dict[str, Any]]: 用户消息列表
    """
    # 构建消息内容：视频 + 分类指令
    # 手动抽帧
    frames = extract_frames_from_local(video_input, num_frames)

    # 关键：直接传递帧列表，不要再次包装
    content = [
        {"type": "video", "video": frames},  # 传递帧列表
        {"type": "text", "text": prompt(label_names)},
    ]

    # 如果提供了音频转写内容，添加到消息中
    if audio_transcription:
        content.append(
            {"type": "text", "text": f"音频转写内容：{audio_transcription}"}
        )

    # 返回用户消息
    return [
        {
            "role": "user",
            "content": content,
        }
    ]
