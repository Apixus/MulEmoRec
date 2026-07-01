"""
实验3/4：基于视频帧的LoRA微调（支持可选音频）

本模块实现使用Qwen3-VL模型对视频情感识别任务进行LoRA参数高效微调。
支持两种模式：
- 仅视频帧模式（不含Whisper音频转录信息）
- 视频+音频模式（包含Whisper音频转录信息）

主要功能：
- 加载Qwen3-VL模型并应用LoRA适配器
- 从JSON数据库读取视频样本和标签
- 可选加载音频转写数据作为多模态输入
- 执行多轮训练，保存检查点和损失曲线
- 生成训练日志和运行摘要
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Any
import random

import torch
from tqdm import tqdm
from transformers import AutoProcessor, get_cosine_schedule_with_warmup

from src.models.Qwen_VL import load_qwen_vl_peft, build_user_messages

from src.utils.utils import configure_quiet_video_decoding, save_run_summary, load_transcriptions
from src.utils.plot import plot_loss_curve

from src.utils.utils import make_run_dir
from src.data import Database
from src.utils import load_yaml_config


class Trainer:
    def __init__(self, args: argparse.Namespace, exp_id: int):
        # 获取配置文件的路径（相对于项目根目录）
        project_root = Path(__file__).resolve().parent.parent.parent
        self.train_config = load_yaml_config(str(project_root / "configs" / "train_config.yaml"), key="train")
        self.lora_config = load_yaml_config(str(project_root / "configs" / "lora_config.yaml"), key="lora")
        self.args = args
        self.exp_id = exp_id if exp_id is not None else self.args.exp

        # 判断是否使用音频（实验4使用音频，实验3不使用）
        self.use_audio = self.exp_id in [4]

        # 加载音频转写数据（如果启用音频）
        self.transcriptions = load_transcriptions() if self.use_audio else None
        self.current_audio_text = None

        self.db = None  # 数据库实例
        self.train_samples = None
        self.device = None  # 计算设备（CPU/GPU）
        self.processor = None  # 模型处理器
        self.model = None
        self.run_dir = None
        self.adapter_dir = None
        self.training_log = None
        self.log_handle = None
        self.params = None
        self.optim = None
        self.sched = None

    def train(self) -> Dict[str, Any]:
        """运行LoRA微调主流程

        这是实验3/4的核心函数，执行完整的LoRA微调流程：
        1. 初始化训练环境和数据加载
        2. 加载Qwen3-VL模型并应用LoRA适配器
        3. 配置优化器和学习率调度器
        4. 执行多轮训练，逐批次处理视频样本
        5. 定期保存检查点和记录日志
        6. 训练完成后保存最终模型和可视化结果

        训练过程特点：
        - 使用Cosine退火学习率调度，带warmup阶段
        - 支持梯度裁剪防止梯度爆炸
        - 自动处理OOM错误，跳过导致内存不足的样本
        - 实时显示训练进度和损失值
        - 详细记录每个样本的训练日志
        - 支持可选的音频转写输入（实验4）

        Returns:
            Dict[str, Any]: 包含以下键的字典：
                - "run_dir": 运行目录的字符串路径
                - "adapter_dir": LoRA适配器保存目录的字符串路径
                - "steps": 总训练步数

        Raises:
            Exception: 如果训练过程中遇到非OOM错误且无法恢复，会抛出异常
        """
        # ==================== 第1步：初始化训练环境 ====================
        # 加载数据库、样本列表，创建运行目录和日志文件
        self._initialize_training()
        # 以写模式打开训练日志文件（UTF-8编码）
        self.log_handle = self.training_log.open("w", encoding="utf-8")

        # 将训练配置信息写入日志文件头部
        self._log_training_config()

        # ==================== 第2步：加载模型和处理器 ====================
        # 从预训练路径加载AutoProcessor，用于文本和图像的预处理
        # trust_remote_code=True允许加载自定义的processor代码
        self.processor = AutoProcessor.from_pretrained(self.args.model, trust_remote_code=True)

        # 加载Qwen3-VL模型并应用LoRA适配器
        # load_qwen_vl_peft函数会：
        #   1. 加载基础模型权重
        #   2. 根据cfg.lora配置应用LoRA适配器
        #   3. 冻结基础模型参数，只保留LoRA参数可训练
        #   4. 可选启用梯度检查点以节省显存
        self.model = load_qwen_vl_peft(
            self.args.model,
            adapter_path=None,  # 从头开始训练，不加载已有适配器
            gradient_checkpointing=self.train_config['gradient_checkpointing'],
        )
        # 将模型设置为训练模式（启用dropout等训练特定行为）
        self.model.train()

        # ==================== 第3步：初始化优化器和学习率调度器 ====================
        # 筛选出所有需要梯度的参数（即LoRA适配器参数）
        # 基础模型参数已被冻结，requires_grad为False
        self.params = [p for p in self.model.parameters() if p.requires_grad]

        # 打印可训练参数数量
        trainable_params = sum(p.numel() for p in self.params)
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"\n📊 可训练参数: {trainable_params:,} / {total_params:,} ({100 * trainable_params / total_params:.2f}%)")

        # 创建AdamW优化器
        # AdamW是带权重衰减的Adam优化器，更适合Transformer模型
        self.optim = torch.optim.AdamW(self.params, lr=self.train_config['learning_rate'])

        # 计算总训练步数 = 样本数 × 训练轮数
        total_steps = max(1, len(self.train_samples) * self.args.epochs)

        # 创建Cosine退火学习率调度器，带warmup阶段
        # warmup阶段：学习率从0线性增长到初始学习率（占总步数的5%）
        # 之后：学习率按余弦曲线逐渐衰减到接近0
        self.sched = get_cosine_schedule_with_warmup(
            self.optim, num_warmup_steps=max(1, total_steps // 20), num_training_steps=total_steps
        )

        # ==================== 第4步：执行训练循环 ====================
        # 初始化全局步数计数器（跨epoch累计）
        global_step = 0

        # 初始化损失曲线列表，用于记录每个步骤的损失值
        loss_curve: List[Dict[str, float]] = []

        # 外层循环：遍历所有训练轮次（epoch）
        for epoch in range(self.args.epochs):
            # 创建tqdm进度条，显示当前epoch和动态调整宽度
            pbar = tqdm(
                self.train_samples,
                desc=f"实验{self.exp_id}-LoRA 第{epoch + 1}/{self.args.epochs}轮",
                dynamic_ncols=True,
            )

            # 在日志中记录epoch开始信息
            self.log_handle.write(f"\n{'=' * 80}\n")
            self.log_handle.write(f"Epoch {epoch + 1}/{self.args.epochs}\n")
            self.log_handle.write(f"{'=' * 80}\n")
            self.log_handle.flush()

            # 内层循环：遍历当前epoch的所有训练样本
            for sample in pbar:
                # 清零梯度（set_to_none=True比zero_()更快更省内存）
                self.optim.zero_grad(set_to_none=True)

                try:
                    # 如果使用音频，获取当前样本的音频转写
                    if self.use_audio and self.transcriptions:
                        self.current_audio_text = self.transcriptions.get(sample.video_id, None)
                    else:
                        self.current_audio_text = None

                    # ==================== 数据预处理 ====================
                    # 构建模型输入，包括：
                    #   - 视频帧提取和预处理
                    #   - 构建指令模板（用户问题和助手答案）
                    #   - 生成attention mask和labels
                    # for_training=True表示生成训练所需的labels
                    # assistant_label=sample.label提供正确答案用于监督学习
                    # audio_transcription提供音频转写文本（如果启用）
                    built = self.processor_inputs_single(
                        self.processor,
                        sample.video_path,
                        self.db.label_names,
                        for_training=True,
                        assistant_label=sample.label,
                        audio_transcription=self.current_audio_text,
                    )

                    # 从预处理结果中提取批次数据
                    batch = built["batch"]

                    # 将所有张量移动到指定设备（GPU或CPU）
                    batch = {k: v.to(self.device) for k, v in batch.items()}

                    # ==================== 前向传播 ====================
                    # 将批次数据传入模型，计算输出
                    # model返回的对象包含loss属性（自动计算的交叉熵损失）
                    out = self.model(**batch)
                    loss = out.loss

                    # 如果损失为None（异常情况），跳过当前样本
                    if loss is None:
                        continue

                    # ==================== 反向传播和优化 ====================
                    # 计算梯度（反向传播）
                    loss.backward()

                    # 梯度裁剪：限制梯度的最大范数，防止梯度爆炸
                    # 对于Transformer模型，这能提高训练稳定性
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.train_config['max_grad_norm'])

                    # 更新模型参数
                    self.optim.step()

                    # 更新学习率（根据Cosine调度器）
                    self.sched.step()

                    # ==================== 记录训练指标 ====================
                    # 将当前步数和损失值添加到损失曲线
                    loss_curve.append({"step": global_step, "loss": float(loss.item())})

                    # 在进度条上显示当前损失值
                    pbar.set_postfix(loss=float(loss.item()))

                    # 全局步数加1
                    global_step += 1

                    # 将当前样本的训练信息写入日志
                    audio_info = f", Audio={self.current_audio_text[:50]}..." if self.current_audio_text else ""
                    self.log_handle.write(
                        f"Step {global_step}: Video={sample.video_id}, Label={sample.label}{audio_info}, Loss={loss.item():.4f}\n")
                    self.log_handle.flush()

                    # ==================== 定期保存检查点 ====================
                    # 每隔save_every_steps步保存一次模型检查点
                    if global_step % self.train_config['save_every_steps'] == 0:
                        self._save_checkpoint(loss_curve, global_step, loss.item())

                # ==================== 异常处理 ====================
                except torch.cuda.OutOfMemoryError:
                    # 处理显存不足错误
                    # 这种情况通常发生在视频过长或分辨率过高时
                    error_msg = f"\n⚠️ 内存不足，跳过样本: {sample.video_path}"

                    print(error_msg)
                    self.log_handle.write(error_msg + "\n")
                    self.log_handle.flush()

                    # 清空CUDA缓存，释放未使用的显存
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                    # 跳过当前样本，继续处理下一个
                    continue

                except Exception as e:
                    # 处理其他所有异常（如视频解码错误、网络问题等）
                    import traceback
                    error_msg = f"\n❌ 处理样本 {sample.video_id} 时出错: {e}"
                    print(error_msg)
                    print(f"[错误详情] 错误类型: {type(e).__name__}")
                    print(f"[错误详情] 堆栈跟踪:\n{traceback.format_exc()}")

                    self.log_handle.write(error_msg + "\n")
                    self.log_handle.write(f"[错误详情] 类型: {type(e).__name__}\n")
                    self.log_handle.write(f"[错误详情] 堆栈:\n{traceback.format_exc()}\n")
                    self.log_handle.flush()

                    # 清空CUDA缓存
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                    # 跳过当前样本，继续处理下一个
                    continue

                finally:
                    # ==================== 清理内存 ====================
                    # 无论是否发生异常，都执行清理操作

                    # 删除批次数据张量，释放显存
                    if 'batch' in locals():
                        del batch

                    # 删除模型输出对象，释放显存
                    if 'out' in locals():
                        del out

                    # 清空CUDA缓存
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            # ==================== 每个epoch结束时保存独立的adapter ====================
            epoch_adapter_dir = self.run_dir / f"adapter_epoch_{epoch + 1}"
            epoch_adapter_dir.mkdir(parents=True, exist_ok=True)
            
            # 保存当前epoch的LoRA适配器权重
            self.model.save_pretrained(epoch_adapter_dir)
            
            # 保存Processor配置
            self.processor.save_pretrained(epoch_adapter_dir)
            
            # 在日志中记录
            self.log_handle.write(f"\n✅ Epoch {epoch + 1} 适配器已保存至: {epoch_adapter_dir}\n")
            self.log_handle.flush()
            
            print(f"\n💾 Epoch {epoch + 1}/{self.args.epochs} 适配器已保存: {epoch_adapter_dir}")

        # ==================== 第5步：训练完成后的保存工作 ====================
        # 保存最终的LoRA适配器权重
        self.model.save_pretrained(self.adapter_dir)

        # 保存最终的Processor配置
        self.processor.save_pretrained(self.adapter_dir)

        # 在日志中写入训练完成信息
        self.log_handle.write(f"\n{'=' * 80}\n")
        self.log_handle.write("训练完成！\n")
        self.log_handle.write(f"{'=' * 80}\n")
        self.log_handle.write(f"总训练步数: {global_step}\n")
        self.log_handle.write(f"最终loss: {loss_curve[-1]['loss'] if loss_curve else 'N/A'}\n")
        self.log_handle.write(f"适配器保存路径: {self.adapter_dir}\n")
        self.log_handle.write(f"{'=' * 80}\n")

        # 关闭日志文件
        self.log_handle.close()

        # ==================== 第6步：生成运行摘要和可视化 ====================
        # 构建LoRA配置字典，用于保存到运行摘要
        lora_d = {
            "r": self.lora_config['r'],
            "lora_alpha": self.lora_config['lora_alpha'],
            "lora_dropout": self.lora_config['lora_dropout'],
            "target_modules": self.lora_config['target_modules'],
            "bias": self.lora_config['bias'],
        }

        # 确定实验名称和模式说明
        experiment_name = "exp03_lora_video_frames" if not self.use_audio else "exp04_lora_video_audio"
        mode_desc = "仅视频帧" if not self.use_audio else "视频帧+音频"

        # 保存运行摘要到meta.json文件
        # 包含实验名称、模型路径、训练参数、LoRA配置等元信息
        save_run_summary(
            self.run_dir,
            {
                "experiment": experiment_name,
                "models": self.args.model,
                "epochs": self.args.epochs,
                "train_samples": len(self.train_samples),
                "lora": lora_d,
                "video": self.args.video_dir,
                "use_audio": self.use_audio,
                "final_step": global_step,
            },
        )

        # 将损失曲线数据保存为JSON文件
        with (self.run_dir / "loss_curve.json").open("w", encoding="utf-8") as f:
            json.dump(loss_curve, f, indent=2)

        # 如果存在损失数据，绘制损失曲线图并保存为PNG
        if loss_curve:
            plot_loss_curve(self.run_dir / "loss_curve.json", self.run_dir / "loss_curve.png")

        # 返回训练结果信息
        return {"run_dir": str(self.run_dir), "adapter_dir": str(self.adapter_dir), "steps": global_step}

    def _initialize_training(self) -> None:
        """初始化训练环境

        此函数负责准备训练所需的基础设施和资源，包括：
        - 配置视频解码环境变量以减少日志噪音
        - 加载情感标注数据库
        - 获取训练样本列表并可选地限制样本数量
        - 创建或指定运行目录和适配器保存目录
        - 确定训练设备（GPU或CPU）
        - 设置训练日志文件路径

        Args:
            cfg: 训练配置对象，包含模型路径、数据路径、超参数等
            run_dir: 运行目录路径，如果为None则自动创建带时间戳的新目录
        """
        # 配置视频解码环境变量，抑制FFmpeg等库的警告和调试信息
        configure_quiet_video_decoding()

        # 加载情感标注数据库，建立视频文件与情感标签的映射关系
        self.db = Database(self.args)
        # 获取所有标记为训练集的样本
        self.train_samples = self.db.list_train()

        # 打乱训练样本顺序
        random.seed(self.train_config.get("seed", 42))
        random.shuffle(self.train_samples)

        # 如果配置中指定了最大训练样本数，则截断样本列表（用于快速测试）
        max_train_samples = self.args.max_train_samples
        if max_train_samples:
            self.train_samples = self.train_samples[:max_train_samples]

        # 如果未指定运行目录，则自动创建带实验名称和时间戳的目录
        self.run_dir = make_run_dir(self.args.output_root, self._get_experiment_name())
        # 检测并使用可用的计算设备（优先使用CUDA GPU）

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"\n💻 使用设备: {self.device}")
        print(f"🎵 音频模式: {'启用' if self.use_audio else '禁用'}")

        # 在运行目录下创建adapter子目录，用于保存LoRA权重
        self.adapter_dir = self.run_dir / "adapter"
        self.adapter_dir.mkdir(parents=True, exist_ok=True)

        # 定义训练日志文件路径
        self.training_log = self.run_dir / "training_log.txt"

    def _log_training_config(self) -> None:
        """记录训练配置到日志文件

        将关键训练参数写入日志文件头部，便于后续复现实验和排查问题。
        记录的参数包括模型路径、数据路径、训练超参数、LoRA配置等。

        """
        # 写入分隔线和实验标题
        self.log_handle.write("=" * 80 + "\n")
        mode_str = "视频帧+音频" if self.use_audio else "仅视频帧"
        self.log_handle.write(f"实验{self.exp_id}：LoRA 微调（{mode_str}）\n")
        self.log_handle.write("=" * 80 + "\n")

        # 记录模型和数据路径
        self.log_handle.write(f"模型路径: {self.args.model}\n")
        self.log_handle.write(f"视频目录: {self.args.video_dir}\n")
        self.log_handle.write(f"标签文件: {self.args.labels_json}\n")

        # 记录训练超参数
        self.log_handle.write(f"训练样本数: {len(self.train_samples)}\n")
        self.log_handle.write(f"训练轮数: {self.args.epochs}\n")
        self.log_handle.write(f"学习率: {self.train_config['learning_rate']}\n")
        self.log_handle.write(f"视频帧数: {self.train_config['video']['num_frames']}\n")
        self.log_handle.write(f"梯度裁剪: {self.train_config['max_grad_norm']}\n")
        self.log_handle.write(f"使用音频: {self.use_audio}\n")

        # 记录LoRA适配器配置
        self.log_handle.write(f"LoRA配置: r={self.lora_config['r']}, alpha={self.lora_config['lora_alpha']}\n")
        self.log_handle.write("=" * 80 + "\n\n")

        # 立即刷新缓冲区，确保配置信息写入磁盘
        self.log_handle.flush()

    def _save_checkpoint(
            self,
            loss_curve: List[Dict[str, float]],
            global_step: int,
            loss: float,
    ) -> None:
        """保存训练检查点

        在训练过程中定期保存模型状态，包括：
        - LoRA适配器权重（可训练参数）
        - Processor配置（tokenizer和图像处理配置）
        - 损失曲线历史数据

        检查点可用于：
        - 训练中断后恢复训练
        - 选择最佳性能的模型版本
        - 分析训练过程中的损失变化

        Args:
            model: Qwen3-VL模型对象（已应用LoRA）
            processor: AutoProcessor对象，负责文本和图像的预处理
            adapter_dir: 适配器保存目录的Path对象
            run_dir: 运行目录的Path对象
            loss_curve: 损失曲线列表，每个元素包含步数和损失值
            global_step: 当前全局训练步数
            loss: 当前批次的损失值
            log_handle: 日志文件句柄
        """
        # 保存LoRA适配器权重到指定目录
        # 注意：只保存可训练的LoRA参数，不保存基础模型权重
        self.model.save_pretrained(self.adapter_dir)

        # 保存Processor配置，确保推理时使用相同的预处理方式
        self.processor.save_pretrained(self.adapter_dir)

        # 将损失曲线数据保存为JSON格式，便于后续可视化
        with (self.run_dir / "loss_curve.json").open("w", encoding="utf-8") as f:
            json.dump(loss_curve, f, indent=2)

        # 在日志中记录检查点保存信息
        self.log_handle.write(f"\n--- Checkpoint saved at step {global_step} ---")
        self.log_handle.write(f"Current loss: {loss:.4f}\n")
        self.log_handle.flush()

    def processor_inputs_single(self,
                                processor: AutoProcessor,
                                video_path: str,
                                label_names: List[str],
                                for_training: bool = False,
                                assistant_label: str = None,
                                audio_transcription: str = None,
                                ) -> Dict[str, Any]:
        """构建处理器输入

        为 Qwen3-VL 模型构建输入批次，支持推理和训练两种模式。

        Args:
            processor: AutoProcessor 对象
            video_path: 视频文件路径
            label_names: 情感标签列表
            for_training: 是否用于训练模式，默认为 False（推理模式）
            assistant_label: 训练时的助手标签（正确答案），默认为 None
            audio_transcription: 音频转写内容（如果有多模态音频输入），默认为 None

        Returns:
            Dict[str, Any]: 包含以下键的字典：
                - batch: 处理后的批次数据（张量格式，可直接输入模型）
                - user_token_len: 用户消息的 token 长度（训练时用于损失计算）

        处理流程：
            1. 根据视频路径和标签名称构建用户消息
            2. 应用聊天模板并处理视频帧
            3. 转换为张量格式
        """
        # 获取视频配置
        video = self.train_config["video"]

        # 构建用户消息（包含视频、提示词和可选的音频转录）
        user_msgs = build_user_messages(video_path, label_names, video["num_frames"], audio_transcription)

        if for_training and assistant_label:
            # 训练模式：构建完整的对话（用户消息 + 助手回复）
            messages = [
                *user_msgs,
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": assistant_label}]
                }
            ]

            # 应用聊天模板，生成训练所需的输入
            batch = processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=False,  # 训练时不需要生成提示
                return_dict=True,
                return_tensors="pt",
            )

            # 计算用户消息的token长度（用于掩码计算）
            user_only_batch = processor.apply_chat_template(
                user_msgs,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
            user_token_len = user_only_batch["input_ids"].shape[1]

            # 创建labels（将用户部分的tokens设为-100，不计入损失）
            labels = batch["input_ids"].clone()
            labels[:, :user_token_len] = -100
            batch["labels"] = labels

        else:
            # 推理模式：仅构建用户消息
            batch = processor.apply_chat_template(
                user_msgs,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
            user_token_len = None

        return {"batch": batch, "user_token_len": user_token_len}

    def _get_experiment_name(self) -> str:
        """获取实验名称
        
        Returns:
            str: 实验名称字符串
        """
        experiment_names = {
            3: "Exp3_LoRA-Fine-tune(Video Only)",
            4: "Exp4_LoRA-Fine-tune(Video + Audio)",
        }
        return experiment_names.get(self.exp_id, f"Exp{self.exp_id}_LoRA-Training")
