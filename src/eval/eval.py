from __future__ import annotations

import argparse
import csv
import json
import os
import traceback
from typing import Dict, Any

import torch
from tqdm import tqdm
from transformers import AutoProcessor

from src.data import Database, Video
from src.utils.utils import compute_metrics, load_transcriptions
from src.models.Qwen_VL import build_user_messages, load_qwen_vl_peft

from src.utils.utils import make_run_dir
from src.utils.utils import configure_quiet_video_decoding
from src.utils.plot import plot_confusion_matrix

from src.models import load_qwen_vl
from src.utils import load_yaml_config, save_run_summary


class Evaluator():
    """评测器类
    
    提供模型评估的通用流程框架，包括环境初始化、样本处理、
    结果保存和指标计算等功能。具体实验需继承此类并实现抽象方法。
    """

    def __init__(self, args: argparse.Namespace, exp_id: int):
        """初始化评测器
        
        Args:
            args: 命令行参数，包含模型路径、输出目录等配置
            exp_id: 实验编号（1-6），用于标识不同的实验配置
        """
        # 加载评估配置文件
        self.eval_config = load_yaml_config("../../configs/eval_config.yaml", key="eval")
        self.args = args
        # 设置实验ID（优先使用传入的exp_id，如果为None则从args获取）
        self.exp_id = exp_id if exp_id is not None else self.args.exp
        self.db = None  # 数据库实例
        self.samples = None  # 验证集样本列表
        self.device = None  # 计算设备（CPU/GPU）
        self.processor = None  # 模型处理器
        self.model = None  # 待评估的模型
        self.transcription = None if self.exp_id in [1, 5] else load_transcriptions()
        self.current_audio_text = None

    def evaluate(self) -> Dict[str, Any]:
        """执行完整的评测流程
        
        按顺序执行以下步骤：
        1. 初始化环境（加载数据、模型等）
        2. 准备输出文件
        3. 逐个处理样本并进行推理
        4. 保存预测结果
        5. 计算评估指标
        6. 保存指标和可视化结果
        
        Returns:
            Dict[str, Any]: 包含运行目录路径和评测指标的字典
                - run_dir: 本次运行的输出目录路径
                - metrics: 评估指标字典（准确率、F1分数等）
        """
        # 1. 初始化环境
        self._setup()

        # 2. 准备输出文件
        self.output_file = self._prepare_output_file()

        # 3. 处理每个样本
        self._process_all_samples()

        # 4. 保存结果
        self._save_results()

        # 5. 计算指标
        metrics = self._compute_metrics()

        # 6. 保存指标和可视化
        self._save_metrics_and_visualization(metrics)

        return {"run_dir": str(self.run_dir), "metrics": metrics}

    def _setup(self) -> None:
        """设置评测环境
        
        完成以下初始化工作：
        - 配置视频解码环境（抑制警告信息）
        - 加载数据集和验证样本
        - 创建实验输出目录
        - 确定计算设备
        - 加载模型和处理器
        - 初始化结果存储列表
        """
        # 配置视频解码环境（抑制不必要的警告和日志输出）
        configure_quiet_video_decoding()

        # 加载数据集
        self.db = Database(self.args)
        self.samples = self.db.list_validation()

        # 限制评估样本数量（用于快速测试）
        max_eval_samples = self.args.max_eval_samples
        if max_eval_samples:
            self.samples = self.samples[:max_eval_samples]

        # 创建运行目录（用于保存实验结果）
        self.run_dir = make_run_dir(self.args.output_root, self._get_experiment_name())

        # 确定计算设备（优先使用GPU，否则使用CPU）
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 加载处理器和模型
        self.processor = AutoProcessor.from_pretrained(self.args.model, trust_remote_code=True)
        self._load_model()
        self.model.eval()  # 设置为评估模式（禁用dropout等训练特定层）

        # 初始化结果列表（用于存储真实标签和预测标签）
        self.y_true = []
        self.y_pred = []

    def _load_model(self):
        """加载模型"""
        if self.exp_id in [1, 2]:
            self.model = load_qwen_vl(self.args.model)
        if self.exp_id in [5, 6]:
            self.model = load_qwen_vl_peft(
                self.args.model,
                adapter_path=self.args.adapter,
                is_trainable=False,
                gradient_checkpointing=False,
            )

    def _write_output(self, output_file, idx: int, sample: Video, pred):
        """写入输出结果

        将单个样本的预测结果写入 JSONL 文件，并在终端显示（如果启用详细模式）。

        Args:
            output_file: 输出文件句柄（JSONL 格式）
            idx: 样本索引（从1开始）
            sample: 样本对象，包含视频ID和真实标签
            pred: 模型预测的标签（可能为 None）

        输出内容包括：
            - index: 样本序号
            - video_id: 视频唯一标识符
            - true_label: 真实情感标签
            - predicted_label: 模型预测的情感标签（None 表示解析失败或错误）
            - raw_output: 原始模型输出或错误信息
        """
        # 获取原始输出或错误信息
        raw_output = getattr(self, 'current_error', None) or ""

        # 流式写入 JSONL（每条记录一行，内存占用极小）
        record = {
            "index": idx,
            "video_id": sample.video_id,
            "true_label": sample.label,
            "predicted_label": pred,
            "raw_output": raw_output if raw_output else ""
        }

        if self.exp_id in [2, 4, 6] and hasattr(self, 'current_audio_text'):
            record["audio_transcription"] = self.current_audio_text

        # 写入并强制刷新到磁盘
        output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        output_file.flush()  # 刷新 Python 缓冲区
        os.fsync(output_file.fileno())  # 强制同步到磁盘（Windows 兼容）

        # 如果启用详细模式，在终端打印结果
        if self.args.verbose:
            # 格式化显示单条样本结果
            if pred is None:
                status_icon = "⚠️"
                pred_display = "❓ 解析失败/错误"
            elif pred == sample.label:
                status_icon = "✅"
                pred_display = pred
            else:
                status_icon = "❌"
                pred_display = pred

            tqdm.write(f"\n{'=' * 60}")
            tqdm.write(f"{status_icon} 样本 [{idx}/{len(self.samples)}]")
            tqdm.write(f"   视频ID: {sample.video_id}")
            tqdm.write(f"   真实标签: {sample.label}")
            tqdm.write(f"   预测标签: {pred_display}")
            if raw_output:
                tqdm.write(f"   错误信息: {raw_output.strip()}")
            tqdm.write(f"{'=' * 60}\n")

    def _get_experiment_name(self) -> str:
        """获取实验名称
        
        根据实验ID返回对应的实验名称，用于创建输出目录和显示进度。
        
        Returns:
            str: 实验名称字符串
            
        实验编号说明：
            1: 基线评估（仅视频）
            2: 基线评估（视频+音频）
            3: LoRA微调（仅视频）
            4: LoRA微调（视频+音频）
            5: 全量微调评估（仅视频）
            6: 全量微调评估（视频+音频）
        """
        experiment_name = {
            1: "Exp1_Baseline-Eval(Video Only)",
            2: "Exp2_Baseline-Eval(Video + Audio)",
            3: "Exp3_LoRA-Fine-tune(Video Only)",
            4: "Exp4_LoRAFine-tune(Video + Audio)",
            5: "Exp5_Fine-tuned-Eval(Video Only)",
            6: "Exp6_Fine-tuned-Eval(Video + Audio)",
        }

        return experiment_name[self.exp_id]

    def _prepare_output_file(self):
        """准备输出文件
        
        创建用于保存模型原始输出的 JSONL 文件。
        JSONL 格式每行一个 JSON 对象，适合流式写入和大数据量场景。
        
        Returns:
            file: 已打开的文件句柄，用于写入模型输出
        """
        out_jsonl = self.run_dir / "model_outputs.jsonl"
        return out_jsonl.open("w", encoding="utf-8")

    def _process_one_sample(self, sample: Video) -> str | None:
        """处理单个样本
        
        对单个视频样本进行模型推理，返回预测结果。
        
        Args:
            sample: 视频样本对象，包含视频路径、标签等信息
            
        Returns:
            str: 模型生成的预测文本，如果出错则返回错误信息字符串
            
        处理流程：
            1. 构建处理器输入（视频帧 + 提示词）
            2. 将数据移动到指定设备
            3. 执行模型推理（无梯度计算）
            4. 解码生成的 token 为文本
        """
        try:
            if self.exp_id in [2, 4, 6]:
                self.current_audio_text = self.transcription[sample.video_id]
            # 构建处理器输入
            built = self.processor_inputs_single(
                sample.video_path,
                for_training=False,
                audio_transcription=self.current_audio_text
            )

            # 准备批次数据并移动到指定设备
            batch = built["batch"].to(self.device)

            # 模型推理（不计算梯度，节省内存）
            with torch.no_grad():
                gen = self.model.generate(
                    **batch,
                    max_new_tokens=self.eval_config["max_new_tokens"],  # 最大新生成 token 数
                )

            # 提取模型生成的部分（去除输入 prompt 部分）
            trimmed = gen[:, batch["input_ids"].shape[1]:]

            # 解码生成的文本
            pred = self.processor.batch_decode(
                trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]

            # 清除可能的错误信息
            self.current_error = None
            return pred
        except Exception as e:
            # 获取完整的错误堆栈信息
            error_type = type(e).__name__
            error_msg = str(e)
            error_traceback = traceback.format_exc()
            
            # 构建详细的错误信息
            detailed_error = (
                f"__error__: VideoID={sample.video_id}\n"
                f"  Error Type: {error_type}\n"
                f"  Error Message: {error_msg}\n"
                f"  Video Path: {sample.video_path}\n"
                f"  Traceback:\n{error_traceback}"
            )
            
            self.current_error = detailed_error
            return None

    def _process_all_samples(self):
        """处理所有样本
        
        遍历验证集中的所有样本，逐个进行模型推理，
        并将结果保存到文件和内存列表中。

        处理流程：
            1. 显示进度条（包含实验名称）
            2. 对每个样本调用 _process_one_sample
            3. 收集真实标签和预测标签
            4. 写入输出文件
            5. 清理 GPU 缓存（防止显存溢出）
        """
        # 获取进度条描述（显示当前实验名称）
        desc = self._get_experiment_name()

        for idx, sample in enumerate(tqdm(self.samples, desc=desc, dynamic_ncols=True), start=1):
            pred = self._process_one_sample(sample)

            # 存储结果（用于后续计算评估指标）
            self.y_true.append(sample.label)
            self.y_pred.append(pred)
            # 写入输出文件
            self._write_output(self.output_file, idx, sample, pred)
            # 清理GPU缓存（释放不再使用的显存）
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # 关闭输出文件
        if self.output_file:
            self.output_file.close()

    def _save_results(self):
        """保存预测结果到 CSV 文件

        将预测结果保存为 CSV 格式，便于后续分析和可视化。
        仅保存 video_id、true_label、pred_label 三个基本列。
        （如需音频转录文本，使用独立的补丁脚本从 model_outputs.jsonl 添加）
        """
        # 保存预测结果到CSV
        preds_path = self.run_dir / "predictions.csv"
        with preds_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["video_id", "true_label", "pred_label"])
            for sample, pred in zip(self.samples, self.y_pred, strict=True):
                writer.writerow([sample.video_id, sample.label, pred])

    def _compute_metrics(self) -> Dict[str, Any]:
        """计算评测指标
        
        基于真实标签和预测标签计算多项评估指标。
        
        Returns:
            Dict[str, Any]: 评测指标字典，通常包含：
                - accuracy: 准确率
                - f1_score: F1 分数（宏平均）
                - precision: 精确率
                - recall: 召回率
                - confusion_matrix: 混淆矩阵
                - confusion_labels: 类别标签列表
        """
        return compute_metrics(self.y_true, self.y_pred, self.db.label_names)

    def _save_metrics_and_visualization(self, metrics: Dict[str, Any]):
        """保存指标和可视化结果
        
        将评估结果保存到多个文件中，包括：
        - summary.json: 运行摘要（实验配置和主要指标）
        - metrics.json: 详细指标数据
        - confusion_matrix.png: 混淆矩阵可视化图片
        
        Args:
            metrics: 评测指标字典（由 _compute_metrics 返回）
        """
        # 保存运行摘要
        summary_data = {
            "experiment": self._get_experiment_name(),
            "models": self.args.model,
            "n_samples": len(self.samples),
            "video": self.eval_config["video"],
            "metrics": metrics,
            "outputs_note": self._get_outputs_note(),
        }

        # 如果使用了适配器（LoRA），记录适配器路径
        if self.args.adapter:
            summary_data["adapter"] = self.args.adapter

        save_run_summary(self.run_dir, summary_data)

        # 保存评测指标到JSON文件（便于程序读取和比较）
        with (self.run_dir / "metrics.json").open("w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)

        # 绘制混淆矩阵（直观展示各类别的预测情况）
        plot_confusion_matrix(
            metrics["confusion_matrix"],
            metrics["confusion_labels"],
            self.run_dir / "confusion_matrix.png",
            title=self._get_confusion_matrix_title(),
        )

    def _get_outputs_note(self) -> str:
        """获取输出说明"""
        return "逐条模型原文见 model_outputs.jsonl；表格见 predictions.csv"

    def _get_confusion_matrix_title(self) -> str:
        """获取混淆矩阵标题
        """
        experiment_name = {
            1: "Exp1 baseline (pred vs true)",
            2: "Exp2 baseline (video + audio) (pred vs true)",
            3: "Exp3 LoRA-Fine-tune(Video Only)",
            4: "Exp4 LoRAFine-tune(Video + Audio)",
            5: "Exp5 fine-tuned (video only) (pred vs true)",
            6: "Exp6 fine-tuned (video + audio) (pred vs true)",
        }

        return experiment_name[self.exp_id]

    def processor_inputs_single(self,
                                video_path: str,
                                for_training: bool = False,
                                assistant_label: str = None,
                                audio_transcription: str = None,
                                ) -> Dict[str, Any]:
        """构建处理器输入
        
        为 Qwen3-VL 模型构建输入批次，支持推理和训练两种模式。
        
        Args:
            video_path: 视频文件路径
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
        # 构建用户消息（包含视频、提示词和可选的音频转录）
        video = self.eval_config["video"]
        user_msgs = build_user_messages(video_path, self.db.label_names, video["num_frames"], audio_transcription)

        # 应用聊天模板并处理视频

        batch = self.processor.apply_chat_template(
            user_msgs,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )

        return {"batch": batch, "user_token_len": None}
