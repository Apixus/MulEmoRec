"""
MER（Multimodal Emotion Recognition）项目主入口脚本

功能说明：
    本脚本是短视频情感分析项目的命令行接口（CLI）主入口，负责：
    1. 解析命令行参数或提供交互式菜单
    2. 加载配置文件（基础配置、训练配置）
    3. 验证参数有效性
    4. 调度并执行指定的实验（基线评测、LoRA微调、微调后评测）
    5. 输出实验结果摘要

支持的实验类型：
    - 实验1：基线评测（零样本，仅视频帧）
    - 实验2：基线评测（视频帧 + Whisper音频转写）
    - 实验3：LoRA微调（仅视频帧）
    - 实验4：LoRA微调（视频帧 + Whisper音频转写）
    - 实验5：微调后评测（仅视频帧，使用实验3/4训练的adapter）
    - 实验6：微调后评测（视频帧 + 音频，使用实验3/4训练的adapter）

使用示例：
    # 非交互模式：直接指定实验编号
    python src/main.py --exp 3
    
    # 交互模式：省略 --exp 参数，显示中文菜单
    python src/main.py
    
    # 覆盖默认配置
    python src/main.py --exp 3 --epochs 5 --max-train-samples 100

注意事项：
    - 配置文件优先级：命令行参数 > YAML配置文件 > 代码默认值
    - 实验5和6必须指定 --adapter 参数（LoRA适配器路径）
    - 所有输出结果保存在 outputs/ 目录下，按实验名称和时间戳组织
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, Dict, Tuple, Any
import yaml

# 计算项目根目录路径
# _ROOT: 当前脚本所在目录 (src/)
# PROJECT_ROOT: 项目根目录 (MulEmoRec/)
_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = _ROOT.parent

# 将项目根目录添加到 Python 模块搜索路径
# 确保可以正确导入 src/ 下的模块
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 导入项目工具函数和实验执行函数
from src.utils import load_yaml_config
from experiments.baseline import run_baseline
from experiments.run_training import run_training


class CLIManager:
    """命令行接口管理器：负责参数解析、实验选择和验证
    
    该类封装了完整的命令行交互流程：
    1. 加载配置文件（base_config.yaml 和 train_config.yaml）
    2. 解析命令行参数或提供交互式菜单
    3. 验证参数的有效性和完整性
    4. 打印配置摘要供用户确认
    
    属性：
        VALID_EXPERIMENTS: 有效的实验编号集合 {1, 2, 3, 4, 5, 6}
        AUDIO_EXPERIMENTS: 需要音频数据的实验编号集合 {5, 6}
        base_config: 基础配置字典，包含模型路径、数据路径等
        train_config: 训练配置字典，包含超参数、视频处理参数等
        args: 解析后的命令行参数对象
        exp_id: 选定的实验编号
    """

    # 定义有效的实验编号范围
    VALID_EXPERIMENTS = {1, 2, 3, 4, 5, 6}
    
    # 定义需要使用音频数据的实验（实验5和6需要加载LoRA adapter）
    AUDIO_EXPERIMENTS = {5, 6}

    def __init__(self) -> None:
        """初始化CLI管理器
        
        执行步骤：
        1. 加载基础配置文件（模型路径、数据路径等）
        2. 加载训练配置文件（超参数、视频处理参数等）
        3. 解析命令行参数
        4. 获取实验编号（命令行参数或交互式输入）
        """
        # 加载基础配置文件，提取 "base" 键下的配置项
        self.base_config = load_yaml_config("../configs/base_config.yaml", key="base")
        
        # 加载训练配置文件，提取 "train" 键下的配置项
        self.train_config = load_yaml_config("../configs/train_config.yaml", key="train")
        
        # 解析命令行参数（如果未提供则进入交互模式）
        self.args: argparse.Namespace = self._parse_arguments()
        
        # 获取实验编号（可能为None，表示用户退出或输入无效）
        self.exp_id: int | None = self._get_exp_id()

    def _parse_arguments(self) -> argparse.Namespace:
        """解析命令行参数
        
        支持两种运行模式：
        1. 非交互模式：通过命令行参数指定所有配置
        2. 交互模式：省略 --exp 参数，显示中文菜单让用户选择
        
        参数说明：
            --exp: 实验编号（1-6），不指定则进入交互菜单
            --model: Qwen3-VL模型路径，默认使用2B版本
            --video-dir: 视频数据目录路径
            --labels-json: 标签JSON文件路径
            --output-root: 输出根目录（其下自动创建runs/子目录）
            --num-frames: 视频采样帧数，从train_config.yaml读取默认值
            --max-eval-samples: 限制评测样本数量（用于快速测试）
            --max-train-samples: 限制训练样本数量（用于快速测试）
            --epochs: 训练轮数，从train_config.yaml读取默认值
            -v/--verbose:  verbose模式，打印每条样本的模型原始输出
            --adapter: LoRA适配器路径（实验5和6必需）
        
        Returns:
            argparse.Namespace: 解析后的命令行参数对象，可通过属性访问各参数值
        """
        parser = argparse.ArgumentParser(
            description="MER 实验入口：选 --exp 非交互运行；省略则出现中文菜单。",
        )

        parser.add_argument(
            "--exp",
            type=int,
            default=None,
            help="实验编号：1=基线评测(仅视频)，2=基线评测(视频+音频)，3=LoRA训练(仅视频)，"
                 "4=LoRA训练(视频+音频)，5=微调后评测(仅视频)，6=微调后评测(视频+音频)。"
                 "不写本参数则进入交互菜单。",
        )
        parser.add_argument(
            "--model",
            type=str,
            default=self.base_config["model_qwen3_vl_2b"],
            help="Qwen3-VL 模型目录（默认 2B）",
        )
        parser.add_argument(
            "--video-dir",
            type=str,
            default=self.base_config["video_dir"],
            help="视频目录",
        )
        parser.add_argument(
            "--labels-json",
            type=str,
            default=self.base_config["labels_json"],
            help="标签 JSON 路径",
        )
        parser.add_argument(
            "--output-root",
            type=str,
            default=self.base_config["output_root"],
            help="输出根目录（其下 runs/）",
        )
        parser.add_argument(
            "--num-frames",
            type=int,
            default=self.train_config['video']['num_frames'],
            help="视频采样帧数，对应 videos_kwargs 的 num_frames（同时 fps=None）",
        )
        parser.add_argument(
            "--max-eval-samples",
            type=int,
            default=None,
            help="仅评测前 K 条（实验1、2、5、6）",
        )
        parser.add_argument(
            "--max-train-samples",
            type=int,
            default=None,
            help="仅训练前 K 条（实验3、4）",
        )
        parser.add_argument(
            "--epochs",
            type=int,
            default=self.train_config['num_epochs'],
            help="训练轮数（实验3、4）",
        )
        parser.add_argument(
            "-v",
            "--verbose",
            action="store_true",
            help="每条样本在终端打印模型原始输出（样本多时会刷屏）",
        )
        parser.add_argument(
            "--adapter",
            type=str,
            default=None,
            help="LoRA adapter 目录路径（实验5、6）",
        )

        return parser.parse_args()

    @staticmethod
    def _show_menu() -> None:
        """显示交互式菜单
        
        当用户未通过 --exp 参数指定实验编号时，调用此方法显示美观的中文菜单。
        菜单使用Unicode框线字符绘制，提供清晰的视觉分隔。
        
        菜单选项：
            1-6: 对应6个不同的实验
            0: 退出程序
        
        注意：
            这是一个静态方法，不需要访问实例属性
        """
        menu_text = """
        ╔══════════════════════════════════════════════════════════════╗
        ║  MER — 短视频情感分析(Qwen3-VL + LoRA)                       ║
        ╠══════════════════════════════════════════════════════════════╣
        ║  1  实验1: 基线评测(零样本，仅视频帧)                        ║
        ║  2  实验2: 基线 + 音频转文本(Whisper)                        ║
        ║  3  实验3: LoRA 微调(仅视频帧)                               ║
        ║  4  实验4: LoRA + 音频转文本                                 ║
        ║  5  实验5: 微调后评测(仅视频帧)                              ║
        ║  6  实验6: 微调后评测(视频+音频)                             ║
        ║  0  退出                                                     ║
        ╚══════════════════════════════════════════════════════════════╝
        """
        print(menu_text)

    def _get_exp_id(self) -> int | None:
        """获取实验编号，支持命令行参数或交互式输入
        
        优先级逻辑：
        1. 如果命令行提供了 --exp 参数，直接返回该值
        2. 否则显示交互式菜单，等待用户输入
        3. 处理用户输入的异常情况（EOF、无效数字等）
        
        Returns:
            int | None: 
                - 有效的实验编号（1-6）
                - 0 表示用户选择退出
                - None 表示输入无效或遇到EOF错误
        
        异常处理：
            - EOFError: 标准输入流结束（如管道输入结束时）
            - ValueError: 用户输入无法转换为整数
        """
        # 优先使用命令行参数
        if self.args.exp is not None:
            return self.args.exp

        # 显示交互式菜单
        self._show_menu()
        
        # 尝试读取并解析用户输入
        try:
            raw = input("请输入实验编号 (0-6): ").strip()
            return int(raw)
        except (EOFError, ValueError):
            # EOFError: 输入流意外结束（如Ctrl+D或管道断开）
            # ValueError: 输入内容无法转换为整数（如字母、空字符串）
            print("输入无效，已退出。")
            return None

    def validate(self) -> bool:
        """验证参数有效性
        
        执行以下验证检查：
        1. 实验编号是否为None（用户退出或输入无效）
        2. 实验编号是否为0（用户主动退出）
        3. 实验编号是否在有效范围内（1-6）
        4. 实验5和6是否指定了 --adapter 参数
        
        Returns:
            bool: 
                - True: 参数验证通过，可以继续执行
                - False: 参数验证失败，应终止程序
        
        错误处理策略：
            - 对于可恢复的错误（如输入0），打印友好提示后返回False
            - 对于严重错误（如无效实验编号），打印错误信息后返回False
        """
        # 检查实验编号是否存在
        if self.exp_id is None:
            return False

        # 用户选择退出
        if self.exp_id == 0:
            print("再见。")
            return False

        # 检查实验编号是否在有效范围内
        if self.exp_id not in self.VALID_EXPERIMENTS:
            print(f"错误：无效的实验编号 {self.exp_id}，有效范围为 0-6")
            return False

        # 检查实验5和6是否提供了必需的adapter参数
        if self.exp_id in self.AUDIO_EXPERIMENTS and not self.args.adapter:
            print("错误：实验5和6需要指定 --adapter 参数（LoRA adapter 目录路径）")
            return False

        return True

    def print_config_summary(self) -> None:
        """打印配置摘要
        
        在实验开始前，向用户展示当前使用的完整配置信息，便于：
        1. 确认配置是否正确
        2. 复现实验时参考
        3. 调试问题时排查
        
        输出内容包括：
        - 基本信息：实验编号、模型路径、数据路径、输出目录
        - 视频参数：采样帧数
        - 实验特定参数：
          * 评测实验（1,2,5,6）：评测样本数量
          * 训练实验（3,4）：训练样本数量、训练轮数
          * 音频实验（5,6）：Adapter路径
        
        注意：
            该方法应在参数验证通过后调用
        """
        print("\n=== 实验配置 ===")
        print(f"实验编号: {self.exp_id}")
        print(f"模型路径: {self.args.model}")
        print(f"视频目录: {self.args.video_dir}")
        print(f"标签文件: {self.args.labels_json}")
        print(f"输出根目录: {self.args.output_root}")
        print(f"视频帧数: {self.args.num_frames}")

        # 定义实验类型分类
        eval_experiments = {1, 2, 5, 6}  # 评测类实验
        train_experiments = {3, 4}       # 训练类实验

        # 如果是评测实验，显示评测样本数量
        if self.exp_id in eval_experiments:
            samples = self.args.max_eval_samples
            print(f"评测样本数: {'全部' if samples is None else samples}")

        # 如果是训练实验，显示训练相关参数
        if self.exp_id in train_experiments:
            samples = self.args.max_train_samples
            print(f"训练样本数: {'全部' if samples is None else samples}")
            print(f"训练轮数: {self.args.epochs}")

        # 如果使用音频模态，显示Adapter路径
        if self.exp_id in self.AUDIO_EXPERIMENTS:
            print(f"Adapter路径: {self.args.adapter}")

        print("================\n")


class ExperimentManager:
    """管理实验的配置和执行
    
    该类负责根据实验编号调度相应的实验函数，并处理实验结果的输出。
    
    工作流程：
    1. 根据实验编号查找对应的实验函数和配置
    2. 调用实验函数执行实验
    3. 捕获并打印实验结果摘要
    
    属性：
        args: 命令行参数对象，传递给实验函数
        exp_id: 实验编号
        out: 实验执行结果字典（由实验函数返回）
    
    设计模式：
        使用策略模式（Strategy Pattern），通过映射表选择不同的实验执行策略
    """

    def __init__(self, experiment_id: int, args: argparse.Namespace) -> None:
        """初始化实验管理器
        
        Args:
            experiment_id: 实验编号（1-6），决定执行哪个实验
            args: 命令行参数对象，包含所有运行时配置
        
        """
        self.args = args
        self.exp_id = experiment_id
        self.out = None  # 实验结果将在run()方法中赋值

    def _get_experiment_config(self) -> Dict[int, Tuple[Callable, bool, str]]:
        """获取实验配置映射表
        
        建立实验编号到实验函数的映射关系，每个实验配置包含三个要素：
        1. 实验函数：实际执行实验的可调用对象
        2. 训练标志：布尔值，标识该实验是否为训练任务
        3. 实验名称：人类可读的实验描述，用于进度显示
        
        映射关系：
            实验1 → run_baseline (基线评测，仅视频)
            实验2 → run_baseline (基线评测，视频+音频)
            实验3 → run_training (LoRA微调，仅视频)
            实验4 → run_training (LoRA微调，视频+音频)
            实验5 → run_baseline (微调后评测，仅视频)
            实验6 → run_baseline (微调后评测，视频+音频)
        
        注意：
            - 实验1/2/5/6都使用run_baseline，但通过args.exp区分具体行为
            - 实验3/4都使用run_training，同样通过args.exp区分
        
        Returns:
            Dict[int, Tuple[Callable, bool, str]]: 
                键：实验编号（int）
                值：三元组（实验函数, 是否训练, 实验名称）
        """
        return {
            1: (run_baseline, False, "基线评测（仅视频）"),
            2: (run_baseline, False, "基线评测（视频+音频）"),
            3: (run_training, True, "LoRA 微调（仅视频）"),
            4: (run_training, True, "LoRA 微调（视频+音频）"),
            5: (run_baseline, False, "微调后评测（仅视频）"),
            6: (run_baseline, False, "微调后评测（视频+音频）"),
        }

    def _print_results(self) -> None:
        """打印实验结果摘要
        
        根据实验类型输出不同的结果信息：
        
        通用信息（所有实验）：
            - 结果目录路径：包含所有输出文件的目录
        
        评测实验特有（实验1,2,5,6）：
            - 准确率：整体分类准确率
            - 模型原文输出：JSONL格式的逐条预测结果
            - 结果表格：CSV格式的汇总表格
        
        训练实验特有（实验3,4）：
            - Adapter目录：保存LoRA适配器权重的目录
        
        输出示例：
            完成。
              结果目录: outputs/Exp3_LoRA-Fine-tune(Video Only)/20260503_120000
              准确率: 0.75
              模型原文输出: outputs/.../model_outputs.jsonl
              结果表格 (CSV): outputs/.../predictions.csv
              Adapter 目录: outputs/.../adapter
        """
        print("\n完成。")
        print(f"  结果目录: {self.out['run_dir']}")

        # 如果结果中包含评估指标（评测实验）
        if "metrics" in self.out:
            print(f"  准确率: {self.out['metrics']['accuracy']}")
            run_dir = Path(self.out["run_dir"])
            print(f"  模型原文输出: {run_dir / 'model_outputs.jsonl'}")
            print(f"  结果表格 (CSV): {run_dir / 'predictions.csv'}")

        # 如果结果中包含adapter目录（训练实验）
        if "adapter_dir" in self.out:
            print(f"  Adapter 目录: {self.out['adapter_dir']}")

    def run(self) -> None:
        """执行指定实验
        
        这是实验管理器的核心方法，负责：
        1. 查找实验配置（函数、标志、名称）
        2. 验证实验函数的有效性
        3. 调用实验函数并传递参数
        4. 打印实验结果摘要
        
        执行流程：
            开始实验 → 查找配置 → 调用实验函数 → 打印结果
        
        异常处理：
            - 如果实验编号无效（不在映射表中），抛出ValueError
        
        注意：
            - 实验函数接收两个参数：args（命令行参数）和exp_id（实验编号）
            - 实验函数返回一个字典，包含run_dir和其他实验特定信息
        """
        # 获取实验配置映射表
        experiment_configs = self._get_experiment_config()
        
        # 查找当前实验编号对应的配置
        experiment_func, is_training, exp_name = experiment_configs.get(self.exp_id)

        # 验证实验函数是否存在
        if not experiment_func:
            raise ValueError(f"无效的实验编号：{self.exp_id}")

        # 打印实验开始信息
        print(f"开始实验 {self.exp_id}: {exp_name}…")
        
        # 执行实验函数，传入命令行参数和实验编号
        # 实验函数会返回包含结果目录等信息的字典
        self.out = experiment_func(self.args, self.exp_id)
        
        # 打印实验结果摘要
        self._print_results()


def main() -> None:
    """主函数：处理命令行参数并运行实验
    
    这是整个程序的入口点，协调CLI管理器和实验管理器的工作流程：
    
    执行步骤：
    1. 创建CLI管理器实例（加载配置、解析参数）
    2. 验证参数有效性
    3. 打印配置摘要（如果验证通过）
    4. 创建实验管理器实例
    5. 执行实验
    
    退出码说明：
    - 0: 正常退出（包括用户主动选择退出）
    - 1: 异常退出（参数验证失败且非用户主动退出）
    
    示例：
        $ python src/main.py --exp 3
        # 执行实验3：LoRA微调（仅视频）
        
        $ python src/main.py
        # 进入交互模式，显示菜单让用户选择
    """
    # 创建CLI管理器，加载配置并解析参数
    cli = CLIManager()

    # 验证参数有效性
    # 如果验证失败，根据情况选择退出码：
    # - exp_id为None：异常退出（码1）
    # - exp_id为0或其他：正常退出（码0）
    if not cli.validate():
        sys.exit(1 if cli.exp_id is None else 0)

    # 打印配置摘要，供用户确认
    cli.print_config_summary()
    
    # 创建实验管理器并执行实验
    exp_manager = ExperimentManager(cli.exp_id, cli.args)
    exp_manager.run()


if __name__ == "__main__":
    """程序入口点
    
    当脚本被直接执行时（而非作为模块导入），调用main()函数。
    
    使用方式：
        python src/main.py [options]
    
    注意：
        不要在其他模块中直接导入并执行此脚本，应该导入具体的实验函数
    """
    main()
