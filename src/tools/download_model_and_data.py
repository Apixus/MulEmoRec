# ============================================================================
# 模型和数据集下载管理器
# 功能：支持从多个源（Hugging Face、ModelScope、HF Mirror）下载模型和数据集
# 特性：自动网络检测、智能降级、交互式菜单
# ============================================================================

import os
import sys
from typing import Optional, Dict, List
from pathlib import Path
import logging
import urllib.request


class ModelDownloader:
    """模型和数据集下载管理器

    支持从 Hugging Face、ModelScope 和 HF Mirror 下载模型和数据集。
    提供自动降级机制：Hugging Face 官方 -> ModelScope -> HF Mirror
    
    主要特性：
        - 多源下载支持（官方源、镜像源、国内源）
        - 自动网络连通性检测
        - 智能跳过不可达的下载源
        - 交互式命令行菜单
        - 下载结果缓存，避免重复检测
    """

    def __init__(self):
        """初始化下载管理器
        
        执行以下初始化操作：
            1. 确定项目根目录路径
            2. 配置可下载的资源列表（包含仓库ID、保存路径等）
            3. 设置 Hugging Face Token（用于解除限流）
            4. 配置日志级别
            5. 初始化网络连通性缓存
        """
        # 获取项目根目录（假设脚本在 src/tools/ 下）
        self.project_root = Path(__file__).parent.parent.parent

        # 定义可下载的资源列表
        # 每个资源包含：名称、类型、Hugging Face 仓库ID、ModelScope 仓库ID（可选）、保存路径
        self.resources = {
            "1": {
                "name": "Qwen3-VL-2B-Instruct",
                "type": "model",
                "hf_repo_id": "Qwen/Qwen3-VL-2B-Instruct",
                "ms_repo_id": "Qwen/Qwen3-VL-2B-Instruct",
                "save_dir": str(self.project_root / "models" / "qwen3-vl-2b-instruct")
            },
            "2": {
                "name": "Qwen3-ASR-1.7B",
                "type": "model",
                "hf_repo_id": "Qwen/Qwen3-ASR-1.7B",
                "ms_repo_id": "Qwen/Qwen3-ASR-1.7B",
                "save_dir": str(self.project_root / "models" / "qwen3-asr-1.7b")
            },
            "3": {
                "name": "eMotions Dataset",
                "type": "dataset",
                "hf_repo_id": "Conna/eMotions",
                "ms_repo_id": None,  # 仅 Hugging Face 可用
                "save_dir": str(self.project_root / "data" / "eMotions")
            }
        }

        # HF Token (用于解除限流)
        # 优先从环境变量读取，若未设置则使用默认 Token
        self.hf_token = os.environ.get("HF_TOKEN", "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")

        # 抑制 ModelScope 的详细日志输出
        # 设置为 WARNING 级别，只显示警告和错误信息
        logging.getLogger("modelscope").setLevel(logging.WARNING)

        # 网络连通性缓存
        # 用于存储各下载源的连通性检测结果，避免重复检测
        self._connectivity_cache = {}

    def _check_huggingface_connectivity(self, timeout: int = 5) -> bool:
        """检查 Hugging Face 官方源的连通性
        
        通过发送 HEAD 请求检测是否能够访问 Hugging Face 官网。
        检测结果会被缓存，后续调用直接返回缓存结果。
        
        Args:
            timeout: 超时时间（秒），默认 5 秒。超过此时间视为不可达
            
        Returns:
            bool: 是否可连通
                - True: 可以访问 Hugging Face 官网
                - False: 无法访问（网络问题、防火墙、DNS 等）
                
        Note:
            使用 HEAD 请求而非 GET 请求，只检测连通性而不下载数据，提高效率
        """
        # 检查缓存中是否已有检测结果
        if "huggingface_official" in self._connectivity_cache:
            return self._connectivity_cache["huggingface_official"]

        try:
            # 尝试连接 Hugging Face 官网
            url = "https://huggingface.co"
            req = urllib.request.Request(url, method='HEAD')
            urllib.request.urlopen(req, timeout=timeout)
            self._connectivity_cache["huggingface_official"] = True
            return True
        except Exception as e:
            # 捕获所有异常（超时、连接拒绝、DNS 解析失败等）
            self._connectivity_cache["huggingface_official"] = False
            return False

    def _check_hf_mirror_connectivity(self, timeout: int = 5) -> bool:
        """检查 HF Mirror 镜像源的连通性
        
        检测是否能够访问 HF Mirror（https://hf-mirror.com）。
        HF Mirror 是 Hugging Face 的国内镜像源，适用于网络受限环境。
        
        Args:
            timeout: 超时时间（秒），默认 5 秒
            
        Returns:
            bool: 是否可连通
                - True: 可以访问 HF Mirror
                - False: 无法访问
                
        Note:
            检测结果会被缓存，避免在同一会话中重复检测
        """
        # 检查缓存中是否已有检测结果
        if "hf_mirror" in self._connectivity_cache:
            return self._connectivity_cache["hf_mirror"]

        try:
            # 尝试连接 HF Mirror
            url = "https://hf-mirror.com"
            req = urllib.request.Request(url, method='HEAD')
            urllib.request.urlopen(req, timeout=timeout)
            self._connectivity_cache["hf_mirror"] = True
            return True
        except Exception as e:
            # 捕获所有异常
            self._connectivity_cache["hf_mirror"] = False
            return False

    def _check_modelscope_connectivity(self, timeout: int = 5) -> bool:
        """检查 ModelScope 的连通性
        
        检测是否能够访问 ModelScope（魔搭社区，https://www.modelscope.cn）。
        ModelScope 是阿里巴巴推出的模型开放平台，提供国内高速下载服务。
        
        Args:
            timeout: 超时时间（秒），默认 5 秒
            
        Returns:
            bool: 是否可连通
                - True: 可以访问 ModelScope
                - False: 无法访问或未安装 modelscope 库
                
        Note:
            即使网络可达，如果未安装 modelscope 库，下载仍会失败
        """
        # 检查缓存中是否已有检测结果
        if "modelscope" in self._connectivity_cache:
            return self._connectivity_cache["modelscope"]

        try:
            # 尝试连接 ModelScope
            url = "https://www.modelscope.cn"
            req = urllib.request.Request(url, method='HEAD')
            urllib.request.urlopen(req, timeout=timeout)
            self._connectivity_cache["modelscope"] = True
            return True
        except Exception as e:
            # 捕获所有异常
            self._connectivity_cache["modelscope"] = False
            return False

    def _download_from_huggingface_official(self, repo_id: str, save_path: str,
                                            repo_type: str = "model") -> bool:
        """从 Hugging Face 官方源下载（不使用镜像）

        直接从 Hugging Face 官方服务器（huggingface.co）下载模型或数据集。
        下载前会临时清除 HF_ENDPOINT 环境变量，确保使用官方源。
        
        Args:
            repo_id: 仓库ID，格式为 "组织名/仓库名"
                例如："Qwen/Qwen3-VL-2B-Instruct"
            save_path: 本地保存路径（绝对路径或相对路径）
            repo_type: 仓库类型
                - "model": 模型仓库（默认）
                - "dataset": 数据集仓库
                
        Returns:
            bool: 下载是否成功
                - True: 下载成功
                - False: 下载失败（网络错误、认证失败、仓库不存在等）
                
        Note:
            - 下载前会临时移除 HF_ENDPOINT 环境变量
            - 下载完成后会恢复之前的环境变量设置
            - 使用 self.hf_token 进行身份验证（如已设置）
        """
        try:
            print(f"  → 尝试从 Hugging Face 官方源下载...")

            # 临时清除镜像设置，使用官方源
            # pop 方法会移除键并返回其值，如果键不存在则返回 None
            old_endpoint = os.environ.pop("HF_ENDPOINT", None)

            from huggingface_hub import snapshot_download
            snapshot_download(
                repo_id=repo_id,
                repo_type=repo_type if repo_type == "dataset" else None,
                local_dir=save_path,
                token=self.hf_token if self.hf_token else None
            )

            # 恢复之前的镜像设置
            # 如果之前有设置 HF_ENDPOINT，则恢复它
            if old_endpoint:
                os.environ["HF_ENDPOINT"] = old_endpoint

            print(f"  ✓ 从 Hugging Face 官方源下载成功")
            return True

        except Exception as e:
            # 捕获所有异常并打印错误信息
            # 常见错误：SSL 证书错误、连接超时、权限不足等
            print(f"  ✗ Hugging Face 官方源下载失败: {str(e)}")
            return False

    def _download_from_modelscope(self, repo_id: str, save_path: str) -> bool:
        """从 ModelScope 下载（需要安装 modelscope）

        从阿里云 ModelScope（魔搭社区）下载模型。
        ModelScope 是国内领先的模型开放平台，提供高速国内下载服务。
        
        Args:
            repo_id: ModelScope 仓库ID
                例如："Qwen/Qwen3-VL-2B-Instruct"
            save_path: 本地保存路径（会自动转换为绝对路径）
            
        Returns:
            bool: 下载是否成功
                - True: 下载成功
                - False: 下载失败（未安装 modelscope、网络错误等）
                
        Raises:
            ImportError: 如果未安装 modelscope 库
            
        Note:
            - 下载进度条输出会被重定向，避免刷屏
            - 只显示简洁的开始和完成提示
            - 需要预先安装 modelscope：pip install modelscope
        """
        try:
            from modelscope import snapshot_download as ms_snapshot_download
            import sys
            import io
            from contextlib import redirect_stdout, redirect_stderr

            print(f"  → 尝试从 ModelScope 下载...")
            print(f"  ℹ 正在下载，请稍候（大文件可能需要较长时间）...", end='', flush=True)

            # 确保使用绝对路径
            # ModelScope 对相对路径的处理可能与预期不同
            abs_save_path = os.path.abspath(save_path)

            # 重定向输出以抑制 ModelScope 的进度条刷屏
            # ModelScope 默认会显示详细的下载进度，可能导致输出混乱
            old_stdout = sys.stdout
            old_stderr = sys.stderr

            try:
                # 将标准输出和标准错误重定向到内存缓冲区
                sys.stdout = io.StringIO()
                sys.stderr = io.StringIO()

                ms_snapshot_download(
                    model_id=repo_id,
                    local_dir=abs_save_path
                )
            finally:
                # 无论成功或失败，都要恢复标准输出
                # 使用 finally 确保即使发生异常也能恢复
                sys.stdout = old_stdout
                sys.stderr = old_stderr

            # 清除之前的提示，显示完成状态
            # \r 回车符使光标回到行首，空格覆盖之前的文本
            print('\r' + ' ' * 60 + '\r', end='', flush=True)
            print(f"  ✓ 从 ModelScope 下载成功")
            return True

        except ImportError as e:
            # 处理导入错误（未安装 modelscope 或其他依赖）
            if "modelscope" in str(e):
                print(f"\n  ✗ ModelScope 未安装，请运行: pip install modelscope")
            else:
                print(f"\n  ✗ 缺少依赖: {str(e)}")
            return False
        except Exception as e:
            # 捕获其他异常（网络错误、权限问题等）
            print(f"\n  ✗ ModelScope 下载失败: {str(e)}")
            return False

    def _download_from_hf_mirror(self, repo_id: str, save_path: str,
                                 repo_type: str = "model") -> bool:
        """从 HF Mirror 镜像源下载

        从 HF Mirror（https://hf-mirror.com）下载模型或数据集。
        HF Mirror 是 Hugging Face 的国内镜像，适用于网络受限环境。
        
        Args:
            repo_id: 仓库ID，格式为 "组织名/仓库名"
            save_path: 本地保存路径
            repo_type: 仓库类型
                - "model": 模型仓库（默认）
                - "dataset": 数据集仓库
                
        Returns:
            bool: 下载是否成功
                - True: 下载成功
                - False: 下载失败
                
        Note:
            - 下载前会设置 HF_ENDPOINT 环境变量为镜像地址
            - 该设置会影响当前进程的所有后续 huggingface_hub 调用
            - 使用 self.hf_token 进行身份验证（如已设置）
        """
        try:
            print(f"  → 尝试从 HF Mirror 镜像下载...")

            # 设置镜像源
            # HF_ENDPOINT 是 huggingface_hub 库识别的环境变量
            os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

            from huggingface_hub import snapshot_download
            snapshot_download(
                repo_id=repo_id,
                repo_type=repo_type if repo_type == "dataset" else None,
                local_dir=save_path,
                token=self.hf_token if self.hf_token else None
            )
            print(f"  ✓ 从 HF Mirror 下载成功")
            return True

        except Exception as e:
            # 捕获所有异常
            print(f"  ✗ HF Mirror 下载失败: {str(e)}")
            return False

    def download_resource(self, resource_key: str) -> bool:
        """下载指定资源（带自动降级机制）

        按照优先级顺序尝试从多个源下载资源：
            1. Hugging Face 官方源（优先，速度可能较慢）
            2. ModelScope（备选，仅适用于有 ModelScope 源的资源）
            3. HF Mirror 镜像（最后备选，国内高速）
        
        下载前会检测各源的 network 连通性，自动跳过不可达的源。
        
        Args:
            resource_key: 资源键名，对应 self.resources 字典的键
                - "1": Qwen3-VL-2B-Instruct 模型
                - "2": Qwen3-ASR-1.7B 模型
                - "3": eMotions 数据集
                
        Returns:
            bool: 下载是否成功
                - True: 至少一个源下载成功
                - False: 所有可用的源都下载失败
                
        """
        # 验证资源键名是否有效
        if resource_key not in self.resources:
            print(f"错误: 无效的资源键 '{resource_key}'")
            return False

        # 获取资源配置
        resource = self.resources[resource_key]
        name = resource["name"]
        repo_type = resource["type"]
        save_path = resource["save_dir"]

        # 打印下载任务信息
        print(f"\n{'=' * 60}")
        print(f"开始下载: {name}")
        print(f"类型: {repo_type}")
        print(f"保存路径: {save_path}")
        print(f"{'=' * 60}")

        # 确保保存目录存在
        # exist_ok=True 表示如果目录已存在不会报错
        os.makedirs(save_path, exist_ok=True)

        # 检测网络连通性
        # 分别检测三个下载源的可达性
        print("\n正在检测网络连通性...")
        hf_official_ok = self._check_huggingface_connectivity()
        ms_ok = self._check_modelscope_connectivity() if resource.get("ms_repo_id") else False
        hf_mirror_ok = self._check_hf_mirror_connectivity()

        # 打印检测结果
        print(f"  - Hugging Face 官方源: {'✓ 可连接' if hf_official_ok else '✗ 不可达'}")
        if resource.get("ms_repo_id"):
            print(f"  - ModelScope: {'✓ 可连接' if ms_ok else '✗ 不可达'}")
        print(f"  - HF Mirror: {'✓ 可连接' if hf_mirror_ok else '✗ 不可达'}")
        print()

        # 策略1: 如果 Hugging Face 官方源可连通，尝试下载
        # 官方源是首选，因为通常包含最新的版本
        if hf_official_ok:
            if self._download_from_huggingface_official(resource["hf_repo_id"], save_path, repo_type):
                return True
        else:
            print(f"  ⊘ 跳过 Hugging Face 官方源（网络不可达）")

        # 策略2: 如果有 ModelScope 源且可连通，尝试下载
        # ModelScope 是国内源，速度较快，但并非所有资源都有
        if resource.get("ms_repo_id"):
            if ms_ok:
                if self._download_from_modelscope(resource["ms_repo_id"], save_path):
                    return True
            else:
                print(f"  ⊘ 跳过 ModelScope（网络不可达）")

        # 策略3: 如果 HF Mirror 可连通，尝试下载
        # HF Mirror 是最后的备选方案
        if hf_mirror_ok:
            if self._download_from_hf_mirror(resource["hf_repo_id"], save_path, repo_type):
                return True
        else:
            print(f"  ⊘ 跳过 HF Mirror（网络不可达）")

        # 所有可用的下载源均失败
        print(f"\n✗ 所有可用的下载源均失败: {name}")
        return False

    def download_all(self) -> Dict[str, bool]:
        """下载所有资源

        依次下载 self.resources 中定义的所有资源。
        每个资源的下载相互独立，某个资源失败不影响其他资源。
        
        Returns:
            Dict[str, bool]: 每个资源的下载结果
                键：资源名称（如 "Qwen3-VL-2B-Instruct"）
                值：下载是否成功（True/False）
                
        """
        results = {}
        # 遍历所有资源，逐个下载
        for key in self.resources:
            success = self.download_resource(key)
            results[self.resources[key]["name"]] = success

        return results

    def show_menu(self) -> None:
        """显示交互式菜单
        
        启动一个循环的命令行交互界面，用户可以：
            - 选择单个资源进行下载
            - 下载所有资源
            - 查看已下载资源的状态
            - 退出程序
        
        菜单会持续显示，直到用户选择退出。
        
        Note:
            - 已下载的资源会在菜单中标记为 [✓]
            - 下载完成后会提示按回车继续，方便用户查看结果
        """
        while True:
            # 打印菜单头部
            print("\n" + "=" * 60)
            print("模型和数据集下载工具")
            print("=" * 60)

            # 打印可下载的资源列表
            print("\n可下载的资源:")
            for key, resource in self.resources.items():
                # 检查资源是否已下载（通过判断保存目录是否存在）
                status = "✓" if os.path.exists(resource["save_dir"]) else " "
                print(f"  [{status}] {key}. {resource['name']} ({resource['type']})")
                print(f"      保存路径: {resource['save_dir']}")

            # 打印操作选项
            print("\n选项:")
            print("  - 输入编号 (如: 1) 下载对应资源")
            print("  - 输入 'all' 下载全部资源")
            print("  - 输入 'q' 退出")
            print("=" * 60)

            # 获取用户输入
            choice = input("\n请选择: ").strip().lower()

            # 处理用户选择
            if choice == 'q':
                # 退出程序
                print("再见！")
                break
            elif choice == 'all':
                # 下载所有资源
                print("\n开始下载所有资源...")
                results = self.download_all()

                # 打印下载结果汇总
                print("\n" + "=" * 60)
                print("下载结果汇总:")
                print("=" * 60)
                for name, success in results.items():
                    status = "✓ 成功" if success else "✗ 失败"
                    print(f"  {status}: {name}")

                # 等待用户确认后继续
                input("\n按回车继续...")
            elif choice in self.resources:
                # 下载指定资源
                self.download_resource(choice)
                # 等待用户确认后继续
                input("\n按回车继续...")
            else:
                # 无效输入，提示重试
                print("无效选择，请重试")


def main():
    """主函数
    
    程序入口点，创建 ModelDownloader 实例并启动交互式菜单。
    
    Note:
        这是脚本的直接执行入口，当作为模块导入时不会执行
    """
    downloader = ModelDownloader()
    downloader.show_menu()


# 程序入口判断
# 只有直接运行此脚本时才会执行 main()
# 如果被其他脚本 import，则不会自动执行
if __name__ == "__main__":
    main()
