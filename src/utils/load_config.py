import yaml
from pathlib import Path
from typing import Any, Dict, Optional


def load_yaml_config(config_path: str | Path, key: Optional[str] = None) -> Dict[str, Any]:
    """加载 YAML 配置文件

    Args:
        config_path: YAML 配置文件路径（支持相对路径和绝对路径）
        key: 可选的配置键名，如果提供则返回该键对应的值

    Returns:
        配置字典或指定键的配置值

    Raises:
        FileNotFoundError: 配置文件不存在
        yaml.YAMLError: YAML 解析错误
        KeyError: 指定的键不存在
    """
    config_path = Path(config_path)

    # 如果是相对路径，尝试多种可能的位置
    if not config_path.is_absolute():
        # 首先尝试原始相对路径
        if config_path.exists():
            final_path = config_path
        else:
            # 获取项目根目录（src 的父目录）
            project_root = Path(__file__).resolve().parent.parent.parent

            # 尝试在 configs 目录下查找（假设传入的是文件名或相对于 configs 的路径）
            configs_dir = project_root / "configs"
            alt_path = configs_dir / config_path.name

            if alt_path.exists():
                final_path = alt_path
            else:
                # 如果还是找不到，使用原始路径以便报错时显示正确的路径
                final_path = config_path
    else:
        final_path = config_path

    if not final_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {final_path}")

    with open(final_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if key is not None:
        if key not in config:
            raise KeyError(f"配置文件中未找到键: {key}")
        return config[key]

    return config


if __name__ == "__main__":
    lora = load_yaml_config("../../configs/lora_config.yaml", "lora")
    print(type(lora["target_modules"]))
