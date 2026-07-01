# MulEmoRec (MER): Multi-modal Short Video Emotion Recognition

基于 **Qwen3-VL** 和 **LoRA** 的多模态短视频情感分析系统。

## 情感类别

`Excitation` | `Fear` | `Neutral` | `Relaxation` | `Sadness` | `Tension`

## 环境配置

```bash
pip install -r requirements.txt
```

**硬件要求**：NVIDIA GPU（≥20GB 显存，推荐 24GB）、Python 3.10+

## 数据准备

按顺序执行以下脚本：

### 1. 下载模型与数据

```bash
# 使用huggingface需要配置HF_TOKEN
python src/tools/download_model_and_data.py
```

下载完成后修改 `configs/base_config.yaml` 中的路径配置：
- `model_qwen3_vl_2b`: Qwen3-VL-2B-Instruct 模型路径
- `model_qwen3_asr`：models/Qwen3-ASR-1.7B模型路径
- `video_dir`: 视频文件目录路径
- `labels_json`: 标签 JSON 文件路径

### 2. 解码视频文件

修改脚本中的 `input_path` 和 `output_dir` 后运行（建议使用绝对路径）。

```bash
python src/tools/extract_videos_from_parquet.py
```

## 快速开始

```bash
python src/main.py -v
```

根据终端提示选择实验编号，或使用命令行参数,示例：

```bash
# 实验1：零样本基线评测（仅视频）
python src/main.py --exp 1 --num-frames 8

# 实验3：LoRA微调（仅视频）
python src/main.py --exp 3 --num-frames 16 --epochs 6

# 实验5：微调后评测（需指定adapter路径）
python src/main.py --exp 5 --adapter ../outputs/Exp3_LoRA-Fine-tune(Video Only)/20260514_143321/adapter
```

详细参数使用命令查看帮助：

```bash
python src/main.py -h
```

|         参数          |                             描述                             |
| :-------------------: | :----------------------------------------------------------: |
|     `-h, --help`      |                      显示帮助信息并退出                      |
|      `--exp EXP`      | 实验编号：`1`=基线评测(仅视频)，`2`=基线评测(视频+音频)，`3`=LoRA训练(仅视频)，`4`=LoRA训练(视频+音频)，`5`=微调后评测(仅视频)，`6`=微调后评测(视频+音频)。不提供则进入交互菜单 |
|       `--model`       | Qwen3-VL 模型目录（默认 `2B`），默认MODEL在config/base_config.yaml |
|     `--video-dir`     |     视频目录路径，默认VIDEO_DIR在config/base_config.yaml     |
|    `--labels-json`    | 标签 JSON 文件路径，默认LABELS_JSON在config/base_config.yaml |
|    `--output-root`    | 输出根目录（其下自动创建 `runs/` 子目录），默认OUTPUT_ROOT在config/base_config.yaml |
|    `--num-frames`     | 视频采样帧数，对应 `videos_kwargs` 的 `num_frames`（同时设 `fps=None`），默认NUM_FRAMES=16 |
| `--max-eval-samples`  | 评测时仅使用前 K 条样本（适用于实验 `1`、`2`、`5`、`6`），默认MAX_EVAL_SAMPLES=None |
| `--max-train-samples` | 训练时仅使用前 K 条样本（适用于实验 `3`、`4`），默认MAX_TRAIN_SAMPLES=None |
|      `--epochs`       |        训练轮数（适用于实验 `3`、`4`），默认EPOCHS=5         |
|    `-v, --verbose`    |      每条样本在终端打印模型原始输出（样本较多时会刷屏）      |
|  `--adapter ADAPTER`  |   LoRA adapter 目录路径（适用于实验 `5`、`6`，且**必填**）   |

> **说明**：若不提供 `--exp`，程序将以交互式中文菜单方式运行。

## 实验说明

| 编号 | 实验 | 说明 |
|-----|------|------|
| 1 | 基线评测（仅视频） | Qwen3-VL 零样本，视频帧输入 |
| 2 | 基线评测（视频+文本） | Qwen3-VL 零样本，视频帧+音频转文本 |
| 3 | LoRA微调（仅视频） | 参数高效微调，视频帧输入 |
| 4 | LoRA微调（视频+文本） | 参数高效微调，视频帧+音频转文本 |
| 5 | 微调后评测（仅视频） | 加载LoRA权重评测 |
| 6 | 微调后评测（视频+文本） | 加载LoRA权重+音频转文本评测 |

## 项目结构

```
MulEmoRec/
├── src/
│   ├── main.py              # 主入口
│   ├── tools/               # 数据准备工具
│   │   ├── download_model_and_data.py
│   │   ├── calculate_wa_f1.py
│   │ 	├── extract_videos_from_parquet.py
│   │   └── etc.
│   ├── models/             # 模型定义
│   ├── train/              # 训练逻辑
│   ├── eval/               # 评测逻辑
│   └── utils/              # 工具函数
├── configs/                # 配置文件
├── experiments/            # 实验脚本
└── outputs/                # 实验结果输出
```

## 输出说明

每次运行在 `{output_root}/{实验名}/{timestamp}/` 下生成独立目录，包含：

| 文件 | 说明 |
|-----|------|
| `metrics.json` | 准确率、混淆矩阵、分类报告（**部分有误**） |
| `predictions.csv` | 详细预测结果 |
| `confusion_matrix.png` | 混淆矩阵热力图（**部分有误**） |
| `adapter/` | LoRA权重（训练后） |
| `loss_curve.png` | 训练损失曲线（训练后） |

## 工具脚本介绍

> [!CAUTION]
>
> `summary.json` 、`metrics.json`文件中的数据存在**错误**，不建议使用，而`predictions.csv`数据**无误**。因为修改源代码需要重新运行实验（程序），代价比较大，故而选择以添加脚本补丁的方式，完善实验数据统计工作。

### src/tools/calculate_wa_f1.py使用如下：

```bash
# 根据predictions.csv计算WA_F1值，适用于评估实验1，2，5，6
python src/tools/calculate_wa_f1.py './outputs/Exp1_Baseline-Eval(Video Only)/20260514_124806/predictions.csv'

python src/tools/calculate_wa_f1.py './outputs/Exp2_Baseline-Eval(Video + Audio)/20260514_135011/predictions.csv'

python src/tools/calculate_wa_f1.py './outputs/Exp5_Fine-tuned-Eval(Video Only)/20260515_095033/predictions.csv'

python src/tools/calculate_wa_f1.py './outputs/Exp6_Fine-tuned-Eval(Video + Audio)/20260516_093308/predictions.csv'
```

### src/tools/calculate_class_accuracy.py使用如下：

```bash
# 根据predictions.csv计算准确率，适用于评估实验1，2，5，6
python src/tools/calculate_class_accuracy.py './outputs/Exp1_Baseline-Eval(Video Only)/20260514_124806/predictions.csv'

python src/tools/calculate_class_accuracy.py './outputs/Exp2_Baseline-Eval(Video + Audio)/20260514_135011/predictions.csv'

python src/tools/calculate_class_accuracy.py './outputs/Exp5_Fine-tuned-Eval(Video Only)/20260515_095033/predictions.csv'

python src/tools/calculate_class_accuracy.py './outputs/Exp6_Fine-tuned-Eval(Video + Audio)/20260516_093308/predictions.csv'
```

### src/tools/calculate_macro_f1.py使用如下（已弃用）：

```bash
# 根据summary.json计算macro_f1
python src/tools/calculate_macro_f1.py './outputs/Exp6_Fine-tuned-Eval(Video + Audio)/20260505_152617/summary.json'
```

### src/tools/plot_6class_cm.py使用如下：

```bash
# 根据predictions.csv画出6类的混淆矩阵（输出为SVG矢量图），适用于评估实验1，2，5，6
python ./src/tools/plot_6class_cm.py './outputs/Exp1_Baseline-Eval(Video Only)/20260514_124806/predictions.csv'

python ./src/tools/plot_6class_cm.py './outputs/Exp2_Baseline-Eval(Video + Audio)/20260514_135011/predictions.csv'

python ./src/tools/plot_6class_cm.py './outputs/Exp5_Fine-tuned-Eval(Video Only)/20260515_095033/predictions.csv'

python ./src/tools/plot_6class_cm.py './outputs/Exp6_Fine-tuned-Eval(Video + Audio)/20260516_093308/predictions.csv'
```


> **注意**：`summary.json` 文件中的混淆矩阵数据存在错误，暂不建议使用。本脚本直接从 `predictions.csv` 读取真实标签与预测标签来计算并绘制混淆矩阵，以规避该问题。

### src/tools/add_audio_transcription.py使用如下：

```bash
# 为实验2和实验6的predictions.csv 补充 audio_transcription 列（从 model_outputs.jsonl 读取正确数据）
python src/tools/add_audio_transcription.py './outputs/Exp2_Baseline-Eval(Video + Audio)/20260514_135011/'

python src/tools/add_audio_transcription.py './outputs/Exp6_Fine-tuned-Eval(Video + Audio)/20260516_093308/'
```

### src/tools/plot_loss_curve.py使用如下：

```bash
# 根据 loss_curve.json 绘制训练损失曲线（输出为SVG矢量图），适用于训练实验3，4
python src/tools/plot_loss_curve.py './outputs/Exp3_LoRA-Fine-tune(Video Only)/20260514_143321/loss_curve.json'

python src/tools/plot_loss_curve.py './outputs/Exp4_LoRA-Fine-tune(Video + Audio)/20260515_135126/loss_curve.json'
```

### src/tools/plot_dataset_analysis.py使用如下：

```bash
# 数据集分析可视化工具(使用前要先修改base_config.yaml的labels_json)
python src/tools/plot_dataset_analysis.py
```

### src/tools/get_audio_from_video.py使用如下：

```bash
# 视频转音频.mp3
python src/tools/get_audio_from_video.py
```

**使用前**需修改脚本中的路径配置：

- `VIDEO_FOLDER`: 视频文件夹路径
- `AUDIO_OUTPUT`: 音频输出目录
- `FORMAT`: 输出格式：mp3 / wav / m4a

### src/tools/transcribe.py使用如下：

```bash
# Qwen3-ASR-1.7B 批量音频转写脚本
python src/tools/transcribe.py --audio_dir "./emotions/audios" --output "./asr_results.json"
```

**使用时**需传入正确的路径参数：

- 

- | 参数          | 默认值                          | 描述                                 |
  | :------------ | :------------------------------ | :----------------------------------- |
  | `--audio_dir` | `./emotions/audios`             | 音频文件所在目录                     |
  | `--output`    | `./asr_results.json`            | 识别结果输出 JSON 文件路径           |
  | `--cache_dir` | `CACHE_DIR`（具体值由代码定义） | 缓存目录，用于存储中间文件或模型缓存 |
  | `--ext`       | `mp3`                           | 音频文件扩展名（如 `mp3`、`wav` 等） |

### src/tools/convert_asr_to_jsonl.py使用如下：

```bash
# 将 asr_results.json 转换为 transcriptions.jsonl 格式
python src/tools/convert_asr_to_jsonl.py
```

**使用前**需修改脚本中的路径配置：

- `input_file`: asr_results.json路径
- `output_file`: transcriptions.jsonl路径

## 论文实验数据说明：

- **实验一**的结果数据是`MulEmoRec\outputs\Exp1_Baseline-Eval(Video Only)\20260514_124806`

- **实验二**的结果数据是`MulEmoRec\outputs\Exp2_Baseline-Eval(Video + Audio)\20260514_135011 `

- **实验三**的结果数据是`MulEmoRec\outputs\Exp3_LoRA-Fine-tune(Video Only)\20260514_143321`

- **实验四**的结果数据是`MulEmoRec\outputs\Exp4_LoRA-Fine-tune(Video + Audio)\20260515_135126`

- **实验五**的结果数据是`MulEmoRec\outputs\Exp5_Fine-tuned-Eval(Video Only)\20260515_095033`

  - 其中，`Exp5_Fine-tuned-Eval(Video Only)`下的文件夹介绍如下表所示：

  - | 文件夹                | 说明                  |
    | --------------------- | --------------------- |
    | `20260515_125949`     | 实验五的第1轮结果     |
    | `20260515_121528`     | 实验五的第2轮结果     |
    | `20260515_112232`     | 实验五的第3轮结果     |
    | `20260515_103738`     | 实验五的第4轮结果     |
    | **`20260515_095033`** | **实验五的第5轮结果** |

    

- **实验六**的结果数据是`MulEmoRec\outputs\Exp6_Fine-tuned-Eval(Video + Audio)\20260516_093308`

  - 其中，Exp6_Fine-tuned-Eval(Video + Audio)`下的文件夹介绍如下表所示：

  - | 文件夹                | 说明                  |
    | --------------------- | --------------------- |
    | `20260516_131403`     | 实验六的第1轮结果     |
    | `20260516_122916`     | 实验六的第2轮结果     |
    | `20260516_113456`     | 实验六的第3轮结果     |
    | `20260516_104016`     | 实验六的第4轮结果     |
    | **`20260516_093308`** | **实验六的第5轮结果** |

    





















