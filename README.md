# MiniMax H3 本地部署（CUDA-only）

使用 NVIDIA CUDA 和 [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)
在本地运行社区剪枝／量化的 **MiniMax H3 FL2VA 视频与音频生成模型**。
提供命令行、模型下载校验和可选 MCP Agent 工具；不是 MiniMax 聊天模型或云 API。
**仅支持 Linux + NVIDIA CUDA，不提供 Vulkan 后端。**

## 硬件与软件

- Python **3.10+**，仅使用标准库，无需安装 PyTorch 或 ComfyUI。
- Git、CMake **3.18+**、C/C++ 编译器、curl。
- NVIDIA 驱动与 CUDA Toolkit（需要 `nvcc`）。本机已验证 CUDA **12.8**、
  GCC 13、RTX A2000 12GB、Ubuntu 24.04；其他组合需要自行验证。
- 推荐 **12 GB+ 显存、64 GB+ 系统内存**；文本编码器放在 CPU，
  模型分块 offload 仍会消耗大量系统内存，12 GB 显存不代表只需要 12 GB RAM。
- 单预设模型约 **31–33 GiB**，两套约 **41.4 GiB**，另留源码、编译和输出空间。
  建议至少 60 GiB 可用磁盘空间。

在 Debian／Ubuntu 上，可由管理员按需安装：

```bash
sudo apt-get update
sudo apt-get install -y git build-essential cmake curl python3
```

CUDA Toolkit 和驱动请按 [NVIDIA 安装指南](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/)
配置。项目脚本**不会安装系统软件、更改驱动或结束其他 GPU 进程**。
`nvidia-smi` 显示的 CUDA Version 是驱动支持上限，不等于已安装的 Toolkit 版本；
使用 `nvcc --version` 检查编译工具包。

## 快速开始

```bash
git clone https://github.com/luskyle/minimax-deploy.git
cd minimax-deploy

# 如果 nvcc 不在 PATH，指定实际安装位置；不是必须使用 /usr/local/cuda。
export CUDA_HOME=/usr/local/cuda

# 拉取固定版本引擎、子模块并构建 CUDA CLI。
python3 deploy.py build --jobs 2

# 先阅读下面的模型许可证。此参数仅确认已阅读，不替代许可证条款。
python3 deploy.py download --profile standard --accept-license

# 检查 GPU、CUDA 可执行文件、内存、磁盘与模型 SHA256。
python3 deploy.py doctor --profile standard --checksum

bash generate.sh \
  "A red fox walks through a snowy forest. Soft wind and footsteps." \
  outputs/fox.webm --seed 42
```

引擎固定为提交 `532d2c15c430a785a712b2d94281f04e733008a4`，默认源码目录
为 `stable-diffusion.cpp/`，构建目录为其中的 `build-cuda/`。
构建脚本自动查询本机 GPU 计算能力；也可指定
`--cuda-architectures '86;89'`。更换 GPU 或 Toolkit 后应重新构建；
已有源码若存在修改或不在固定提交，脚本会报错，**不会覆盖你的修改**。
可指定新的源码／构建目录重新安装。

### 已有本地安装

现有模型和 CUDA 构建可以继续使用，不必重复下载。先运行 `doctor --checksum`。
如果 Toolkit 安装在项目下，可这样验证构建：

```bash
CUDA_HOME="$PWD/build-deps/cuda-12.8" python3 deploy.py build --jobs 2
```

这里的 Toolkit 只是现有机器的安装位置，仓库不分发它或任何编译好的二进制。

## 生成预设

| 预设 | 扩散模型 | 默认采样 |
|---|---|---|
| `standard`（默认） | 社区剪枝 FL2VA Q4_K_M | 20 步，保留引擎默认采样方法 |
| `hyperflow` | HyperFlow H3 Flash 14B Q4_K_M | 6 步、Euler、`hyperflow-h3-flash-6` sigma |

HyperFlow 是独立的社区压缩蒸馏模型，**不是 LoRA**；两套预设共享文本编码器和 VAEs。
六步 sigma 包含所需 flow shift，不能只把 standard 的步数改成 6。

```bash
python3 deploy.py download --profile hyperflow --accept-license
python3 deploy.py doctor --profile hyperflow --checksum

bash generate.sh "A panda eats bamboo. Gentle forest ambience." \
  outputs/panda-fast.webm --profile hyperflow --seed 42
```

可用 `download --profile all --accept-license` 下载两套模型。
下载来源、固定 revision、字节数与发布方 SHA256 记录在 [models.json](./models.json)。
下载保存到 `.part`，支持续传，**校验成功才改名**；已有文件也会完整校验，
损坏文件不会被自动覆盖，请先移走再重试。
需要镜像时，可以设置兼容 Hugging Face resolve 路径的 **HTTPS** `HF_ENDPOINT`；
校验标准不变。网络不可达会明确报错，部分下载保留供重试，不自动切换未经验证的来源。

### 参数与输出

```bash
bash generate.sh "A cat walks by the sea, with ocean waves." \
  outputs/cat.webm --seed 42 --width 640 --height 384 --video-frames 124 --steps 20

# 只打印精确命令参数，不加载 GPU 模型。
bash generate.sh "A fox in the snow." outputs/preview.webm --profile hyperflow --dry-run
```

- 默认 640×384、124 帧、24 fps，约 5.17 秒；默认随机种子，使用 `--seed` 固定。
- 帧数必须为 `17n+5` 且在 124–345 之间（约 5–15 秒），拒绝过短或不兼容帧数。
- 宽高为 256–1344 之间的 32 的倍数。更大画布／更长视频可能 OOM；
  参数范围**不是显存或画质保证**。
- standard 可指定 1–20 步；hyperflow 必须为 6 步，不能覆盖其采样器和 sigma。
- 输出为 `.webm`，保留 VP8 视频与 32 kHz 立体声音频。部分播放器不支持其 PCM 音轨。
- 省略输出路径时保存为项目下 `output.webm`（或配置的运行目录下）。
  **已有同名输出会报错，不覆盖**。
- CLI 与 MCP 共用运行目录里的生成锁，不排队；同一部署已有生成时拒绝新任务。
  不同部署共享同一 GPU 时，请配置相同 `runtime_dir`；锁不能限制其他软件的显存使用。
- 其他引擎参数可追加，例如 `--init-img first.png --end-img last.png`。
  模型、CUDA backend、输出、fps 等受控参数不能通过透传覆盖，请使用项目配置。
  查看完整引擎参数：`stable-diffusion.cpp/build-cuda/bin/sd-cli --help`。

## 可迁移配置

无需配置文件即可运行。需要修改默认值时：

```bash
cp config.example.json config.local.json
```

编辑 [示例配置](./config.example.json)，所有相对路径**以项目目录为基准**，
不是以调用时的工作目录为基准。`config.local.json` 不提交 Git。
CLI 显式 `--profile` 优先，其次环境变量，再次本地配置，最后项目默认值。

| 配置键 | 对应环境变量 | 默认值 |
|---|---|---|
| `profile` | `MINIMAX_H3_PROFILE` | `standard` |
| `model_dir` | `MINIMAX_H3_MODEL_DIR` | `models` |
| `source_dir` | `MINIMAX_H3_SOURCE_DIR` | `stable-diffusion.cpp` |
| `build_dir` | `MINIMAX_H3_BUILD_DIR` | 源码目录下 `build-cuda` |
| `sd_cli` | `MINIMAX_H3_SD_CLI` | 构建目录下 `bin/sd-cli` |
| `runtime_dir` | `MINIMAX_H3_RUNTIME_DIR` | 项目目录 |
| `diffusion_model` | `MINIMAX_H3_DIFFUSION_MODEL` | 当前预设的扩散模型 |
| `text_encoder` | `MINIMAX_H3_TEXT_ENCODER` | 模型目录下 Q4 文本编码器 |
| `video_vae` | `MINIMAX_H3_VIDEO_VAE` | 模型目录下视频 VAE |
| `audio_vae` | `MINIMAX_H3_AUDIO_VAE` | 模型目录下音频 VAE |

另有 `CUDA_HOME`、`MINIMAX_H3_CUDA_ARCHITECTURES`（构建架构列表）和
`HF_ENDPOINT`（下载 endpoint）。`MINIMAX_H3_BACKEND` 不再用于切换；
兼容旧的 `cuda` 值，其他值明确拒绝。CPU 仅用于文本编码器及 offload，
视频扩散和 VAE 解码明确指定 CUDA。

下载命令按 `model_dir` 安装清单中的文件，不会安装到单文件覆盖路径；
`doctor` 按当前预设清单检查大小／SHA256。自定义权重必须与该清单相符才能通过校验；
自行替换模型不保证与选定采样预设兼容。

## 可选：MCP Agent 接口

VS Code 使用 [.vscode/mcp.json](./.vscode/mcp.json)，以
`${workspaceFolder}` 定位脚本，无个人绝对路径。批准本地 MCP server 启动后，
Agent 可调用：

- `generate_video`：传入 `prompt`，可选 `profile`、`filename`、
  `width`、`height`、`frames`、`steps` 和 `seed`，立即返回 `job_id`。
- `generation_status`：用 `job_id` 查询 `running`／`completed`／`failed`，
  读取错误或最近日志。

例如让 Agent 使用 `profile=hyperflow` 生成视频，不必手动配置其采样参数。
MCP 与 CLI 使用同一套预设和校验，不再把画布锁死在 640×384。
输出保存在运行目录下 `outputs/`，日志在 `logs/`，任务记录在 `agent-jobs/`。
Worker 独立运行，MCP 断开不会主动终止生成。**改变本地配置或环境变量后重启 MCP server**。

根目录 [.mcp.json](./.mcp.json) 用于以项目目录为工作目录的其他 MCP 客户端；
不支持相对脚本路径的客户端，请自行配置实际绝对路径：

```bash
python3 /your/path/minimax-deploy/mcp_server.py
```

stdio 的 stdout 只用于 MCP JSON-RPC；推理日志不会写入协议通道。
无需 HTTP 服务或额外 Python 依赖。

## 已有实测与限制

历史记录：RTX A2000 12GB，CUDA 12.8，Q4 文本编码器与 VAEs。
以下是引擎日志中的 **generate_video 耗时**，不是外部计时或稳定性能承诺：

| 模型／场景 | 画布 | 采样步数 | 耗时 |
|---|---|---|---|
| standard／狐狸 | 640×384 | 20 | 684.41 秒 |
| hyperflow／狐狸 | 640×384 | 6 | 239.06 秒 |
| hyperflow／仪表盘 | 960×544 | 6 | 546.22 秒 |
| hyperflow／熊猫 | 1088×608 | 6 | 716.31 秒 |

狐狸对照使用 124 帧和种子 42；不同模型画面不同，不能据此保证质量。
历史完整提示词／所有参数未逐项记录，因此此表不是完整的可复现基准。
重新比较时请保存 `--dry-run` 参数、GPU 型号、空闲显存、引擎版本、
种子、模型 hash、输出和日志。样片、实验日志不提交仓库。

hyperflow 在 1280×736 曾 OOM，standard 在 1344×768 也曾 OOM。
不同模型的上限不同，默认仍采用保守的 640×384。
提高步数不能弥补分辨率、量化精度或硬件限制；ComfyUI 也不能绕过显存限制。
过短帧数的旧样片不代表正常效果；当前不提供 Q2 回退预设，也不推荐尚未验证的
Larry Turbo LoRA 叠加。Ref2VA、Context-IR、2K 重生成不在本项目范围内。

## 测试

```bash
python3 -m unittest discover -s tests -v
bash -n generate.sh
```

单元测试使用临时模型和假的 CLI，不需要 GPU，不修改现有模型。
CI 检查 Python 3.10 和 3.13 的脚本行为；实际 CUDA 推理仍需在部署机器验证。
`doctor` 的检查不替代真实生成和播放器对音视频的检查。

2026-11-28 在上述 A2000 机器上，使用当前脚本完成 CUDA 构建、全部五个模型
SHA256 校验和真实推理验证：

```bash
bash generate.sh \
  "A red fox walks through a snowy forest. Soft wind and footsteps." \
  outputs/deployment-smoke-20261128.webm --profile hyperflow --seed 42
```

引擎记录生成耗时 235.00 秒；ffprobe 检出 124 帧、640×384、24 fps 的 VP8 视频，
以及 32 kHz 双声道 PCM 音频。ffmpeg 完整解码检查通过，生成后锁正常释放。
另在 Python 3.12 和 3.13 下运行 13 个单元测试，并验证仅含仓库源码、不含本机模型
或构建产物的临时副本也能通过测试。Python 3.10 已检查语法兼容性，
其完整运行测试由 CI 执行；CI 尚需发布仓库后触发。

## 许可证与仓库边界

本项目自有脚本使用 [MIT License](./LICENSE)，**不覆盖任何第三方模型或依赖**。
下载前必须阅读并遵守：

- [MiniMax H3 社区许可证](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE)，
  包含地域、商业使用等限制；开源部署脚本不代表模型可任意使用。
- [HyperFlow H3 Flash 许可证](https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash/blob/main/LICENSE)
  与 [NOTICE](https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash/blob/main/NOTICE)。
- [Unsloth 模型许可与 NOTICE](https://huggingface.co/unsloth/MiniMax-H3-GGUF/tree/main)。
- [stable-diffusion.cpp 许可证](https://github.com/leejet/stable-diffusion.cpp/blob/master/LICENSE)
  及其子模块许可证；CUDA 遵循 NVIDIA 自身的许可。

仓库只保存脚本、配置示例、固定版本／校验清单、文档和测试。
模型、CUDA Toolkit、上游源码、构建产物、输出、日志、任务记录与本地配置均忽略。
模型来源：[leejet](https://huggingface.co/leejet/MiniMax-H3-GGUF)、
[Unsloth VAEs](https://huggingface.co/unsloth/MiniMax-H3-GGUF)、
[HyperFlow](https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash)。
