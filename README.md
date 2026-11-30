# MiniMax H3 本地部署（CUDA-only）

使用 NVIDIA CUDA 和 [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)
在本地运行社区剪枝／量化的 **MiniMax H3 FL2VA 视频与音频生成模型**，
以及独立的 **MiniMax-H3-Image 图片生成模型**。
提供命令行、模型下载校验、可选 MCP Agent 工具和本地异步 HTTP API；
不是 MiniMax 聊天模型或官方云服务。
**仅支持 Linux + NVIDIA CUDA，不提供 Vulkan 后端。**

## 硬件与软件

- Python **3.10+**。CLI／MCP 仅使用标准库；可选 HTTP API 使用 Pillow 验证输入图片。
  无需安装 PyTorch 或 ComfyUI。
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

## 本地图片生成

图片使用独立的 MiniMax-H3-Image Q4_K_M 扩散权重和图片 VAE，复用已安装的
H3 Qwen3-VL-32B 文本编码器；**视频 VAE 和 P-H3-Image VAE 均不能替代图片 VAE**。
无需云端 API Key。不是旧版云模型 `image-01`，也不提供云端扩写、Context-IR 或批量出图。

**下载前请阅读 [MiniMax-H3-Image 许可证](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE)**。
它与视频模型的许可证不同，包含地域限制（排除欧盟、英国、韩国、美国）；
对第三方提供托管服务或年收入超过 100 万美元需事先获得书面授权。
`--accept-license` 表示你已阅读并确认具备使用资格，不替代授权，仓库不分发模型权重。

```bash
python3 deploy.py download --profile image --accept-license
python3 deploy.py doctor --profile image --checksum
python3 deploy.py generate-image "A red fox sitting in a snowy forest, soft daylight" \
  outputs/fox.png --width 1024 --height 1024 --seed 42

# 可重复 --ref-image，最多 16 张；提示词按顺序引用 <Picture 1> 等。
python3 deploy.py generate-image "Edit <Picture 1>. Add a blue scarf to the fox." \
  outputs/fox-edited.png --ref-image outputs/fox.png --seed 42
```

- 固定 6 步、Euler、CFG 1、`minimax-h3-image` sigma，单张 PNG，无音频与 FFmpeg 依赖。
- 宽高各为 **512–2048 的 32 的倍数**；默认 1024×1024，尺寸和参考图增加会提高内存需求。
  允许的尺寸不代表显存一定足够，不承诺 4K；失败会报错，不静默缩小。
- 新增图片权重约 **12.9 GiB**；未安装共享文本编码器时还需约 17 GiB。
  `download --profile all` **仍仅下载两套视频模型**，不会自动加入图片。
- 图片路径可由 `image_model`／`image_vae` 配置或
  `MINIMAX_H3_IMAGE_MODEL`／`MINIMAX_H3_IMAGE_VAE` 环境变量覆盖；
  不继承视频的 `diffusion_model` 覆盖。`inspect` 返回图片能力和解析后的路径。
- 图片和视频共用生成锁，一次一个 GPU 任务。MCP 新增 `generate_image`，
  参数为 `prompt/width/height/seed/filename`，通过原有 `generation_status` 查询。
- 桌面 UI 的「创作类型」选择图片；设置页独立显示图片就绪状态、路径、诊断与下载。
  UI 当前提供文生图，参考图编辑使用 CLI 或下面的 HTTP 扩展。
- Studio 新草稿默认视频，创作类型使用横向单选框；历史画面可确认清空旧作品后修改并重新生成。
  创作聊天助手另接本机 Ollama，推荐 Qwen3 8B，使用 CPU 避免争抢 H3 显存。
  它能扩写提示词和规划分镜，不会自动生成作品；聊天模型需另行安装，
  不能复用 H3 的文本编码器。配置与安装步骤见 [Studio 说明](./mmax-video/README.md#本地创作助手)。

实机验证：RTX A2000 12GB、上述 Q4 权重、1024×1024、六步、seed 42，
桌面文生图约 28 秒（含进程启动），HTTP 单参考图编辑约 119 秒。
已验证完整 PNG 解码、桌面预览／画布和鉴权下载；耗时仅为单次样例，不保证其他画幅、
提示词或多参考图的速度与显存需求。

### 图片 HTTP 接口（本地扩展，非官网云端协议）

按下方 HTTP API 章节启动服务并配置 Bearer token，然后：

```bash
curl http://127.0.0.1:8080/local/image_generation \
  -H "Authorization: Bearer $MINIMAX_LOCAL_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"MiniMax-H3-Image","prompt":"A fox in the snow","width":1024,"height":1024,"seed":42}'
```

返回 `{"task_id":"..."}`；`GET /local/tasks/{task_id}` 返回 `{"task":{...}}`，
创建时可指定 `response_format: "flat"`。状态与原有视频任务一致，成功后
`content.url` 指向需相同鉴权的 PNG 下载地址，`content.mime_type` 为 `image/png`。
`GET /local/tasks` 列出图片和视频，支持原有分页／状态／ID 过滤；
原 `/v2/query/video_generation` 列表只包含视频。
`DELETE /local/tasks/{task_id}` 复用视频任务的取消／删除规则。
请求可带 `references`（最多 16 个 PNG/JPEG/WEBP base64 data URI；
沿用 HTTP 输入图片大小和比例限制，不请求远程 URL）。
不接受 `n`、可变步数、时长或云端模型名。图片请求与视频共用持久队列和并发限制。

## 项目内的聊天模型

聊天模型与图像／视频模型一起保存在本项目，**不使用用户目录的全局 Ollama 模型库**：

- Ollama Linux x64 运行时：`build-deps/ollama/bin/ollama` 及同目录下的 `lib/`。
- Qwen3 8B 权重和清单：`models/assistant/`（Ollama 的 blobs／manifests 格式）。
- Ollama 运行身份文件：`build-deps/ollama/home/`，同样位于项目内，不写入全局用户模型库。
- 项目启动入口：[assistant.sh](./assistant.sh)，固定本机 `127.0.0.1:11434`、
  项目模型目录、禁用云功能和 GPU；不改变原有 H3 生成配置或锁。
  运行时和权重不提交 Git，也不打进 Studio 安装包。

运行时使用 [Ollama v0.40.19 官方 Linux x64 包](https://github.com/ollama/ollama/releases/download/v0.40.19/ollama-linux-amd64.tar.zst)，
发布方 SHA256 为 `8eb99f9dd91c82f4c51a2c891415bfbdf07bd43f627d82514c47dfd613d2070f`。
在项目根目录下载、校验并解压：

```bash
mkdir -p build-deps/ollama models/assistant
curl -fL -o build-deps/ollama-linux-amd64.tar.zst.part \
  https://github.com/ollama/ollama/releases/download/v0.40.19/ollama-linux-amd64.tar.zst
echo '8eb99f9dd91c82f4c51a2c891415bfbdf07bd43f627d82514c47dfd613d2070f  build-deps/ollama-linux-amd64.tar.zst.part' | sha256sum -c -
tar --zstd -xf build-deps/ollama-linux-amd64.tar.zst.part -C build-deps/ollama

# 终端一：启动本项目的助手服务。
# 下载需要代理时，在 serve 前设置 HTTPS_PROXY=http://127.0.0.1:7897；
# 代理端口按自己的配置修改，本机请求通过 NO_PROXY 绕过代理。
bash assistant.sh serve

# 终端二：先阅读 Qwen3 模型许可证，再下载到本项目。
bash assistant.sh pull qwen3:8b
bash assistant.sh list
```

`pull` 由正在运行的服务下载并验证模型；必须启动**本项目**的 `serve`，
否则已有的全局服务可能把权重写入其他目录。若 11434 已被占用，不要结束他人的服务，
先确认服务所属部署。Studio 设置里的地址与模型分别为 `http://127.0.0.1:11434` 和 `qwen3:8b`，
点击「检查本地模型」验证；完整创作流程见上面的 Studio 说明。

需要在桌面登录后常驻时，可用当前用户的 systemd 服务调用
`/usr/bin/bash /你的部署路径/assistant.sh serve`，而不是系统级 Ollama 服务。
服务的 `WorkingDirectory` 应指向部署根目录；下载需要代理时在该服务中配置 `HTTPS_PROXY`，
不要给本机聊天请求配置远程代理。移动项目后需更新服务的路径。

实机验证：项目内 Qwen3 8B Q4_K_M、Ollama v0.40.19，通过打包后的 Studio 请求，
未开启思考输出时，三个视频分镜约 31 秒，多轮修改为单张图片提示词约 13 秒。
启用流式思考后，本机桌面端复测分别约 65 秒和 38 秒，具体耗时随描述与输出长度变化。已验证返回格式、
一键填入提示词及不自动生成作品；推理期间直接检查 NVIDIA 进程，助手及其子进程没有使用 GPU。
回复后模型卸载、服务保留。耗时仅为单次样例，不保证其他请求的速度。

## 生成预设（视频）

| 预设                 | 扩散模型                      | 默认采样                                    |
| -------------------- | ----------------------------- | ------------------------------------------- |
| `standard`（默认） | 社区剪枝 FL2VA Q4_K_M         | 20 步，保留引擎默认采样方法                 |
| `hyperflow`        | HyperFlow H3 Flash 14B Q4_K_M | 6 步、Euler、`hyperflow-h3-flash-6` sigma |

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

| 配置键              | 对应环境变量                   | 默认值                    |
| ------------------- | ------------------------------ | ------------------------- |
| `profile`         | `MINIMAX_H3_PROFILE`         | `standard`              |
| `model_dir`       | `MINIMAX_H3_MODEL_DIR`       | `models`                |
| `source_dir`      | `MINIMAX_H3_SOURCE_DIR`      | `stable-diffusion.cpp`  |
| `build_dir`       | `MINIMAX_H3_BUILD_DIR`       | 源码目录下 `build-cuda` |
| `sd_cli`          | `MINIMAX_H3_SD_CLI`          | 构建目录下 `bin/sd-cli` |
| `runtime_dir`     | `MINIMAX_H3_RUNTIME_DIR`     | 项目目录                  |
| `diffusion_model` | `MINIMAX_H3_DIFFUSION_MODEL` | 当前预设的扩散模型        |
| `text_encoder`    | `MINIMAX_H3_TEXT_ENCODER`    | 模型目录下 Q4 文本编码器  |
| `video_vae`       | `MINIMAX_H3_VIDEO_VAE`       | 模型目录下视频 VAE        |
| `audio_vae`       | `MINIMAX_H3_AUDIO_VAE`       | 模型目录下音频 VAE        |

另有 `CUDA_HOME`、`MINIMAX_H3_CUDA_ARCHITECTURES`（构建架构列表）和
`HF_ENDPOINT`（下载 endpoint）。`MINIMAX_H3_BACKEND` 不再用于切换；
兼容旧的 `cuda` 值，其他值明确拒绝。CPU 仅用于文本编码器及 offload，
视频扩散和 VAE 解码明确指定 CUDA。

下载命令按 `model_dir` 安装清单中的文件，不会安装到单文件覆盖路径；
`doctor` 按当前预设清单检查大小／SHA256。自定义权重必须与该清单相符才能通过校验；
自行替换模型不保证与选定采样预设兼容。

桌面 UI 等本地客户端可读取实际配置和能力，不访问 GPU 或要求模型已安装：

```bash
python3 deploy.py inspect --profile hyperflow
```

返回 JSON `schema_version=1`，包含 `settings`（预设与解析后的绝对路径）、
`engine_commit` 和 `capabilities`（CUDA、预设步数范围、帧数／尺寸约束等）。
这不是就绪检查；仍需执行 dry-run、doctor 或实际生成验证。

## 可选：MCP Agent 接口

VS Code 使用 [.vscode/mcp.json](./.vscode/mcp.json)，以
`${workspaceFolder}` 定位脚本，无个人绝对路径。批准本地 MCP server 启动后，
Agent 可调用：

- `generate_video`：传入 `prompt`，可选 `profile`、`filename`、
  `width`、`height`、`frames`、`steps` 和 `seed`，立即返回 `job_id`。
- `generate_image`：传入 `prompt`，可选 PNG `filename`、`width`、`height` 和 `seed`；
  固定六步，需安装独立图片权重，返回同样的 `job_id`。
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
MCP 本身无需 HTTP 服务或额外 Python 依赖。

## 可选：MMax Video Studio 桌面 UI 子模块

[mmax-video](https://github.com/luskyle/mmax-video) 以 Git 子模块保存在
[mmax-video/](./mmax-video/)，源码、提交历史和发布流程仍属于独立仓库。
主项目只记录 UI 的提交版本，不复制 UI 的历史或依赖。

### 获取与同步

首次下载完整项目：

```bash
git clone --recurse-submodules https://github.com/luskyle/minimax-deploy.git
cd minimax-deploy
```

已有项目获取主项目记录的 UI 版本：

```bash
git submodule update --init --recursive mmax-video
```

同步其他人已提交的主项目和 UI 版本：

```bash
git pull --recurse-submodules
git submodule update --init --recursive mmax-video
```

主动升级到 UI `main` 分支最新版（先确认子模块没有未提交修改）：

```bash
git submodule update --remote --merge mmax-video
git diff --submodule
git add mmax-video
git commit -m "Update MMax Video Studio submodule"
```

子模块**不会自动追随最新版**；升级验证后提交主项目的版本指针，其他机器才能复现。
如果修改 UI 源码，先在 UI 仓库提交并推送，再在主项目提交指针，
不要让主项目引用只存在本机的 UI 提交。推送前可用
`git push --recurse-submodules=check` 检查子模块提交是否已发布。

本机需要 Clash 代理时，可在单次 Git 命令添加
`-c http.proxy=http://127.0.0.1:7897`，例如：

```bash
git -c http.proxy=http://127.0.0.1:7897 submodule update --init --recursive mmax-video
```

此端口是本机配置，不是项目依赖；其他机器按自己的网络配置使用。

### UI 启动与本地对接

UI 是 Linux Electron 桌面应用，不是网页服务。源码启动需要 Node.js 22.12+ 和 npm：

```bash
cd mmax-video
npm ci
npm run install:electron
npm start
```

Electron 下载失败时可显式使用 UI 文档给出的镜像：

```bash
ELECTRON_MIRROR=https://npmmirror.com/mirrors/electron/ npm run install:electron
```

先按上面的步骤构建 CUDA 推理器并下载 `hyperflow` 预设。
在 UI 设置中选择**主项目目录**（包含 `generate.sh` 和 `deploy.py`），
不要选子模块目录。创作工作区需选择主项目以外的位置，例如 `~/Videos/mmax-workspaces`。
UI 导出还要求安装目录中的 `build-deps/root/usr/bin/ffmpeg` 或系统 `PATH` 中的
FFmpeg；新机器需按 [UI 说明](./mmax-video/README.md) 准备，本项目构建脚本不会安装它。

UI 直接调用 `generate.sh`，不需要启动 HTTP API。设置页支持选择 Standard（1–20 步）
或 HyperFlow（固定 6 步），配置模型、推理器、运行目录、CUDA 和 FFmpeg 路径，
并执行环境诊断、SHA256 校验、CUDA 构建及模型下载（下载前确认许可证）。
设置保存在桌面应用中，只作用于它的后续操作，不改写本项目配置或其他 API／MCP 客户端。
构建与下载不会自动执行，不会安装系统软件或修改驱动。
新任务支持 5／10／14 秒和 256–1344 的 32 倍数尺寸；部署入口的 345 帧上限
不足以生成完整 15 秒。旧的 15 秒及大尺寸工作区记录仍可查看。
设置页面使用 `inspect` 显示实际配置，dry-run 检查推理器和模型路径；
显存、内存及模型完整性通过诊断／校验按钮另行检查。
创作结果、日志和导出视频保存在选择的工作区中。

## 可选：本地视频 HTTP API

仅提供本地 FL2VA 实际可用的视频生成和任务管理接口，路径及任务结构参考
MiniMax 视频 V2 文档。运行均在本机，不调用云 API，不保留云端能力的占位入口。
`model=MiniMax-H3` 标识本地 FL2VA，具体权重由 `local.profile` 选择。

```bash
python3 -m pip install -r requirements-api.txt

# 生成本地服务鉴权 token；不是 MiniMax 云 API Key，不要提交 Git。
export MINIMAX_LOCAL_API_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
python3 api_server.py --port 8080
```

服务仅监听 `127.0.0.1`，所有接口和下载均需 Bearer 鉴权，不适合直接暴露公网。
本地 token 最少 16 字符；启动前仍应使用 `deploy.py doctor` 检查 CUDA／模型。
停服会等待正在运行的推理完成，不强杀其他进程。

### 可用接口与生成控制

| 接口／控制                                   | 用途                                                                                                    |
| -------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| `POST /v2/video_generation`                | 创建异步任务，返回 `task_id`                                                                          |
| `GET /v2/query/video_generation/{task_id}` | 状态、错误、产物 URL；支持创建时的 `response_format=task/flat`                                        |
| `GET /v2/query/video_generation`           | 最近 7 天内的任务，分页及状态／ID 过滤                                                                  |
| `DELETE /v2/video_generation/{task_id}`    | queued 取消；succeeded／failed 删除记录；running／cancelled 拒绝，遵循官方状态规则                      |
| `GET /local/files/{task_id}`               | 下载已成功生成的本地视频，携带 Bearer token                                                             |
| `GET /local/capabilities`                  | 返回当前可用接口、请求字段和生成控制                                                                    |
| 文生视频、首帧、尾帧、首尾帧                 | 支持 `content[]`；图片仅支持 PNG／JPEG／WEBP base64 data URI                                          |
| `resolution=768P`                          | 短边 768，另一边向下对齐 32；超出本地宽高范围报错，显存不足仍可能失败                                   |
| 本地低显存画幅                               | 扩展 `resolution=local`、`local.width/height`，明确返回真实尺寸，不冒充 768P                        |
| 时长                                         | 请求整数 5–15 秒；映射为最近的合法 `17n+5` 帧，范围 124–345，`local.actual_duration` 返回实际时长 |
| `local.profile`                            | `standard` 原剪枝 Q4 或 `hyperflow` 六步蒸馏 Q4                                                     |
| `local.width/height`                       | 256–1344 范围的 32 的倍数，仅用于 `resolution=local`                                                 |
| `local.seed`                               | `-1` 随机或固定的非负 32 位整数                                                                       |
| `local.steps`                              | standard：1–20；hyperflow：必须为 6                                                                    |

请求字段仅有 `model/content/resolution/duration/ratio/response_format/local`。
输出包含视频与音频；不提供不能生效的音频开关、水印、回调或云端扩写参数。
未注册的端点返回 HTTP 404，未知参数及超出本地范围的值返回 HTTP 400，
不忽略参数、不降档、不自动切换模型。
所有错误为带 `type/error/request_id` 的 JSON；不要把 HTTP 200 的 task 创建结果当成生成成功。
任务状态为 `queued/running/succeeded/failed/cancelled`。
prompt 上限 7000 字符（CLI／MCP 同步使用），图片 256–5760 像素、比例 0.4–2.5、
单图最多 30 MiB，请求最多 64 MiB；非法数据在启动推理前拒绝。

### 创建、查询、下载

以下为本地保守画幅示例：

```bash
curl -sS http://127.0.0.1:8080/v2/video_generation \
  -H "Authorization: Bearer $MINIMAX_LOCAL_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "MiniMax-H3",
    "content": [{"type": "text", "text": "A red fox walks in snow. Soft footsteps."}],
    "resolution": "local", "duration": 5, "ratio": "16:9",
    "local": {"profile": "hyperflow", "width": 640, "height": 384, "seed": 42}
  }'

# 将返回的 task_id 填入以下占位符。
curl -sS "http://127.0.0.1:8080/v2/query/video_generation/<task_id>" \
  -H "Authorization: Bearer $MINIMAX_LOCAL_API_KEY"
curl -sS "http://127.0.0.1:8080/v2/query/video_generation?page_num=1&page_size=20&filter.status=succeeded" \
  -H "Authorization: Bearer $MINIMAX_LOCAL_API_KEY"

# 成功后 content.url 指向本地下载端点；必须携带同一 token。
curl -f "http://127.0.0.1:8080/local/files/<task_id>" \
  -H "Authorization: Bearer $MINIMAX_LOCAL_API_KEY" -o downloaded.webm
curl -X DELETE "http://127.0.0.1:8080/v2/video_generation/<task_id>" \
  -H "Authorization: Bearer $MINIMAX_LOCAL_API_KEY"
```

图生视频的 `content` 添加
`{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}, "role":"first_frame"}`，
尾帧用 `last_frame`；不填 role 的单图默认首帧。
图生视频按首张图适配比例，忽略传入的 ratio，首尾帧比例必须匹配。
宽高对齐、帧数离散会改变精确比例／时长，查询返回真实 `ratio` 与 `local` 元数据。
`usage` 不返回：本地没有官方 token／费用计量，不能伪造云端用量。

任务数据库、上传帧、输出和日志保存到配置运行目录下的 `api/`，不提交 Git。
每个任务目录保留 `generation.log`；删除接口只删除任务记录，不删除本地文件，
也不会删除旧的 CLI／MCP 产物。任务查询窗口为 7 天，过期文件需自行按需清理。
队列最多 16 个 queued／running 任务，同一运行目录的 CUDA 推理串行；
CLI／MCP 占用生成锁时 API 任务等待。服务重启保留 queued 任务，
中断的 running 任务在 GPU 锁释放后标为 failed，**不会自动重跑**。

官方参考：
[接口概览](https://platform.minimaxi.com/docs/api-reference/api-overview)、
[创建](https://platform.minimaxi.com/docs/api-reference/video-generation-v2-create)、
[查询](https://platform.minimaxi.com/docs/api-reference/video-generation-v2-query)、
[列表](https://platform.minimaxi.com/docs/api-reference/video-generation-v2-list)、
[取消／删除](https://platform.minimaxi.com/docs/api-reference/video-generation-v2-delete)。

## 已有实测与限制

历史记录：RTX A2000 12GB，CUDA 12.8，Q4 文本编码器与 VAEs。
以下是引擎日志中的 **generate_video 耗时**，不是外部计时或稳定性能承诺：

| 模型／场景        | 画布      | 采样步数 | 耗时      |
| ----------------- | --------- | -------- | --------- |
| standard／狐狸    | 640×384  | 20       | 684.41 秒 |
| hyperflow／狐狸   | 640×384  | 6        | 239.06 秒 |
| hyperflow／仪表盘 | 960×544  | 6        | 546.22 秒 |
| hyperflow／熊猫   | 1088×608 | 6        | 716.31 秒 |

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
python3 -m pip install -r requirements-api.txt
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

新增 HTTP API 已通过 26 个测试（含实际 HTTP 鉴权、错误结构、任务生命周期、
分页过滤、队列、图片校验、7000 字符边界和下载），仅含源码的迁移副本也通过。
2026-11-28 另使用真实 HTTP 请求提交 HyperFlow 首帧图生视频任务：
创建、轮询至 `succeeded`、124 帧 640×384 视频和 32 kHz 双声道音频检查、
ffmpeg 完整解码均通过。该测试没有调用官方云端 API，测试服务结束后已停止。
尾帧和首尾帧的参数映射有测试覆盖，但未重新进行真实 CUDA 画质验证。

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
