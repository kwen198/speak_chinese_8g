# 实时翻译（本地同传工作台）

> 把电脑里正在播放的外语声音（会议 / 直播 / 视频），**实时**变成中文字幕，
> 还可以用**说话人自己的音色**把中文念给你听——全流程跑在本机，不联网、不上传音频。

单卡 8GB NVIDIA（RTX 3060/4060/5060/2070S级别即可）；ASR→翻译→TTS 全链路本地推理；
首字幕实测 0.5–0.9 秒，字幕两步展示（原文先上屏、译文原位替换）。
「对着麦克风说中文→用你的声音回播外语」「听说双译」等双向同传能力已在内部验收，将随 v2 发布（v1 界面未开放麦克风采集）。

## 你会得到什么（v1）

- **实时中文字幕**：系统声音进来 → 原文先上屏、译文原位替换（两步展示，不等翻译）。
- **克隆同传**：用当前说话人的原声实时播中文译文（零样本音色克隆，无需预录）。
- **分频监听防自激**：外放音箱场景下「自己译音喂回自己」的老问题，用声道分离治理，播报期字幕不断流。
- **桌面浮窗**、纯字幕 / 系统声兜底等多种档位。

v1 **8G显卡塞不下不做**（后续再看工程优化）：麦克风说译发布、离线视频字幕、离线配音导出、批量、分角色克隆。

## 快速开始（普通用户：下载完整包）

1. **Releases** 页下载 `实时翻译_v1_full.zip`（约 6.4GB，含 Python 运行时与 llama 二进制）。
2. 解压到非系统盘（如 `D:\`），**不要只拷 .bat**。
3. 双击 **`下载模型.bat`**：自动检测并下载 3 组模型（约 4.8GB，hf-mirror 优先、断点续传、
   SHA-256 校验）。极端网络下可按 [`models/模型下载说明.md`](models/模型下载说明.md) 手动放入
   包里已建好的 `models/hy-mt2/`、`models/qwen3_asr_q6/`、`models/audio8_tts_0.1b/`。
4. 双击 `检查环境.bat` → 显示「检查通过」。
5. 双击 `启动_实时翻译.bat` → 浏览器自动打开 `http://127.0.0.1:8770` → 点「克隆同传」或「纯字幕」→「开始实时字幕」。

完整图文与场景建议：[`使用手册_v1.md`](使用手册_v1.md)。

## 硬件要求（理论适用）

| 级别 | 配置 | 说明 |
|---|---|---|
| 系统 | Windows 10/11 x64 | 依赖 WASAPI 回环采集，不支持 macOS/Linux（未适配） |
| GPU | **NVIDIA ≥8GB 显存**（推荐） | 实测基线 RTX 5050 Laptop 8GB：驻留峰值 ≤6.6GB |
| GPU 下限 | NVIDIA 6GB | 纯字幕稳；播报档会频繁触发显存保护自动降级 |
| 架构 | Turing(sm_75) ~ Blackwell(sm_120) | 包内 PyTorch 编译架构范围；GTX 10 系及更老不支持 |
| AMD / Intel Arc / 核显 | ❌ 不在 v1 支持范围 | 包内仅 llama-cuda + CUDA torch；需自行换 Vulkan 构建（开发者路线） |
| 磁盘 | ~12GB 可用 | 运行时 6.5GB + 模型 4.8GB + 输出余量 |

## 源码模式（开发者）

本仓库只含代码，**不含** `runtime/`、`bin/`、模型权重。想从源码跑：

```bash
# 1) 依赖（Python 3.11+；建议 conda/venv）
pip install -r requirements.txt
# GPU 推理侧另需: torch(cu128) transformers qwen_asr av（发布完整包已内置）

# 2) 二进制：自备 llama.cpp ≥b5xxx 的 CUDA 构建（llama-server / llama-tts）
#    放到 ./bin/llama-cuda/（或改 config.yaml 路径）

# 3) 模型：按 models/模型下载说明.md 下载放入 models/ 对应目录

# 4) 启动（无 runtime 时 .bat 会回退用系统 python 并提示）
python launcher.py            # 检查+启动，浏览器开 http://127.0.0.1:8770
python launcher.py --check    # 只查环境/模型缺项
python launcher.py --stop     # 停止本目录启动的服务
```

## 目录结构

```
├─ launcher.py            一键检查/启动/停止（路径全部相对，无盘符依赖）
├─ config.yaml            运行配置（模型放对目录后无需改动）
├─ workbench/             FastAPI 工作台 + 前端（:8770）
├─ orchestrator/          采集→ASR→翻译→TTS→播报 编排器与 provider 链
├─ workers/               GPU 侧常驻 worker（ASR / Audio8 / Kokoro-TTS / pyttsx3 / edge）
├─ tools/overlay.py       桌面浮窗
├─ assets/ref/default.wav 出厂克隆参考音
├─ models/                模型目录（需自行下载，见下载说明）
└─ 5 个 .bat              检查/启动/停止/快捷方式/下载说明
```

## 模型与许可（发布前必读）

本仓库ASR+LLM依 **GNU AGPL-3.0-only** 开源（见 [LICENSE](LICENSE)）——因核心句界模块
移植自 AGPL-3.0 的上游 [realtime-subtitle](https://github.com/febilly/realtime-subtitle)，
衍生作品整体按 AGPL 继续分发。你可以自由运行/研究/修改/再分发，但**分发衍生版或
把它做成网络服务时，必须同样以 AGPL 开源并提供源码**。第三方模型许可摘要与你的义务见
[NOTICE.md](NOTICE.md)——要点：

- **本仓库与 Release 不分发任何模型权重**（各模型按说明由用户自行从 HF 下载）。
- Audio8-TTS：**Audio8 Community License v1.0**——非商用可自由使用/再分发（保留许可+署名）；商用年营收 <200 万美元免授权，≥ 则须向版权方取得书面许可；禁止冒充真人、要求 AI 生成内容披露。
- Hy-MT2 / Qwen3-ASR / Kokoro：Apache-2.0。llama.cpp：MIT。realtime-subtitle（代码来源之一）：AGPL-3.0，详见 NOTICE 致谢。
- 生成的配音/字幕属 AI 内容，对外发布请按平台与法规**添加显著标识**；不得用于冒充他人。

## 致谢

实时字幕的增长窗重扫、句界与前缀剥离逻辑移植自 @febilly 的开源项目
[realtime-subtitle](https://github.com/febilly/realtime-subtitle)（AGPL-3.0）；
流式翻译使用 Hy-MT2-1.8B-StreamRevise；实时中文克隆配音、一键端点与
分频监听为本项目自研实现。

## 免责声明

按「现状」提供，无担保；请遵守当地法律与平台规则，对自己的使用行为负责。

