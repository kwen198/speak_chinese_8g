实时翻译（本地同传工作台）
Copyright (C) 2026 项目作者

本仓库代码依 **GNU AGPL-3.0-only** 授权发布（全文见 LICENSE）。
原因：本项目核心模块 `orchestrator/boundary.py`（LocalAgreement-2 语义句界）
逐字移植自 [@febilly 的 realtime-subtitle](https://github.com/febilly/realtime-subtitle)
（**AGPL-3.0**），增长窗重扫、句界与前缀剥离等设计亦承接该上游；
依 AGPL §5，含其代码的衍生作品整体必须以 AGPL-3.0 继续分发。
实时中文克隆配音、一键端点、分频监听防自激等为本项目自研，同样以 AGPL 释出。

致谢：实时字幕的增长窗重扫、句界与前缀剥离逻辑移植自 @febilly 的开源项目
realtime-subtitle（AGPL-3.0）；流式翻译使用 Hy-MT2-1.8B-StreamRevise；
实时中文克隆配音、一键端点与分频监听为本机自研实现。
上游仓库：https://github.com/febilly/realtime-subtitle

本仓库**不包含任何模型权重与 llama.cpp 二进制**，用户需按
`models/模型下载说明.md` 自行下载；第三方组件的许可以其原始仓库为准，
摘要如下（分发/使用前请逐条确认）：

- Qwen3-ASR（阿里 Qwen）：Apache-2.0
- Hy-MT2-StreamRevise（腾讯混元）：Apache-2.0
- Kokoro-82M：Apache-2.0
- realtime-subtitle（上游，代码来源之一）：AGPL-3.0
- Audio8-TTS-Preview-0.1b：Audio8 Community License v1.0（以模型仓库 LICENSE 原文为准）
  · 非商用：可自由使用/修改/**再分发**（须保留该许可 + 署名 Licensor=Audio8）；  · 商用：**年营收 < 200 万美元**免授权费可直接商用；≥ 200 万美元须先向版权方取得书面商用许可；
  · 通用条件：不得用于冒充他人、误导性内容；按当地法规披露 AI 生成内容；不含任何商标授权。
  本仓库不捆绑权重（体积与镜像下载体验考虑），由用户按 models/模型下载说明.md 自行下载。
- llama.cpp（llama-server 二进制由用户自备）：MIT
- pyttsx3 / SAPI5、edge-tts：随各自上游许可

使用本产品生成的音频/字幕属于 AI 生成内容，对外发布时请按当地法规
（如中国《生成式AI服务管理暂行办法》及平台规则）添加显著标识。
