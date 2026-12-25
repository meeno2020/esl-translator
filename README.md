# ESL Translator — 实时双语翻译与会议助手

本地优先、轻量解耦的实时双语翻译桌面工具（Windows 优先，预留 macOS 跨平台接口）。

## 核心特性

- **系统声音实时双语字幕**：免驱 Windows WASAPI Loopback 采集（支持音频设备热插拔自动重连）、无爆音流式重采样、Silero VAD 智能能量谷底切句、说话中实时草稿听写与流式草稿翻译。
- **可插拔多引擎 ASR**：
  - `api` 模式：调用标准 OpenAI `/v1/audio/transcriptions` 接口（对接独立纯 CPU 服务 [NOGPULLM](file:///D:/NOGPULLM)、自建 Whisper 服务、或 OpenAI / Groq 云端 API）；
  - `sensevoice` 模式：本地纯 CPU 轻量推理（0 显存）；
  - `whisper` 模式（可选 `[gpu]` 扩展）：本地 GPU/CPU 高精度识别，支持重口音热词 `initial_prompt`。
- **统一「模型服务」凭证管理**：支持本地 `llama.cpp` / `Ollama` 及云端 `DeepSeek` / `OpenAI` 等任意 OpenAI 兼容接口；内置针对非母语口音（印度/韩国/香港等）的语义纠偏与多套场景热词预设。
- **反向同传（Push-to-Talk）**：按住右 Ctrl 说中文 → 译英文 → `edge-tts` 合成 → 注入虚拟声卡（VB-Cable `CABLE Input`）。
- **逐字稿自动落盘与实时全文检索**：SQLite + FTS5 + 中文子串检索，支持实时自动滚屏、自定义/AI 智能命名、导出 `SRT / TXT / VTT / JSON`。
- **AI 实时分析助手侧边栏**：支持「实时追踪」自动刷新要点与英文回复建议，支持对任意历史会话生成 Markdown 会议纪要与待办。

## 快速开始

```powershell
# 1. 轻量瘦客户端安装（不含 CUDA/Whisper 巨型运行库，对接云端或外部 ASR/LLM 服务）
uv sync

# （可选）如需本地内置 NVIDIA GPU 版 faster-whisper：
uv sync --extra gpu

# 2. 启动悬浮窗主程序
uv run esl-translator
```

首次启动后点击悬浮窗顶部 **「设置 → 模型服务」** 配置您的本地或云端 LLM / ASR 接口即可使用。
