# ESL Translator — 轻量解耦实时双语翻译与会议助手

**零内置大模型、零 CUDA 巨型依赖**的轻量实时双语翻译桌面客户端（Windows 优先，预留 macOS 跨平台接口）。所有语音识别（ASR）与大语言模型（LLM）均通过标准 OpenAI 兼容 HTTP 接口自由对接本地或云端服务。

## 核心特性

- **系统声音实时双语字幕**：免驱 Windows WASAPI Loopback 采集（支持音频设备热插拔自动重连）、无爆音流式重采样、Silero VAD 智能能量谷底切句、说话中实时草稿听写与流式草稿翻译。
- **统一「模型服务」凭证管理**：
  - **ASR 服务**：标准 OpenAI `/v1/audio/transcriptions` 接口，自由对接自建 GPU Whisper 服务、纯 CPU 伴侣服务 `NOGPULLM`、或 OpenAI / Groq 等云端 ASR；
  - **LLM 服务**：标准 OpenAI `/v1/chat/completions` 接口，自由对接本地 `llama.cpp` / `Ollama` 或云端 `DeepSeek` / `OpenAI`；内置重口音（印度/韩国/香港等）语义纠偏与多套场景热词预设。
- **反向同传（Push-to-Talk）**：按住右 Ctrl 说中文 → 译英文 → `edge-tts` 合成 → 注入虚拟声卡（VB-Cable `CABLE Input`）。
- **逐字稿自动落盘与实时全文检索**：SQLite + FTS5 + 中文子串检索，支持实时自动滚屏、手动/AI 智能命名、导出 `SRT / TXT / VTT / JSON`。
- **AI 实时分析助手侧边栏**：支持「实时追踪」自动刷新要点与英文回复建议，支持对任意历史会话生成 Markdown 会议纪要与待办。

## 快速开始

```powershell
# 1. 安装轻量客户端依赖（无 CUDA/PyTorch/大模型）
uv sync

# 2. 启动主程序
uv run esl-translator
```

首次启动后点击悬浮窗顶部 **「设置 → 模型服务」**，填入您的本地或云端 LLM 与 ASR 接口地址即可使用。运行日志自动记录于 `logs/esl_translator.log`。
