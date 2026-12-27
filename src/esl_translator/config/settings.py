"""Application configuration models and YAML/env loader."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class AppSection(BaseModel):
    log_level: str = "INFO"
    models_dir: str = "models"
    data_dir: str = "data"


class AudioSection(BaseModel):
    loopback_device: str = ""
    target_sample_rate: int = 16000
    chunk_ms: int = 64


class VadSection(BaseModel):
    model_name: str = "silero_vad.onnx"
    threshold: float = 0.45
    min_silence_duration: float = 0.25
    min_speech_duration: float = 0.20
    max_speech_duration: float = 4.0
    partial_interval: float = 0.50


class AsrSection(BaseModel):
    api_base_url: str = "http://127.0.0.1:8091/v1"
    api_key: str = ""
    api_model: str = "sensevoice"
    language: str = "auto"
    initial_prompt: str = ""
    timeout_seconds: float = 15.0


class LLMProviderConfig(BaseModel):
    base_url: str
    api_key: str = ""
    model: str


class TranslationSection(BaseModel):
    enabled: bool = True
    skip_same_language: bool = True
    accent_correction: bool = True
    glossary: str = ""
    active_provider: str = "llama_cpp"
    source_lang: str = "auto"
    target_lang: str = "中文"
    context_window: int = 3
    temperature: float = 0.2
    timeout_seconds: float = 10.0
    providers: dict[str, LLMProviderConfig] = Field(
        default_factory=lambda: {
            "llama_cpp": LLMProviderConfig(
                base_url="http://127.0.0.1:8086/v1",
                api_key="sk-local",
                model="Qwen3-8B",
            ),
            "ollama": LLMProviderConfig(
                base_url="http://localhost:11434/v1",
                api_key="ollama",
                model="qwen2.5:7b",
            ),
            "deepseek": LLMProviderConfig(
                base_url="https://api.deepseek.com/v1",
                api_key="",
                model="deepseek-chat",
            ),
            "custom": LLMProviderConfig(
                base_url="https://api.openai.com/v1",
                api_key="",
                model="gpt-4o-mini",
            ),
        }
    )

    def get_active_provider(self) -> LLMProviderConfig:
        if self.active_provider not in self.providers:
            raise ValueError(
                f"Unknown translation provider '{self.active_provider}'. "
                f"Available: {list(self.providers.keys())}"
            )
        return self.providers[self.active_provider]


class OverlaySection(BaseModel):
    width: int = 920
    height: int = 180
    opacity: float = 0.85
    font_family: str = "Microsoft YaHei UI"
    source_font_size: int = 15
    target_font_size: int = 20
    max_items: int = 2
    show_source: bool = True
    always_on_top: bool = True
    theme: str = "dark"            # dark | light
    auto_hide_toolbar: bool = True
    stealth_mode: bool = False


class ReverseSection(BaseModel):
    enabled: bool = True
    hotkey: str = "ctrl_r"
    mic_device: str = ""
    output_device: str = ""
    source_lang: str = "zh"
    target_lang: str = "English"
    tts_engine: str = "edge"
    tts_voice: str = "en-US-AndrewNeural"
    tts_rate: str = "+5%"


class AnalysisSection(BaseModel):
    use_separate_provider: bool = False
    provider: str = "deepseek"
    context_utterances: int = 40
    temperature: float = 0.3
    timeout_seconds: float = 45.0
    no_think: bool = True


class GlossaryPreset(BaseModel):
    name: str
    initial_prompt: str = ""
    glossary: str = ""


class ObsSection(BaseModel):
    port: int = 18080
    display_mode: str = "bilingual"  # bilingual | target_only | source_only
    font_size: int = 36
    profanity_filter: bool = True
    banned_words: str = ""


class AppSettings(BaseModel):
    app: AppSection = Field(default_factory=AppSection)
    audio: AudioSection = Field(default_factory=AudioSection)
    vad: VadSection = Field(default_factory=VadSection)
    asr: AsrSection = Field(default_factory=AsrSection)
    translation: TranslationSection = Field(default_factory=TranslationSection)
    overlay: OverlaySection = Field(default_factory=OverlaySection)
    reverse: ReverseSection = Field(default_factory=ReverseSection)
    analysis: AnalysisSection = Field(default_factory=AnalysisSection)
    obs: ObsSection = Field(default_factory=ObsSection)
    active_preset: str = ""
    presets: list[GlossaryPreset] = Field(
        default_factory=lambda: [
            GlossaryPreset(
                name="通用跨国会议",
                initial_prompt="International business meeting with diverse accents.",
                glossary="KPI, OKR, ROI, SLA, Roadmap, Action Items, Follow-up",
            ),
            GlossaryPreset(
                name="技术研发 / 架构评审",
                initial_prompt="Technical software engineering and cloud architecture review.",
                glossary="Kubernetes, Docker, Microservices, API, Latency, QPS, Redis, PostgreSQL, CI/CD, PR",
            ),
            GlossaryPreset(
                name="产品 / 客户演示",
                initial_prompt="Product demo and customer Q&A session.",
                glossary="Workflow, Dashboard, Integration, Onboarding, Subscription, Enterprise",
            ),
        ]
    )

    def resolve_models_dir(self, base_dir: Path | None = None) -> Path:
        p = Path(self.app.models_dir)
        if not p.is_absolute():
            p = (base_dir or Path.cwd()) / p
        p.mkdir(parents=True, exist_ok=True)
        return p

    def resolve_data_dir(self, base_dir: Path | None = None) -> Path:
        p = Path(self.app.data_dir)
        if not p.is_absolute():
            p = (base_dir or Path.cwd()) / p
        p.mkdir(parents=True, exist_ok=True)
        return p


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_settings(
    config_path: Path | str | None = None,
    default_path: Path | str | None = None,
) -> AppSettings:
    """Load settings from config.default.yaml overlaid by config.yaml and env vars."""
    cwd = Path.cwd()
    default_file = Path(default_path) if default_path else cwd / "config.default.yaml"
    user_file = Path(config_path) if config_path else cwd / "config.yaml"

    merged: dict[str, Any] = {}
    if default_file.exists():
        merged = _deep_merge(merged, yaml.safe_load(default_file.read_text(encoding="utf-8")) or {})
    if user_file.exists():
        merged = _deep_merge(merged, yaml.safe_load(user_file.read_text(encoding="utf-8")) or {})

    settings = AppSettings.model_validate(merged)

    # Environment variable overrides for convenience and secret safety
    if env_provider := os.getenv("ESL_TRANSLATION_PROVIDER"):
        settings.translation.active_provider = env_provider.strip()
    if env_ds_key := os.getenv("DEEPSEEK_API_KEY"):
        if "deepseek" in settings.translation.providers and not settings.translation.providers["deepseek"].api_key:
            settings.translation.providers["deepseek"].api_key = env_ds_key.strip()
    if env_ollama_url := os.getenv("OLLAMA_BASE_URL"):
        if "ollama" in settings.translation.providers:
            settings.translation.providers["ollama"].base_url = env_ollama_url.strip()
    if env_ollama_model := os.getenv("OLLAMA_MODEL"):
        if "ollama" in settings.translation.providers:
            settings.translation.providers["ollama"].model = env_ollama_model.strip()

    return settings


def save_settings(settings: AppSettings, config_path: Path | str | None = None) -> Path:
    """Persist settings to config.yaml."""
    target = Path(config_path) if config_path else Path.cwd() / "config.yaml"
    data = settings.model_dump(mode="json")
    target.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return target
