"""OpenAI-compatible streaming translator (supports Ollama, DeepSeek, OpenAI, etc.)."""

from __future__ import annotations

from collections.abc import Iterator

from loguru import logger
from openai import APIConnectionError, AuthenticationError, OpenAI

from esl_translator.config.settings import LLMProviderConfig


def _build_system_prompt(
    source_lang: str,
    target_lang: str,
    accent_correction: bool = True,
    glossary: str = "",
) -> str:
    src_hint = "源语言" if source_lang == "auto" else source_lang
    rules = [
        f"你是一位专业的实时同声传译译员。请将用户输入的{src_hint}口语准确、自然、简洁地翻译为{target_lang}。",
        "规则：",
        "1. 只输出译文，不要任何解释、引号、前缀或额外说明。",
        "2. 保持口语自然流畅，结合上下文正确处理代词与专业术语。",
        "3. 如果输入已经是目标语言，直接润色输出，不要翻译成其他语言。",
    ]
    if accent_correction:
        rules.append(
            "4. 输入来自实时语音识别，发言人可能带有非母语口音（如印度、韩国、香港口音）并夹杂中英文，若存在明显的同音误识别或断词偏差，请先结合上下文语义合理纠偏后再准确翻译。"
        )
    if glossary.strip():
        rules.append(f"5. 重点参考术语/人名表（优先保留或准确对应）：{glossary.strip()}")
    return "\n".join(rules)


class OpenAICompatibleTranslator:
    """Unified streaming translator for Ollama (local) and DeepSeek/OpenAI (cloud)."""

    def __init__(
        self,
        provider: LLMProviderConfig,
        temperature: float = 0.2,
        timeout_seconds: float = 15.0,
        accent_correction: bool = True,
        glossary: str = "",
    ) -> None:
        self._provider = provider
        self._temperature = temperature
        self._timeout = timeout_seconds
        self._accent_correction = accent_correction
        self._glossary = glossary
        self._client = OpenAI(
            base_url=provider.base_url,
            api_key=provider.api_key or "not-needed",
            timeout=timeout_seconds,
            max_retries=0,
        )

    @property
    def model(self) -> str:
        return self._provider.model

    @property
    def base_url(self) -> str:
        return self._provider.base_url

    def translate_stream(
        self,
        text: str,
        source_lang: str = "auto",
        target_lang: str = "中文",
        context: list[tuple[str, str]] | None = None,
    ) -> Iterator[str]:
        cleaned = text.strip()
        if not cleaned:
            return

        is_qwen3 = "qwen3" in self._provider.model.lower()
        user_content = f"/no_think\n{cleaned}" if is_qwen3 else cleaned

        messages: list[dict[str, str]] = [
            {
                "role": "system",
                "content": _build_system_prompt(
                    source_lang,
                    target_lang,
                    accent_correction=self._accent_correction,
                    glossary=self._glossary,
                ),
            }
        ]
        if context:
            for prev_src, prev_dst in context:
                if prev_src and prev_dst:
                    messages.append({"role": "user", "content": prev_src})
                    messages.append({"role": "assistant", "content": prev_dst})
        messages.append({"role": "user", "content": user_content})

        extra_kwargs: dict = {}
        if is_qwen3:
            extra_kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

        try:
            stream = self._client.chat.completions.create(
                model=self._provider.model,
                messages=messages,  # type: ignore[arg-type]
                temperature=self._temperature,
                stream=True,
                **extra_kwargs,
            )
            in_think = False
            pending = ""
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if not delta or not delta.content:
                    continue
                pending += delta.content
                # Strip <think>...</think> blocks if a local reasoning model still emits them
                while True:
                    if in_think:
                        end_idx = pending.find("</think>")
                        if end_idx == -1:
                            pending = ""
                            break
                        pending = pending[end_idx + len("</think>") :].lstrip("\r\n ")
                        in_think = False
                    else:
                        start_idx = pending.find("<think>")
                        if start_idx != -1:
                            before = pending[:start_idx]
                            if before:
                                yield before
                            pending = pending[start_idx + len("<think>") :]
                            in_think = True
                        else:
                            # Hold back partial "<think" prefix at boundary
                            if "<" in pending and pending.endswith(tuple("<think>"[:i] for i in range(1, 7))):
                                break
                            if pending:
                                yield pending
                                pending = ""
                            break
            if pending and not in_think:
                yield pending
        except APIConnectionError as exc:
            raise RuntimeError(f"无法连接翻译服务 ({self._provider.base_url})，请检查 Ollama 或网络") from exc
        except AuthenticationError as exc:
            raise RuntimeError("翻译 API Key 无效或未配置，请检查 config.yaml") from exc

    def translate(
        self,
        text: str,
        source_lang: str = "auto",
        target_lang: str = "中文",
        context: list[tuple[str, str]] | None = None,
    ) -> str:
        parts = list(
            self.translate_stream(
                text, source_lang=source_lang, target_lang=target_lang, context=context
            )
        )
        return "".join(parts).strip()

    def health_check(self) -> tuple[bool, str]:
        try:
            reply = self.translate("Hello", source_lang="en", target_lang="中文")
            return True, f"OK ({self._provider.model} -> {reply})"
        except Exception as exc:
            logger.warning("Translator health check failed: {}", exc)
            return False, str(exc)

    def close(self) -> None:
        self._client.close()
