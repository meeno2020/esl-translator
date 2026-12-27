"""Real-time LLM meeting analysis & suggestion assistant."""

from __future__ import annotations

import time
from collections.abc import Iterator

from openai import APIConnectionError, AuthenticationError, OpenAI

from esl_translator.config.settings import LLMProviderConfig
from esl_translator.storage.database import UtteranceRecord

QUICK_PROMPTS: list[tuple[str, str]] = [
    (
        "总结要点",
        "请用简洁的要点（Bullet Points）总结到目前为止的核心讨论内容和已达成的结论。",
    ),
    (
        "提炼分歧",
        "请梳理目前讨论中的主要分歧点、潜在风险、以及尚未明确/待确认的问题。",
    ),
    (
        "英文回复建议",
        "结合刚刚的讨论语境，请给我 3 条专业、地道、高情商的英文发言/回复建议（按不同立场或语气区分），每条附上简短中文释义。",
    ),
    (
        "会议纪要与待办",
        "请根据以上逐字稿，输出一份结构化的 Markdown 会议纪要，包含：\n"
        "1. 会议主题与背景\n2. 核心讨论要点\n3. 关键决策\n4. 待办事项（Action Items，标注负责人与时间节点，若未提及则标待定）。",
    ),
]

ANALYSIS_SYSTEM_PROMPT = (
    "你是一位资深的双语跨国会议助理与战略顾问。\n"
    "你会收到一段实时会议或视频的双语逐字稿（可能包含印度、韩国、香港等非母语口音导致的少量语音识别偏差，请结合上下文准确理解）。\n"
    "请使用清晰、结构化的中文 Markdown 回答用户的提问；当用户需要英文发言建议时，提供地道自然的商务/技术英文表达。"
)


def format_transcript_context(
    utterances: list[UtteranceRecord],
    max_items: int = 40,
) -> str:
    """Format the most recent utterances into a compact, readable transcript block."""
    if not utterances:
        return ""
    recent = utterances[-max(1, max_items) :]
    lines: list[str] = []
    for u in recent:
        clock = time.strftime("%H:%M:%S", time.localtime(u.timestamp))
        speaker = "我方" if u.language == "self" else "对方/视频"
        line = f"[{clock}][{speaker}] {u.source_text}"
        if u.translated_text and u.translated_text != u.source_text:
            line += f"  | 译: {u.translated_text}"
        lines.append(line)
    return "\n".join(lines)


class MeetingAssistant:
    """Streaming LLM assistant for real-time Q&A, reply suggestions, and meeting minutes."""

    def __init__(
        self,
        provider: LLMProviderConfig,
        temperature: float = 0.3,
        timeout_seconds: float = 45.0,
        no_think: bool = True,
    ) -> None:
        self._provider = provider
        self._temperature = temperature
        self._no_think = no_think
        self._history: list[dict[str, str]] = []
        self._client = OpenAI(
            base_url=provider.base_url,
            api_key=provider.api_key or "not-needed",
            timeout=timeout_seconds,
            max_retries=0,
        )

    @property
    def model_label(self) -> str:
        return self._provider.model

    def reset_chat(self) -> None:
        self._history.clear()

    def generate_session_title(self, transcript_context: str) -> str:
        """Generate a concise 6-16 character Chinese/bilingual title for a session."""
        if not transcript_context.strip():
            return ""
        is_qwen3 = "qwen3" in self._provider.model.lower()
        prompt = (
            "请根据以下会议/视频逐字稿，生成一个简短准确的中文标题（6到16个字，可保留核心英文专有名词）。\n"
            "要求：只输出标题本身，不要引号、不要序号、不要任何解释。\n\n"
            f"{transcript_context[:2500]}"
        )
        if is_qwen3 and self._no_think:
            prompt = f"/no_think\n{prompt}"

        extra_kwargs: dict = {}
        if is_qwen3 and self._no_think:
            extra_kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

        resp = self._client.chat.completions.create(
            model=self._provider.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=40,
            **extra_kwargs,
        )
        raw = (resp.choices[0].message.content or "").strip()
        # Strip any <think>...</think> block if present
        if "</think>" in raw:
            raw = raw.split("</think>", 1)[1].strip()
        return raw.strip("《》\"'“”` \n\r")

    def ask_stream(
        self,
        question: str,
        transcript_context: str,
        agenda_context: str = "",
    ) -> Iterator[str]:
        cleaned_q = question.strip()
        if not cleaned_q:
            return

        is_qwen3 = "qwen3" in self._provider.model.lower()
        system_content = ANALYSIS_SYSTEM_PROMPT
        if agenda_context.strip():
            system_content += (
                "\n\n=== 本场会议 PPT / 演讲稿 / 直播大纲资料 ===\n"
                f"{agenda_context.strip()}"
            )
        if transcript_context.strip():
            system_content += f"\n\n=== 最新逐字稿上下文 ===\n{transcript_context.strip()}"
        else:
            system_content += "\n\n（当前尚未采集到逐字稿，请结合上述大纲资料或直接回答用户问题。）"

        user_payload = f"/no_think\n{cleaned_q}" if (is_qwen3 and self._no_think) else cleaned_q

        messages: list[dict[str, str]] = [{"role": "system", "content": system_content}]
        # Keep last 6 turns of follow-up chat history
        messages.extend(self._history[-12:])
        messages.append({"role": "user", "content": user_payload})

        extra_kwargs: dict = {}
        if is_qwen3 and self._no_think:
            extra_kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

        acc: list[str] = []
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
                                acc.append(before)
                                yield before
                            pending = pending[start_idx + len("<think>") :]
                            in_think = True
                        else:
                            if "<" in pending and pending.endswith(
                                tuple("<think>"[:i] for i in range(1, 7))
                            ):
                                break
                            if pending:
                                acc.append(pending)
                                yield pending
                                pending = ""
                            break
            if pending and not in_think:
                acc.append(pending)
                yield pending
        except APIConnectionError as exc:
            raise RuntimeError(
                f"无法连接分析模型 ({self._provider.base_url})，请检查本地服务或网络"
            ) from exc
        except AuthenticationError as exc:
            raise RuntimeError("分析模型 API Key 无效或未配置") from exc

        answer = "".join(acc).strip()
        if answer:
            self._history.append({"role": "user", "content": cleaned_q})
            self._history.append({"role": "assistant", "content": answer})

    def close(self) -> None:
        self._client.close()
