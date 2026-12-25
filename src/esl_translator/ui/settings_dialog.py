"""Graphical settings dialog for ESL Translator with a dedicated Model Services tab."""

from __future__ import annotations

import copy
import threading
from typing import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from esl_translator.asr.openai_compat import OpenAICompatibleASREngine
from esl_translator.audio.base import AudioDeviceInfo
from esl_translator.audio.mic_and_output import play_audio_to_device
from esl_translator.config.settings import AppSettings, GlossaryPreset, LLMProviderConfig
from esl_translator.core.reverse import HOTKEY_LABELS
from esl_translator.translate.openai_compat import OpenAICompatibleTranslator
from esl_translator.tts.edge_tts_engine import EDGE_VOICE_PRESETS, EdgeTTSEngine


class SettingsDialog(QDialog):
    """Tabbed settings editor with centralized Model Services (LLM/ASR/TTS) management."""

    _test_result_signal = Signal(bool, str)
    _asr_test_signal = Signal(bool, str)
    _tts_test_signal = Signal(bool, str)

    def __init__(
        self,
        settings: AppSettings,
        audio_devices: list[AudioDeviceInfo] | None = None,
        mic_devices: list[AudioDeviceInfo] | None = None,
        output_devices: list[AudioDeviceInfo] | None = None,
        on_save: Callable[[AppSettings], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._working = copy.deepcopy(settings)
        self._audio_devices = audio_devices or []
        self._mic_devices = mic_devices or []
        self._output_devices = output_devices or []
        self._on_save = on_save

        self.setWindowTitle("ESL Translator — 设置")
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        self.resize(640, 580)

        self._test_result_signal.connect(self._on_test_result)
        self._asr_test_signal.connect(self._on_asr_test_result)
        self._tts_test_signal.connect(self._on_tts_test_result)
        self._build_ui()
        self._load_provider_fields(self._working.translation.active_provider)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        tabs = QTabWidget(self)
        tabs.addTab(self._build_models_tab(), "模型服务")
        tabs.addTab(self._build_translation_tab(), "翻译与口音")
        tabs.addTab(self._build_asr_tab(), "语音与音频")
        tabs.addTab(self._build_reverse_tab(), "反向同传 (PTT)")
        tabs.addTab(self._build_analysis_tab(), "AI 实时分析")
        tabs.addTab(self._build_overlay_tab(), "字幕外观")
        root.addWidget(tabs)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Save).setText("保存并应用")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    # ------------------------------------------------------------------
    # Tab 1: Centralized Model Services (Local & Cloud LLM + ASR)
    # ------------------------------------------------------------------
    def _build_models_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(10)

        # Group 1: LLM Providers Pool
        llm_box = QGroupBox("大语言模型服务（翻译 & AI 分析共用凭证池）")
        llm_form = QFormLayout(llm_box)
        llm_form.setSpacing(8)

        self._provider_combo = QComboBox()
        for name in ("llama_cpp", "deepseek", "ollama", "custom"):
            self._provider_combo.addItem(name)
        idx = self._provider_combo.findText(self._working.translation.active_provider)
        if idx >= 0:
            self._provider_combo.setCurrentIndex(idx)
        self._provider_combo.currentTextChanged.connect(self._on_provider_changed)
        llm_form.addRow("服务提供方:", self._provider_combo)

        self._base_url_edit = QLineEdit()
        self._base_url_edit.setPlaceholderText("如 http://127.0.0.1:8086/v1 或 https://api.deepseek.com/v1")
        llm_form.addRow("Base URL:", self._base_url_edit)

        key_row = QHBoxLayout()
        self._api_key_edit = QLineEdit()
        self._api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self._api_key_edit.setPlaceholderText("本地服务留空/任意；云端填入 API Key")
        key_row.addWidget(self._api_key_edit)
        toggle_key_btn = QPushButton("显示")
        toggle_key_btn.setFixedWidth(52)
        toggle_key_btn.clicked.connect(self._toggle_api_key_visibility)
        self._toggle_key_btn = toggle_key_btn
        key_row.addWidget(toggle_key_btn)
        llm_form.addRow("API Key:", key_row)

        self._model_edit = QLineEdit()
        llm_form.addRow("模型名称:", self._model_edit)

        test_row = QHBoxLayout()
        self._test_btn = QPushButton("测试 LLM 连通性")
        self._test_btn.clicked.connect(self._run_connectivity_test)
        test_row.addWidget(self._test_btn)
        self._test_status = QLabel("未测试")
        self._test_status.setWordWrap(True)
        test_row.addWidget(self._test_status, stretch=1)
        llm_form.addRow("状态检测:", test_row)

        layout.addWidget(llm_box)

        # Group 2: ASR Service (Remote/Standalone OpenAI-compatible API or Built-in)
        asr_box = QGroupBox("语音识别服务（ASR：独立服务 / 云端 API / 本地内置）")
        asr_form = QFormLayout(asr_box)
        asr_form.setSpacing(8)

        self._asr_engine_combo = QComboBox()
        self._asr_engine_combo.addItem("api (独立服务 NOGPULLM / Mega / OpenAI / Groq)", "api")
        self._asr_engine_combo.addItem("whisper (本地内置 GPU/CPU 高精度)", "whisper")
        self._asr_engine_combo.addItem("sensevoice (本地内置 纯CPU轻量)", "sensevoice")
        e_idx = self._asr_engine_combo.findData(self._working.asr.engine)
        if e_idx >= 0:
            self._asr_engine_combo.setCurrentIndex(e_idx)
        asr_form.addRow("ASR 运行模式:", self._asr_engine_combo)

        self._asr_api_url_edit = QLineEdit(self._working.asr.api_base_url)
        self._asr_api_url_edit.setPlaceholderText("如 http://127.0.0.1:8091/v1 或 https://api.openai.com/v1")
        asr_form.addRow("ASR Base URL:", self._asr_api_url_edit)

        self._asr_api_key_edit = QLineEdit(self._working.asr.api_key)
        self._asr_api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self._asr_api_key_edit.setPlaceholderText("本地独立服务留空；云端填入 API Key")
        asr_form.addRow("ASR API Key:", self._asr_api_key_edit)

        self._asr_api_model_edit = QLineEdit(self._working.asr.api_model)
        self._asr_api_model_edit.setPlaceholderText("sensevoice / whisper-1 / whisper-large-v3-turbo")
        asr_form.addRow("ASR 模型名:", self._asr_api_model_edit)

        asr_test_row = QHBoxLayout()
        self._asr_test_btn = QPushButton("测试 ASR 连通性")
        self._asr_test_btn.clicked.connect(self._run_asr_test)
        asr_test_row.addWidget(self._asr_test_btn)
        self._asr_test_status = QLabel("未测试（仅 api 模式需要）")
        self._asr_test_status.setWordWrap(True)
        asr_test_row.addWidget(self._asr_test_status, stretch=1)
        asr_form.addRow("ASR 测活:", asr_test_row)

        self._models_dir_edit = QLineEdit(self._working.app.models_dir)
        self._models_dir_edit.setPlaceholderText("本地模型目录，如 models 或 d:/MegaSince2026/models/esl_asr")
        asr_form.addRow("本地模型目录:", self._models_dir_edit)

        layout.addWidget(asr_box)
        layout.addStretch(1)
        return page

    # ------------------------------------------------------------------
    # Tab 2: Translation & Accent Correction
    # ------------------------------------------------------------------
    def _build_translation_tab(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        form.setSpacing(10)

        self._src_lang_edit = QLineEdit(self._working.translation.source_lang)
        self._src_lang_edit.setPlaceholderText("auto / en / zh / ja")
        form.addRow("源语言:", self._src_lang_edit)

        self._dst_lang_edit = QLineEdit(self._working.translation.target_lang)
        self._dst_lang_edit.setPlaceholderText("中文 / English")
        form.addRow("目标语言:", self._dst_lang_edit)

        self._tr_enabled_chk = QCheckBox("开启实时翻译")
        self._tr_enabled_chk.setChecked(self._working.translation.enabled)
        form.addRow("", self._tr_enabled_chk)

        self._skip_same_chk = QCheckBox("同语种自动免译（如中文视频 + 中文目标）")
        self._skip_same_chk.setChecked(self._working.translation.skip_same_language)
        form.addRow("", self._skip_same_chk)

        self._accent_chk = QCheckBox("开启重口音语义纠偏（针对印/韩/港等非母语口音）")
        self._accent_chk.setChecked(self._working.translation.accent_correction)
        form.addRow("", self._accent_chk)

        self._glossary_edit = QPlainTextEdit(self._working.translation.glossary)
        self._glossary_edit.setPlaceholderText("可选：填入会议专有名词/人名，如 Kubernetes, Q4 OKR, Latency")
        self._glossary_edit.setFixedHeight(76)
        form.addRow("会议术语表:", self._glossary_edit)

        preset_row = QHBoxLayout()
        self._preset_combo = QComboBox()
        self._reload_preset_combo()
        preset_row.addWidget(self._preset_combo, stretch=1)

        apply_preset_btn = QPushButton("应用预设")
        apply_preset_btn.clicked.connect(self._apply_selected_preset)
        preset_row.addWidget(apply_preset_btn)

        save_preset_btn = QPushButton("存为新预设")
        save_preset_btn.clicked.connect(self._save_as_new_preset)
        preset_row.addWidget(save_preset_btn)

        del_preset_btn = QPushButton("删除")
        del_preset_btn.setFixedWidth(48)
        del_preset_btn.clicked.connect(self._delete_selected_preset)
        preset_row.addWidget(del_preset_btn)

        form.addRow("场景热词预设:", preset_row)
        return page

    def _reload_preset_combo(self) -> None:
        self._preset_combo.clear()
        self._preset_combo.addItem("（自定义 / 未选预设）", "")
        for p in self._working.presets:
            self._preset_combo.addItem(p.name, p.name)
        if self._working.active_preset:
            idx = self._preset_combo.findData(self._working.active_preset)
            if idx >= 0:
                self._preset_combo.setCurrentIndex(idx)

    def _apply_selected_preset(self) -> None:
        name = str(self._preset_combo.currentData() or "")
        if not name:
            return
        for p in self._working.presets:
            if p.name == name:
                self._glossary_edit.setPlainText(p.glossary)
                self._initial_prompt_edit.setPlainText(p.initial_prompt)
                self._working.active_preset = p.name
                break

    def _save_as_new_preset(self) -> None:
        name, ok = QInputDialog.getText(self, "保存场景预设", "请输入预设名称（如：产品客户周会）：")
        if not ok or not name.strip():
            return
        clean_name = name.strip()
        new_preset = GlossaryPreset(
            name=clean_name,
            initial_prompt=self._initial_prompt_edit.toPlainText().strip(),
            glossary=self._glossary_edit.toPlainText().strip(),
        )
        self._working.presets = [p for p in self._working.presets if p.name != clean_name]
        self._working.presets.append(new_preset)
        self._working.active_preset = clean_name
        self._reload_preset_combo()

    def _delete_selected_preset(self) -> None:
        name = str(self._preset_combo.currentData() or "")
        if not name:
            return
        self._working.presets = [p for p in self._working.presets if p.name != name]
        if self._working.active_preset == name:
            self._working.active_preset = ""
        self._reload_preset_combo()

    # ------------------------------------------------------------------
    # Tab 3: Audio & Local ASR Tuning
    # ------------------------------------------------------------------
    def _build_asr_tab(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        form.setSpacing(10)

        self._whisper_model_combo = QComboBox()
        for m in ("large-v3-turbo", "large-v3", "medium", "small"):
            self._whisper_model_combo.addItem(m)
        w_idx = self._whisper_model_combo.findText(self._working.asr.whisper_model)
        if w_idx >= 0:
            self._whisper_model_combo.setCurrentIndex(w_idx)
        form.addRow("内置 Whisper 模型:", self._whisper_model_combo)

        self._whisper_device_combo = QComboBox()
        for d in ("auto", "cuda", "cpu"):
            self._whisper_device_combo.addItem(d)
        d_idx = self._whisper_device_combo.findText(self._working.asr.whisper_device)
        if d_idx >= 0:
            self._whisper_device_combo.setCurrentIndex(d_idx)
        form.addRow("内置 Whisper 设备:", self._whisper_device_combo)

        self._sv_int8_chk = QCheckBox("内置 SenseVoice 使用 int8 量化（取消勾选则用更高精度 FP32）")
        self._sv_int8_chk.setChecked(self._working.asr.use_int8)
        form.addRow("", self._sv_int8_chk)

        self._initial_prompt_edit = QPlainTextEdit(self._working.asr.initial_prompt)
        self._initial_prompt_edit.setPlaceholderText(
            "ASR 热词提示（例: Technical meeting discussing Kubernetes, AWS, API latency）"
        )
        self._initial_prompt_edit.setFixedHeight(64)
        form.addRow("ASR 热词提示:", self._initial_prompt_edit)

        self._device_combo = QComboBox()
        self._device_combo.addItem("自动使用系统默认播放设备（支持热插拔重连）", "")
        for dev in self._audio_devices:
            label = f"{dev.name} ({dev.sample_rate}Hz)" + (" [默认]" if dev.is_default else "")
            self._device_combo.addItem(label, dev.name)
        if self._working.audio.loopback_device:
            cur_idx = self._device_combo.findData(self._working.audio.loopback_device)
            if cur_idx >= 0:
                self._device_combo.setCurrentIndex(cur_idx)
        form.addRow("系统声音设备:", self._device_combo)

        self._vad_silence_spin = QDoubleSpinBox()
        self._vad_silence_spin.setRange(0.15, 1.50)
        self._vad_silence_spin.setSingleStep(0.05)
        self._vad_silence_spin.setSuffix(" 秒")
        self._vad_silence_spin.setValue(self._working.vad.min_silence_duration)
        form.addRow("静音切句阈值:", self._vad_silence_spin)

        self._vad_max_spin = QDoubleSpinBox()
        self._vad_max_spin.setRange(2.5, 15.0)
        self._vad_max_spin.setSingleStep(0.5)
        self._vad_max_spin.setSuffix(" 秒")
        self._vad_max_spin.setValue(self._working.vad.max_speech_duration)
        form.addRow("单句最长切分:", self._vad_max_spin)

        self._vad_partial_spin = QDoubleSpinBox()
        self._vad_partial_spin.setRange(0.25, 2.0)
        self._vad_partial_spin.setSingleStep(0.05)
        self._vad_partial_spin.setSuffix(" 秒")
        self._vad_partial_spin.setValue(self._working.vad.partial_interval)
        form.addRow("实时刷新间隔:", self._vad_partial_spin)

        return page

    # ------------------------------------------------------------------
    # Tab 4: Reverse Interpretation (PTT)
    # ------------------------------------------------------------------
    def _build_reverse_tab(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        form.setSpacing(10)

        self._rev_enabled_chk = QCheckBox("启用反向同传（按住快捷键说中文 → 译英文 → 播报至虚拟麦克风）")
        self._rev_enabled_chk.setChecked(self._working.reverse.enabled)
        form.addRow("", self._rev_enabled_chk)

        self._rev_hotkey_combo = QComboBox()
        for key_id, label in HOTKEY_LABELS.items():
            self._rev_hotkey_combo.addItem(label, key_id)
        h_idx = self._rev_hotkey_combo.findData(self._working.reverse.hotkey)
        if h_idx >= 0:
            self._rev_hotkey_combo.setCurrentIndex(h_idx)
        form.addRow("按住说话热键:", self._rev_hotkey_combo)

        self._rev_mic_combo = QComboBox()
        self._rev_mic_combo.addItem("自动使用系统默认麦克风", "")
        for dev in self._mic_devices:
            label = f"{dev.name} ({dev.sample_rate}Hz)" + (" [默认]" if dev.is_default else "")
            self._rev_mic_combo.addItem(label, dev.name)
        if self._working.reverse.mic_device:
            m_idx = self._rev_mic_combo.findData(self._working.reverse.mic_device)
            if m_idx >= 0:
                self._rev_mic_combo.setCurrentIndex(m_idx)
        form.addRow("麦克风输入:", self._rev_mic_combo)

        self._rev_out_combo = QComboBox()
        self._rev_out_combo.addItem("自动匹配虚拟声卡 (VB-Cable / BlackHole)", "")
        for dev in self._output_devices:
            tag = " [虚拟声卡]" if any(k in dev.name.lower() for k in ("cable input", "blackhole")) else ""
            self._rev_out_combo.addItem(f"{dev.name}{tag}", dev.name)
        if self._working.reverse.output_device:
            o_idx = self._rev_out_combo.findData(self._working.reverse.output_device)
            if o_idx >= 0:
                self._rev_out_combo.setCurrentIndex(o_idx)
        form.addRow("虚拟声卡输出:", self._rev_out_combo)

        self._rev_src_edit = QLineEdit(self._working.reverse.source_lang)
        form.addRow("我说语言:", self._rev_src_edit)

        self._rev_dst_edit = QLineEdit(self._working.reverse.target_lang)
        form.addRow("对方听到语言:", self._rev_dst_edit)

        self._rev_voice_combo = QComboBox()
        for voice_id, label in EDGE_VOICE_PRESETS:
            self._rev_voice_combo.addItem(label, voice_id)
        v_idx = self._rev_voice_combo.findData(self._working.reverse.tts_voice)
        if v_idx >= 0:
            self._rev_voice_combo.setCurrentIndex(v_idx)
        form.addRow("TTS 播报音色:", self._rev_voice_combo)

        self._rev_rate_edit = QLineEdit(self._working.reverse.tts_rate)
        self._rev_rate_edit.setPlaceholderText("+0% / +5% / +10% / -5%")
        form.addRow("TTS 语速调节:", self._rev_rate_edit)

        tts_row = QHBoxLayout()
        self._tts_test_btn = QPushButton("测试播报一句英文")
        self._tts_test_btn.clicked.connect(self._run_tts_test)
        tts_row.addWidget(self._tts_test_btn)
        self._tts_test_status = QLabel("会议软件麦克风请选择 CABLE Output")
        self._tts_test_status.setWordWrap(True)
        tts_row.addWidget(self._tts_test_status, stretch=1)
        form.addRow("播报测试:", tts_row)

        return page

    # ------------------------------------------------------------------
    # Tab 5: AI Analysis
    # ------------------------------------------------------------------
    def _build_analysis_tab(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        form.setSpacing(10)

        self._ana_sep_chk = QCheckBox("使用独立分析模型（不勾选则直接复用「模型服务」中激活的 LLM）")
        self._ana_sep_chk.setChecked(self._working.analysis.use_separate_provider)
        form.addRow("", self._ana_sep_chk)

        self._ana_provider_combo = QComboBox()
        for name in ("deepseek", "llama_cpp", "ollama", "custom"):
            self._ana_provider_combo.addItem(name)
        p_idx = self._ana_provider_combo.findText(self._working.analysis.provider)
        if p_idx >= 0:
            self._ana_provider_combo.setCurrentIndex(p_idx)
        form.addRow("独立分析提供方:", self._ana_provider_combo)

        self._ana_ctx_spin = QSpinBox()
        self._ana_ctx_spin.setRange(5, 200)
        self._ana_ctx_spin.setSingleStep(5)
        self._ana_ctx_spin.setSuffix(" 条逐字稿")
        self._ana_ctx_spin.setValue(self._working.analysis.context_utterances)
        form.addRow("上下文窗口:", self._ana_ctx_spin)

        self._ana_no_think_chk = QCheckBox("Qwen3 关闭长思考模式（响应更快，适合实时会议建议）")
        self._ana_no_think_chk.setChecked(self._working.analysis.no_think)
        form.addRow("", self._ana_no_think_chk)

        hint = QLabel(
            "提示：可在「模型服务」标签页中分别配好本地与云端凭证，翻译用轻量模型、分析用强推理模型。"
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #64748B; font-size: 12px;")
        form.addRow("", hint)

        return page

    # ------------------------------------------------------------------
    # Tab 6: Overlay Appearance
    # ------------------------------------------------------------------
    def _build_overlay_tab(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        form.setSpacing(10)

        self._opacity_spin = QDoubleSpinBox()
        self._opacity_spin.setRange(0.25, 1.0)
        self._opacity_spin.setSingleStep(0.05)
        self._opacity_spin.setValue(self._working.overlay.opacity)
        form.addRow("背景不透明度:", self._opacity_spin)

        self._src_size_spin = QSpinBox()
        self._src_size_spin.setRange(10, 36)
        self._src_size_spin.setValue(self._working.overlay.source_font_size)
        form.addRow("原文字号:", self._src_size_spin)

        self._dst_size_spin = QSpinBox()
        self._dst_size_spin.setRange(12, 44)
        self._dst_size_spin.setValue(self._working.overlay.target_font_size)
        form.addRow("译文字号:", self._dst_size_spin)

        self._max_items_spin = QSpinBox()
        self._max_items_spin.setRange(1, 5)
        self._max_items_spin.setValue(self._working.overlay.max_items)
        form.addRow("同时显示条数:", self._max_items_spin)

        self._topmost_chk = QCheckBox("悬浮窗始终置顶")
        self._topmost_chk.setChecked(self._working.overlay.always_on_top)
        form.addRow("", self._topmost_chk)

        return page

    # ------------------------------------------------------------------
    # Actions & Tests
    # ------------------------------------------------------------------
    def _toggle_api_key_visibility(self) -> None:
        if self._api_key_edit.echoMode() == QLineEdit.EchoMode.Password:
            self._api_key_edit.setEchoMode(QLineEdit.EchoMode.Normal)
            self._toggle_key_btn.setText("隐藏")
        else:
            self._api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
            self._toggle_key_btn.setText("显示")

    def _save_current_provider_fields(self) -> None:
        name = self._working.translation.active_provider
        self._working.translation.providers[name] = LLMProviderConfig(
            base_url=self._base_url_edit.text().strip(),
            api_key=self._api_key_edit.text().strip(),
            model=self._model_edit.text().strip(),
        )

    def _load_provider_fields(self, provider_name: str) -> None:
        cfg = self._working.translation.providers.get(provider_name)
        if cfg is None:
            cfg = LLMProviderConfig(base_url="", api_key="", model="")
            self._working.translation.providers[provider_name] = cfg
        self._base_url_edit.setText(cfg.base_url)
        self._api_key_edit.setText(cfg.api_key)
        self._model_edit.setText(cfg.model)

    def _on_provider_changed(self, new_provider: str) -> None:
        self._save_current_provider_fields()
        self._working.translation.active_provider = new_provider
        self._load_provider_fields(new_provider)
        self._test_status.setText("未测试")

    def _run_connectivity_test(self) -> None:
        self._save_current_provider_fields()
        provider_cfg = self._working.translation.get_active_provider()
        self._test_btn.setEnabled(False)
        self._test_status.setText("正在测试连接...")

        def _worker() -> None:
            tr = OpenAICompatibleTranslator(provider=provider_cfg, timeout_seconds=10.0)
            try:
                ok, msg = tr.health_check()
            finally:
                tr.close()
            self._test_result_signal.emit(ok, msg)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_test_result(self, ok: bool, msg: str) -> None:
        self._test_btn.setEnabled(True)
        self._test_status.setStyleSheet("color: #16A34A;" if ok else "color: #DC2626;")
        self._test_status.setText(f"{'✓' if ok else '✕'} {msg}")

    def _run_asr_test(self) -> None:
        url = self._asr_api_url_edit.text().strip()
        key = self._asr_api_key_edit.text().strip()
        model = self._asr_api_model_edit.text().strip() or "sensevoice"
        self._asr_test_btn.setEnabled(False)
        self._asr_test_status.setText("正在测试 ASR 服务...")

        def _worker() -> None:
            eng = OpenAICompatibleASREngine(base_url=url, api_key=key, model=model, timeout_seconds=10.0)
            try:
                ok, msg = eng.health_check()
            finally:
                eng.unload()
            self._asr_test_signal.emit(ok, msg)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_asr_test_result(self, ok: bool, msg: str) -> None:
        self._asr_test_btn.setEnabled(True)
        self._asr_test_status.setStyleSheet("color: #16A34A;" if ok else "color: #DC2626;")
        self._asr_test_status.setText(f"{'✓' if ok else '✕'} {msg}")

    def _run_tts_test(self) -> None:
        voice = str(self._rev_voice_combo.currentData() or "en-US-AndrewNeural")
        rate = self._rev_rate_edit.text().strip() or "+0%"
        out_dev = str(self._rev_out_combo.currentData() or "")
        self._tts_test_btn.setEnabled(False)
        self._tts_test_status.setText("正在合成并输出测试语音...")

        def _worker() -> None:
            try:
                tts = EdgeTTSEngine(voice=voice, rate=rate)
                audio = tts.synthesize("Hello everyone, my reverse translation is ready.")
                used_dev = play_audio_to_device(audio.samples, audio.sample_rate, out_dev)
                self._tts_test_signal.emit(True, f"已播报 ({audio.latency_ms:.0f}ms) -> {used_dev}")
            except Exception as exc:
                self._tts_test_signal.emit(False, str(exc))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_tts_test_result(self, ok: bool, msg: str) -> None:
        self._tts_test_btn.setEnabled(True)
        self._tts_test_status.setStyleSheet("color: #16A34A;" if ok else "color: #DC2626;")
        self._tts_test_status.setText(f"{'✓' if ok else '✕'} {msg}")

    def build_updated_settings(self) -> AppSettings:
        """Collect all UI fields into an updated AppSettings instance."""
        self._save_current_provider_fields()
        s = copy.deepcopy(self._working)
        s.app.models_dir = self._models_dir_edit.text().strip() or "models"

        s.translation.active_provider = self._provider_combo.currentText()
        s.translation.source_lang = self._src_lang_edit.text().strip() or "auto"
        s.translation.target_lang = self._dst_lang_edit.text().strip() or "中文"
        s.translation.enabled = self._tr_enabled_chk.isChecked()
        s.translation.skip_same_language = self._skip_same_chk.isChecked()
        s.translation.accent_correction = self._accent_chk.isChecked()
        s.translation.glossary = self._glossary_edit.toPlainText().strip()

        s.asr.engine = str(self._asr_engine_combo.currentData() or "whisper")
        s.asr.api_base_url = self._asr_api_url_edit.text().strip()
        s.asr.api_key = self._asr_api_key_edit.text().strip()
        s.asr.api_model = self._asr_api_model_edit.text().strip() or "sensevoice"
        s.asr.whisper_model = self._whisper_model_combo.currentText()
        s.asr.whisper_device = self._whisper_device_combo.currentText()
        s.asr.use_int8 = self._sv_int8_chk.isChecked()
        s.asr.initial_prompt = self._initial_prompt_edit.toPlainText().strip()

        s.audio.loopback_device = str(self._device_combo.currentData() or "")
        s.vad.min_silence_duration = float(self._vad_silence_spin.value())
        s.vad.max_speech_duration = float(self._vad_max_spin.value())
        s.vad.partial_interval = float(self._vad_partial_spin.value())

        s.overlay.opacity = float(self._opacity_spin.value())
        s.overlay.source_font_size = int(self._src_size_spin.value())
        s.overlay.target_font_size = int(self._dst_size_spin.value())
        s.overlay.max_items = int(self._max_items_spin.value())
        s.overlay.always_on_top = self._topmost_chk.isChecked()

        s.reverse.enabled = self._rev_enabled_chk.isChecked()
        s.reverse.hotkey = str(self._rev_hotkey_combo.currentData() or "ctrl_r")
        s.reverse.mic_device = str(self._rev_mic_combo.currentData() or "")
        s.reverse.output_device = str(self._rev_out_combo.currentData() or "")
        s.reverse.source_lang = self._rev_src_edit.text().strip() or "zh"
        s.reverse.target_lang = self._rev_dst_edit.text().strip() or "English"
        s.reverse.tts_voice = str(self._rev_voice_combo.currentData() or "en-US-AndrewNeural")
        s.reverse.tts_rate = self._rev_rate_edit.text().strip() or "+0%"

        s.analysis.use_separate_provider = self._ana_sep_chk.isChecked()
        s.analysis.provider = self._ana_provider_combo.currentText()
        s.analysis.context_utterances = int(self._ana_ctx_spin.value())
        s.analysis.no_think = self._ana_no_think_chk.isChecked()
        s.active_preset = str(self._preset_combo.currentData() or "")
        return s

    def _on_accept(self) -> None:
        updated = self.build_updated_settings()
        if self._on_save is not None:
            self._on_save(updated)
        self.accept()
