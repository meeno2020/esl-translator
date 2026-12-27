"""Stage 3 tests: ProfanityFilter, OBS HTTP/SSE subtitle server, and OBSDirectorPanel UI."""

from __future__ import annotations

import json
import os
import urllib.request

from esl_translator.config.settings import AppSettings
from esl_translator.obs import OBSSubtitleServer, ProfanityFilter


def test_profanity_filter_zh_and_en() -> None:
    pf = ProfanityFilter("敏感词, badword\n违禁短语", enabled=True)

    masked, changed = pf.sanitize("这句话包含敏感词和 BadWord 测试")
    assert changed is True
    assert "敏感词" not in masked
    assert "BadWord" not in masked
    assert "***" in masked

    clean, changed2 = pf.sanitize("正常的会议与直播讨论内容")
    assert changed2 is False
    assert clean == "正常的会议与直播讨论内容"

    pf.set_enabled(False)
    raw, changed3 = pf.sanitize("包含敏感词")
    assert changed3 is False
    assert raw == "包含敏感词"


def test_obs_http_server_html_and_health() -> None:
    srv = OBSSubtitleServer(host="127.0.0.1", port=0, display_mode="bilingual", font_size=40)
    url = srv.start()
    try:
        assert srv.is_running is True
        with urllib.request.urlopen(url, timeout=3) as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "EventSource('/events')" in html
            assert "background: transparent" in html

        health_url = f"http://127.0.0.1:{srv.port}/health"
        with urllib.request.urlopen(health_url, timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            assert data["status"] == "ok"
            assert data["mode"] == "bilingual"

        srv.publish_subtitle("Hello OBS!", "你好 OBS！")
        srv.set_paused(True)
        assert srv.is_paused is True
        srv.clear_screen()
    finally:
        srv.stop()
        assert srv.is_running is False


def test_obs_director_panel_ui_smoke() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from esl_translator.ui.obs_panel import OBSDirectorPanel

    app = QApplication.instance() or QApplication([])
    srv = OBSSubtitleServer(port=0)
    pf = ProfanityFilter("testban")
    panel = OBSDirectorPanel(
        obs_server=srv,
        profanity_filter=pf,
        get_settings=AppSettings,
        get_latest_subtitle=lambda: ("Hello world", "你好世界"),
    )
    panel._mark_highlight()
    assert panel._hl_list.count() == 1
    assert "你好世界" in panel._hl_list.item(0).text()

    panel.close()
    app.processEvents()
