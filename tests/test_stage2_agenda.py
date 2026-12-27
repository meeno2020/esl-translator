"""Stage 2 tests: Zero-dependency PPTX/DOCX/MD agenda parser and AgendaPanelWindow."""

from __future__ import annotations

import os
import zipfile
from pathlib import Path

from esl_translator.agenda import format_agenda_context, parse_agenda_file, parse_agenda_text


def _create_sample_pptx(path: Path) -> None:
    slide1 = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        "<p:cSld><p:spTree>"
        "<p:sp><p:txBody><a:p><a:r><a:t>Q4 Architecture Review</a:t></a:r></a:p>"
        "<a:p><a:r><a:t>Latency under 450ms</a:t></a:r></a:p></p:txBody></p:sp>"
        "</p:spTree></p:cSld></p:sld>"
    )
    notes1 = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<p:notes xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        "<p:cSld><p:spTree><p:sp><p:txBody>"
        "<a:p><a:r><a:t>Emphasize 100% local privacy option.</a:t></a:r></a:p>"
        "</p:txBody></p:sp></p:spTree></p:cSld></p:notes>"
    )
    slide2 = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        "<p:cSld><p:spTree>"
        "<p:sp><p:txBody><a:p><a:r><a:t>Pricing &amp; Next Steps</a:t></a:r></a:p></p:txBody></p:sp>"
        "</p:spTree></p:cSld></p:sld>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("ppt/slides/slide1.xml", slide1)
        zf.writestr("ppt/notesSlides/notesSlide1.xml", notes1)
        zf.writestr("ppt/slides/slide2.xml", slide2)


def _create_sample_docx(path: Path) -> None:
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body>"
        "<w:p><w:r><w:t># 开场白</w:t></w:r></w:p>"
        "<w:p><w:r><w:t>欢迎各位参加今天的产品评审。</w:t></w:r></w:p>"
        "<w:p><w:r><w:t># 核心数据</w:t></w:r></w:p>"
        "<w:p><w:r><w:t>转化率提升 25%。</w:t></w:r></w:p>"
        "</w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("word/document.xml", doc_xml)


def test_parse_pptx_with_speaker_notes(tmp_path: Path) -> None:
    pptx_path = tmp_path / "demo.pptx"
    _create_sample_pptx(pptx_path)

    doc = parse_agenda_file(pptx_path)
    assert doc.source_name == "demo.pptx"
    assert len(doc.items) == 2
    assert "Q4 Architecture Review" in doc.items[0].title
    assert "Latency under 450ms" in doc.items[0].content
    assert "Emphasize 100% local privacy option." in doc.items[0].content
    assert doc.items[0].status == "active"
    assert doc.items[1].status == "pending"

    ctx = format_agenda_context(doc)
    assert "[当前正在讲]" in ctx
    assert "Pricing & Next Steps" in ctx


def test_parse_docx_and_markdown(tmp_path: Path) -> None:
    docx_path = tmp_path / "script.docx"
    _create_sample_docx(docx_path)
    doc = parse_agenda_file(docx_path)
    assert len(doc.items) == 2
    assert doc.items[0].title == "开场白"
    assert "25%" in doc.items[1].content

    md_doc = parse_agenda_text("## 福利介绍\n限时立减 100 元\n\n## 核心卖点\n纯本地零费用")
    assert len(md_doc.items) == 2
    assert md_doc.items[1].title == "核心卖点"


def test_agenda_panel_progress_and_ai_trigger() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from esl_translator.ui.agenda_panel import AgendaPanelWindow

    app = QApplication.instance() or QApplication([])
    triggered: list[tuple[str, str]] = []
    panel = AgendaPanelWindow(on_trigger_ai=lambda p, lbl: triggered.append((p, lbl)))
    panel.load_document(parse_agenda_text("## P1 简介\n背景说明\n## P2 演示\n核心数据"))

    assert panel._list.count() == 2
    assert "[当前正在讲]" in panel.get_agenda_context()

    panel._mark_done_and_next()
    assert panel._doc is not None
    assert panel._doc.items[0].status == "done"
    assert panel._doc.items[1].status == "active"

    # Regression: switching rows back and forth must not trigger RecursionError
    panel._list.setCurrentRow(0)
    panel._list.setCurrentRow(1)
    assert "核心数据" in panel._preview.toPlainText()

    panel._ask_teleprompter()
    assert len(triggered) == 1
    assert "P2 演示" in triggered[0][1]

    panel.close()
    app.processEvents()
