"""Zero-dependency parser for PPTX, DOCX, Markdown, and plain text agendas/scripts."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class AgendaItem:
    index: int
    title: str
    content: str = ""
    status: str = "pending"  # pending | active | done


@dataclass
class AgendaDocument:
    source_name: str
    items: list[AgendaItem] = field(default_factory=list)

    @property
    def active_item(self) -> AgendaItem | None:
        for item in self.items:
            if item.status == "active":
                return item
        return self.items[0] if self.items else None


_SLIDE_NUM_RE = re.compile(r"ppt/slides/slide(\d+)\.xml$", re.IGNORECASE)


def _extract_xml_text(xml_bytes: bytes, tag_suffix: str) -> list[str]:
    root = ET.fromstring(xml_bytes)
    texts: list[str] = []
    for elem in root.iter():
        if elem.tag.endswith(tag_suffix) and elem.text:
            cleaned = elem.text.strip()
            if cleaned:
                texts.append(cleaned)
    return texts


def _parse_pptx(path: Path) -> AgendaDocument:
    items: list[AgendaItem] = []
    with zipfile.ZipFile(path, "r") as zf:
        slide_entries: list[tuple[int, str]] = []
        for name in zf.namelist():
            m = _SLIDE_NUM_RE.match(name)
            if m:
                slide_entries.append((int(m.group(1)), name))
        slide_entries.sort(key=lambda pair: pair[0])

        for idx, (slide_num, entry_name) in enumerate(slide_entries, start=1):
            lines = _extract_xml_text(zf.read(entry_name), "}t")
            title = lines[0][:60] if lines else f"第 {slide_num} 页"
            body_lines = lines[1:] if len(lines) > 1 else []

            # Also extract speaker notes if present
            notes_entry = f"ppt/notesSlides/notesSlide{slide_num}.xml"
            if notes_entry in zf.namelist():
                note_lines = _extract_xml_text(zf.read(notes_entry), "}t")
                # Filter standalone slide number echoes in notes
                note_lines = [n for n in note_lines if n != str(slide_num)]
                if note_lines:
                    body_lines.append("【演讲备注】" + " ".join(note_lines))

            items.append(
                AgendaItem(
                    index=idx,
                    title=f"P{slide_num}: {title}",
                    content="\n".join(body_lines).strip(),
                    status="active" if idx == 1 else "pending",
                )
            )
    return AgendaDocument(source_name=path.name, items=items)


def _parse_docx(path: Path) -> AgendaDocument:
    with zipfile.ZipFile(path, "r") as zf:
        if "word/document.xml" not in zf.namelist():
            raise ValueError(f"Invalid DOCX archive: {path}")
        root = ET.fromstring(zf.read("word/document.xml"))
        paragraphs: list[str] = []
        for p in root.iter():
            if p.tag.endswith("}p"):
                runs = [e.text for e in p.iter() if e.tag.endswith("}t") and e.text]
                line = "".join(runs).strip()
                if line:
                    paragraphs.append(line)
    return parse_agenda_text("\n".join(paragraphs), source_name=path.name)


def parse_agenda_text(text: str, source_name: str = "自定义讲稿/大纲") -> AgendaDocument:
    """Split Markdown headings or blank-line paragraphs into structured AgendaItems."""
    raw = text.strip()
    if not raw:
        return AgendaDocument(source_name=source_name, items=[])

    # Check if Markdown headings (# / ## / ###) exist
    heading_re = re.compile(r"^(#{1,3})\s+(.+)$")
    lines = raw.splitlines()
    has_headings = any(heading_re.match(ln.strip()) for ln in lines)

    items: list[AgendaItem] = []
    if has_headings:
        cur_title = ""
        cur_body: list[str] = []
        for ln in lines:
            m = heading_re.match(ln.strip())
            if m:
                if cur_title or cur_body:
                    items.append(
                        AgendaItem(
                            index=len(items) + 1,
                            title=cur_title or f"议题 {len(items) + 1}",
                            content="\n".join(cur_body).strip(),
                            status="active" if not items else "pending",
                        )
                    )
                cur_title = m.group(2).strip()[:60]
                cur_body = []
            else:
                if ln.strip():
                    cur_body.append(ln.strip())
        if cur_title or cur_body:
            items.append(
                AgendaItem(
                    index=len(items) + 1,
                    title=cur_title or f"议题 {len(items) + 1}",
                    content="\n".join(cur_body).strip(),
                    status="active" if not items else "pending",
                )
            )
    else:
        # Split by blank lines or single lines for plain-text scripts
        blocks = [b.strip() for b in re.split(r"\n\s*\n", raw) if b.strip()]
        if len(blocks) == 1 and len(lines) > 1:
            blocks = [ln.strip() for ln in lines if ln.strip()]
        for idx, block in enumerate(blocks, start=1):
            b_lines = [x.strip() for x in block.splitlines() if x.strip()]
            title = b_lines[0][:50]
            content = "\n".join(b_lines[1:]).strip() if len(b_lines) > 1 else ""
            items.append(
                AgendaItem(
                    index=idx,
                    title=f"{idx}. {title}",
                    content=content,
                    status="active" if idx == 1 else "pending",
                )
            )

    return AgendaDocument(source_name=source_name, items=items)


def parse_agenda_file(file_path: Path | str) -> AgendaDocument:
    """Parse a .pptx, .docx, .md, or .txt file into an AgendaDocument."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Agenda file not found: {path}")

    ext = path.suffix.lower()
    if ext == ".pptx":
        return _parse_pptx(path)
    if ext == ".docx":
        return _parse_docx(path)
    if ext in {".md", ".markdown", ".txt"}:
        return parse_agenda_text(path.read_text(encoding="utf-8", errors="replace"), source_name=path.name)
    raise ValueError(f"暂不支持的文件格式: '{ext}'（当前支持 .pptx / .docx / .md / .txt）")


def format_agenda_context(doc: AgendaDocument | None, max_chars: int = 3500) -> str:
    """Render the agenda/PPT outline & current active slide into a compact LLM knowledge block."""
    if doc is None or not doc.items:
        return ""

    status_icon = {"done": "[已讲完]", "active": "[当前正在讲]", "pending": "[待讲]"}
    lines = [f"资料来源: {doc.source_name}"]
    for item in doc.items:
        tag = status_icon.get(item.status, "[待讲]")
        lines.append(f"- {tag} {item.title}")
        if item.content:
            # Give full detail for active slide, concise preview for others
            snippet = item.content if item.status == "active" else item.content[:180]
            lines.append(f"  要点: {snippet}")
    result = "\n".join(lines)
    return result[:max_chars]
