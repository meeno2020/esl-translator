"""Unified modern QSS theme engine (Obsidian Dark & Modern Light) for ESL Translator."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtWidgets import QApplication


@dataclass(frozen=True)
class ThemePalette:
    name: str
    bg_window: str
    bg_surface: str
    bg_elevated: str
    border: str
    text_primary: str
    text_secondary: str
    accent: str
    accent_hover: str
    accent_soft_bg: str
    accent_soft_text: str
    success: str
    danger: str
    translation_text: str


PALETTES: dict[str, ThemePalette] = {
    "dark": ThemePalette(
        name="dark",
        bg_window="#0B1120",
        bg_surface="#111827",
        bg_elevated="#1E293B",
        border="#2A384D",
        text_primary="#F1F5F9",
        text_secondary="#94A3B8",
        accent="#3B82F6",
        accent_hover="#2563EB",
        accent_soft_bg="#172554",
        accent_soft_text="#93C5FD",
        success="#10B981",
        danger="#EF4444",
        translation_text="#60A5FA",
    ),
    "light": ThemePalette(
        name="light",
        bg_window="#F1F5F9",
        bg_surface="#FFFFFF",
        bg_elevated="#F8FAFC",
        border="#CBD5E1",
        text_primary="#0F172A",
        text_secondary="#475569",
        accent="#2563EB",
        accent_hover="#1D4ED8",
        accent_soft_bg="#EFF6FF",
        accent_soft_text="#1D4ED8",
        success="#059669",
        danger="#DC2626",
        translation_text="#2563EB",
    ),
}


def get_theme_palette(theme_name: str) -> ThemePalette:
    return PALETTES.get(theme_name.lower(), PALETTES["dark"])


def build_stylesheet(theme_name: str) -> str:
    p = get_theme_palette(theme_name)
    return f"""
    QMainWindow, QDialog, QWidget {{
        background-color: {p.bg_window};
        color: {p.text_primary};
        font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
        font-size: 13px;
    }}

    QGroupBox {{
        background-color: {p.bg_surface};
        border: 1px solid {p.border};
        border-radius: 10px;
        margin-top: 12px;
        padding: 12px 10px 10px 10px;
        font-weight: bold;
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        left: 12px;
        padding: 0 6px;
        color: {p.accent_soft_text};
    }}

    QTabWidget::pane {{
        border: 1px solid {p.border};
        border-radius: 10px;
        background-color: {p.bg_surface};
        top: -1px;
    }}
    QTabBar::tab {{
        background-color: {p.bg_elevated};
        color: {p.text_secondary};
        border: 1px solid {p.border};
        border-bottom: none;
        border-top-left-radius: 8px;
        border-top-right-radius: 8px;
        padding: 7px 14px;
        margin-right: 4px;
    }}
    QTabBar::tab:selected {{
        background-color: {p.bg_surface};
        color: {p.text_primary};
        font-weight: bold;
        border-bottom: 2px solid {p.accent};
    }}
    QTabBar::tab:hover:!selected {{
        color: {p.text_primary};
    }}

    QLineEdit, QPlainTextEdit, QTextBrowser, QComboBox, QSpinBox, QDoubleSpinBox, QListWidget {{
        background-color: {p.bg_surface};
        color: {p.text_primary};
        border: 1px solid {p.border};
        border-radius: 8px;
        padding: 5px 8px;
        selection-background-color: {p.accent};
        selection-color: #FFFFFF;
    }}
    QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
        border: 1px solid {p.accent};
    }}

    QListWidget::item {{
        padding: 8px;
        border-radius: 6px;
        margin: 2px 4px;
    }}
    QListWidget::item:selected {{
        background-color: {p.accent_soft_bg};
        color: {p.accent_soft_text};
        border-left: 3px solid {p.accent};
    }}
    QListWidget::item:hover:!selected {{
        background-color: {p.bg_elevated};
    }}

    QPushButton {{
        background-color: {p.bg_elevated};
        color: {p.text_primary};
        border: 1px solid {p.border};
        border-radius: 7px;
        padding: 5px 12px;
    }}
    QPushButton:hover {{
        border-color: {p.accent};
        background-color: {p.accent_soft_bg};
        color: {p.accent_soft_text};
    }}
    QPushButton:pressed {{
        background-color: {p.accent};
        color: #FFFFFF;
    }}
    QPushButton:disabled {{
        opacity: 0.5;
        color: {p.text_secondary};
    }}

    QPushButton[variant="primary"] {{
        background-color: {p.accent};
        color: #FFFFFF;
        border: none;
        font-weight: bold;
    }}
    QPushButton[variant="primary"]:hover {{
        background-color: {p.accent_hover};
        color: #FFFFFF;
    }}

    QPushButton[variant="success"] {{
        background-color: {p.success};
        color: #FFFFFF;
        border: none;
        font-weight: bold;
    }}

    QPushButton[variant="chip"] {{
        background-color: {p.accent_soft_bg};
        color: {p.accent_soft_text};
        border: 1px solid {p.border};
        border-radius: 7px;
        padding: 5px 10px;
        font-size: 12px;
    }}
    QPushButton[variant="chip"]:hover {{
        border-color: {p.accent};
    }}

    QDockWidget {{
        titlebar-close-icon: none;
        font-weight: bold;
        color: {p.text_primary};
    }}
    QDockWidget::title {{
        background-color: {p.bg_elevated};
        border: 1px solid {p.border};
        border-top-left-radius: 8px;
        border-top-right-radius: 8px;
        padding: 6px 10px;
        text-align: left;
    }}

    QToolBar {{
        background-color: {p.bg_surface};
        border-bottom: 1px solid {p.border};
        spacing: 8px;
        padding: 8px 12px;
    }}
    QToolBar::separator {{
        background-color: {p.border};
        width: 1px;
        margin: 4px 6px;
    }}

    QPushButton[variant="dock_toggle"] {{
        background-color: {p.bg_elevated};
        color: {p.text_secondary};
        border: 1px solid {p.border};
        border-radius: 14px;
        padding: 5px 14px;
        font-size: 12px;
        font-weight: normal;
    }}
    QPushButton[variant="dock_toggle"]:hover {{
        border-color: {p.accent};
        color: {p.text_primary};
    }}
    QPushButton[variant="dock_toggle"]:checked {{
        background-color: {p.accent_soft_bg};
        color: {p.accent_soft_text};
        border: 1px solid {p.accent};
        font-weight: bold;
    }}

    QPushButton[variant="toolbar_btn"] {{
        background-color: transparent;
        color: {p.text_secondary};
        border: 1px solid transparent;
        border-radius: 14px;
        padding: 5px 12px;
        font-size: 12px;
    }}
    QPushButton[variant="toolbar_btn"]:hover {{
        background-color: {p.bg_elevated};
        border-color: {p.border};
        color: {p.text_primary};
    }}
    QPushButton[variant="toolbar_btn"]:checked {{
        background-color: rgba(16, 185, 129, 0.18);
        color: {p.success};
        border: 1px solid {p.success};
        font-weight: bold;
    }}

    QMenu {{
        background-color: {p.bg_surface};
        color: {p.text_primary};
        border: 1px solid {p.border};
        border-radius: 8px;
        padding: 4px;
    }}
    QMenu::item {{
        padding: 6px 18px;
        border-radius: 5px;
    }}
    QMenu::item:selected {{
        background-color: {p.accent};
        color: #FFFFFF;
    }}

    QLabel {{
        background: transparent;
    }}
    QCheckBox {{
        background: transparent;
        spacing: 6px;
    }}

    QScrollBar:vertical {{
        background: transparent;
        width: 8px;
        margin: 2px;
    }}
    QScrollBar::handle:vertical {{
        background: {p.border};
        border-radius: 4px;
        min-height: 24px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: {p.text_secondary};
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0px;
    }}
    """


def apply_app_theme(app: QApplication, theme_name: str = "dark") -> ThemePalette:
    palette = get_theme_palette(theme_name)
    app.setStyleSheet(build_stylesheet(palette.name))
    return palette
