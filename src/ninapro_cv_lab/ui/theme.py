"""Dark research-lab theme."""

from __future__ import annotations

from PySide6.QtGui import QColor

BG, PANEL, RAISED, LINE = "#0f1216", "#161a20", "#1d232b", "#2a313b"
TEXT, MUTED = "#e6e9ee", "#8b95a4"
GOOD, WARN, BAD = "#3ecf8e", "#f5b83d", "#f2606a"


def class_color(index: int) -> QColor:
    if index < 0:
        return QColor("#4a5260")
    if index == 0:
        return QColor("#7d8899")
    return QColor.fromHsv((index * 67 + 160) % 360, 150, 235)


def stylesheet(accent: str, scale: float = 1.0) -> str:
    size = round(13 * scale)
    return f"""
    * {{ font-size: {size}px; color: {TEXT}; }}
    QMainWindow, QDialog, QWidget#page {{ background: {BG}; }}
    QFrame#panel {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 10px; }}
    QLabel#muted {{ color: {MUTED}; }}
    QLabel#title {{ font-size: {round(24 * scale)}px; font-weight: 600; }}
    QLabel#huge {{ font-size: {round(40 * scale)}px; font-weight: 700; }}
    QPushButton, QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {{
        background: {RAISED}; border: 1px solid {LINE}; border-radius: 6px; padding: 5px 10px; }}
    QPushButton:hover, QComboBox:hover {{ border-color: {accent}; }}
    QPushButton:checked {{ background: {accent}; color: #06121a; }}
    QPushButton#record:checked {{ background: {BAD}; color: white; }}
    QPushButton:disabled {{ color: {MUTED}; }}
    QComboBox QAbstractItemView {{ background: {RAISED}; selection-background-color: {LINE}; }}
    QTabWidget::pane {{ border: 0; }}
    QTabBar::tab {{ background: transparent; color: {MUTED}; padding: 8px 18px; border-bottom: 2px solid transparent; }}
    QTabBar::tab:selected {{ color: {TEXT}; border-bottom: 2px solid {accent}; }}
    QPlainTextEdit, QListWidget, QTableWidget {{
        background: {PANEL}; border: 1px solid {LINE}; border-radius: 8px; gridline-color: {LINE}; }}
    QHeaderView::section {{ background: {RAISED}; border: 0; padding: 5px; color: {MUTED}; }}
    QProgressBar {{ background: {RAISED}; border: 0; border-radius: 4px; height: 8px; text-align: center; }}
    QProgressBar::chunk {{ background: {accent}; border-radius: 4px; }}
    QSlider::groove:horizontal {{ height: 4px; background: {LINE}; }}
    QSlider::handle:horizontal {{ width: 14px; margin: -6px 0; border-radius: 7px; background: {accent}; }}
    QStatusBar {{ color: {MUTED}; }}
    """
