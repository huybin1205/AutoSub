"""Live searchable transcript history window with .srt and .txt export."""

from __future__ import annotations

from pathlib import Path
from typing import List

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from src.core.exporter import TranscriptRecord, export_srt, export_txt

_HISTORY_STYLE = """
QWidget { background-color: #090D16; color: #E2E8F0; font-family: 'Segoe UI'; font-size: 13px; }
QLineEdit, QComboBox, QTextEdit {
    background: #111827; color: #F8FAFC; border: 1px solid #1F2937;
    border-radius: 8px; padding: 7px 10px;
}
QLineEdit:focus, QTextEdit:focus { border-color: #3B82F6; }
QPushButton {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #3B82F6, stop:1 #2563EB);
    color: #FFFFFF; border: none; border-radius: 8px;
    padding: 7px 14px; font-weight: 600;
}
QPushButton:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #60A5FA, stop:1 #3B82F6);
}
QPushButton[secondary="true"] {
    background: #1E293B; color: #CBD5E1; border: 1px solid #334155; font-weight: 500;
}
QPushButton[secondary="true"]:hover { background: #334155; color: #FFFFFF; }
"""


class HistoryWindow(QWidget):
    clear_requested = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("AutoSub — Lịch sử hội thoại & Xuất phụ đề")
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        self.resize(700, 480)
        self.setStyleSheet(_HISTORY_STYLE)
        self._records: List[TranscriptRecord] = []

        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        # Search + export mode bar
        top_row = QHBoxLayout()
        self._search_edit = QLineEdit()
        self._search_edit.setPlaceholderText("Tìm kiếm trong lịch sử phụ đề...")
        self._search_edit.textChanged.connect(self._render)
        top_row.addWidget(self._search_edit, 1)

        self._combo_mode = QComboBox()
        self._combo_mode.addItem("Song ngữ", "bilingual")
        self._combo_mode.addItem("Chỉ bản dịch", "translated_only")
        self._combo_mode.addItem("Chỉ câu gốc", "original_only")
        top_row.addWidget(QLabel("Chế độ xuất:"))
        top_row.addWidget(self._combo_mode)
        layout.addLayout(top_row)

        # Transcript view
        self._text_view = QTextEdit()
        self._text_view.setReadOnly(True)
        layout.addWidget(self._text_view, 1)

        # Action buttons
        btn_row = QHBoxLayout()
        self._lbl_count = QLabel("0 câu")
        self._lbl_count.setStyleSheet("color: #94A3B8;")
        btn_row.addWidget(self._lbl_count)
        btn_row.addStretch(1)

        btn_copy = QPushButton("Sao chép tất cả")
        btn_copy.setProperty("secondary", True)
        btn_copy.clicked.connect(self._copy_all)
        btn_row.addWidget(btn_copy)

        btn_clear = QPushButton("Xóa lịch sử")
        btn_clear.setProperty("secondary", True)
        btn_clear.clicked.connect(self._clear_all)
        btn_row.addWidget(btn_clear)

        btn_txt = QPushButton("Xuất .TXT")
        btn_txt.clicked.connect(self._export_txt)
        btn_row.addWidget(btn_txt)

        btn_srt = QPushButton("Xuất .SRT")
        btn_srt.clicked.connect(self._export_srt)
        btn_row.addWidget(btn_srt)

        layout.addLayout(btn_row)

    def set_records(self, records: List[TranscriptRecord]) -> None:
        self._records = list(records)
        self._render()

    def append_record(self, record: TranscriptRecord) -> None:
        self._records.append(record)
        self._render()

    def _render(self) -> None:
        query = self._search_edit.text().strip().lower()
        chunks = []
        shown = 0
        for rec in self._records:
            if query and query not in rec.original_text.lower() and query not in rec.translated_text.lower():
                continue
            shown += 1
            lang_tag = f" [{rec.language}]" if rec.language else ""
            block = f"<div style='margin-bottom:8px;'><span style='color:#64748B;'>[{rec.wall_time}]{lang_tag}</span><br/>"
            block += f"<span style='color:#CBD5E1;'>{rec.original_text}</span>"
            if rec.translated_text and rec.translated_text != rec.original_text:
                block += f"<br/><span style='color:#38BDF8; font-weight:600;'>→ {rec.translated_text}</span>"
            block += "</div>"
            chunks.append(block)

        self._lbl_count.setText(f"{shown} / {len(self._records)} câu")
        self._text_view.setHtml("".join(chunks))
        sb = self._text_view.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _copy_all(self) -> None:
        QApplication.clipboard().setText(self._text_view.toPlainText())

    def _clear_all(self) -> None:
        self._records.clear()
        self._render()
        self.clear_requested.emit()

    def _export_srt(self) -> None:
        if not self._records:
            QMessageBox.information(self, "Trống", "Chưa có phụ đề nào để xuất.")
            return
        path_str, _ = QFileDialog.getSaveFileName(
            self, "Xuất phụ đề SRT", "autosub_export.srt", "SubRip Subtitle (*.srt)"
        )
        if not path_str:
            return
        count = export_srt(self._records, Path(path_str), mode=self._combo_mode.currentData())
        QMessageBox.information(self, "Thành công", f"Đã xuất {count} dòng phụ đề sang:\n{path_str}")

    def _export_txt(self) -> None:
        if not self._records:
            QMessageBox.information(self, "Trống", "Chưa có phụ đề nào để xuất.")
            return
        path_str, _ = QFileDialog.getSaveFileName(
            self, "Xuất văn bản TXT", "autosub_export.txt", "Text File (*.txt)"
        )
        if not path_str:
            return
        count = export_txt(self._records, Path(path_str), mode=self._combo_mode.currentData())
        QMessageBox.information(self, "Thành công", f"Đã xuất {count} dòng sang:\n{path_str}")
