"""Modern dark tabbed settings dialog for AutoSub."""

from __future__ import annotations

from copy import deepcopy
from typing import List

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from src.audio.devices import AudioDeviceInfo, list_audio_devices
from src.config.settings import (
    SUPPORTED_SOURCE_LANGUAGES,
    SUPPORTED_TARGET_LANGUAGES,
    AppConfig,
)
from src.stt.sherpa_stt import SHERPA_MODELS
from src.tts import TTS_VOICES, list_output_devices

_DARK_STYLESHEET = """
QDialog { background-color: #090D16; color: #E2E8F0; font-family: 'Segoe UI'; font-size: 13px; }
QTabWidget::pane {
    border: 1px solid #1E293B; border-radius: 10px;
    background: #111827; padding: 12px; margin-top: 6px;
}
QTabBar::tab {
    background: transparent; color: #94A3B8; padding: 8px 14px;
    border-radius: 8px; margin-right: 4px; font-weight: 500;
}
QTabBar::tab:hover { background: rgba(255, 255, 255, 0.06); color: #E2E8F0; }
QTabBar::tab:selected { background: #1E293B; color: #FFFFFF; font-weight: 600; }
QLabel { color: #CBD5E1; }
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background: #0B1120; color: #F8FAFC; border: 1px solid #263348;
    border-radius: 8px; padding: 6px 10px; min-height: 20px;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border: 1px solid #3B82F6;
}
QComboBox::drop-down { border: none; width: 22px; }
QComboBox QAbstractItemView {
    background: #0B1120; color: #F8FAFC; border: 1px solid #334155;
    selection-background-color: #2563EB; outline: none;
}
QSlider::groove:horizontal { height: 5px; background: #1E293B; border-radius: 3px; }
QSlider::sub-page:horizontal { background: #3B82F6; border-radius: 3px; }
QSlider::handle:horizontal {
    background: #F8FAFC; border: 2px solid #3B82F6;
    width: 14px; height: 14px; margin: -5px 0; border-radius: 7px;
}
QPushButton {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #3B82F6, stop:1 #2563EB);
    color: #FFFFFF; border: none; border-radius: 8px;
    padding: 7px 16px; font-weight: 600;
}
QPushButton:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #60A5FA, stop:1 #3B82F6);
}
QPushButton[secondary="true"] {
    background: #1E293B; color: #CBD5E1; border: 1px solid #334155; font-weight: 500;
}
QPushButton[secondary="true"]:hover { background: #334155; color: #FFFFFF; }
QCheckBox { color: #E2E8F0; spacing: 8px; }
QCheckBox::indicator {
    width: 16px; height: 16px; border-radius: 4px;
    border: 1px solid #475569; background: #0B1120;
}
QCheckBox::indicator:checked { background: #3B82F6; border-color: #3B82F6; }
"""


class SettingsDialog(QDialog):
    def __init__(self, config: AppConfig, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Cài đặt AutoSub")
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        self.setMinimumWidth(560)
        self.setStyleSheet(_DARK_STYLESHEET)

        self._config = deepcopy(config)
        self._devices: List[AudioDeviceInfo] = []

        layout = QVBoxLayout(self)
        self._tabs = QTabWidget(self)
        self._tabs.addTab(self._build_audio_stt_tab(), "Âm thanh & STT")
        self._tabs.addTab(self._build_translation_tab(), "Dịch thuật")
        self._tabs.addTab(self._build_tts_tab(), "Giọng đọc (TTS)")
        self._tabs.addTab(self._build_appearance_tab(), "Hiển thị Overlay")
        self._tabs.addTab(self._build_hotkeys_tab(), "Phím tắt")
        layout.addWidget(self._tabs)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Lưu & Áp dụng")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("Hủy")
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._load_values()

    def _build_audio_stt_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        form.setSpacing(10)

        # Audio device selector + refresh
        dev_row = QHBoxLayout()
        self._combo_device = QComboBox()
        btn_refresh = QPushButton("Làm mới")
        btn_refresh.setProperty("secondary", True)
        btn_refresh.clicked.connect(self._refresh_devices)
        dev_row.addWidget(self._combo_device, 1)
        dev_row.addWidget(btn_refresh)
        form.addRow("Nguồn âm thanh:", dev_row)

        # STT Engine
        self._combo_stt_engine = QComboBox()
        self._combo_stt_engine.addItem(
            "Local Siêu Nhanh — Sherpa-ONNX (Real-time trên CPU, khuyên dùng)", "sherpa"
        )
        self._combo_stt_engine.addItem("Local — faster-whisper (Đa ngôn ngữ, chậm hơn)", "local")
        self._combo_stt_engine.addItem("Cloud — Deepgram Nova (WebSocket ~300ms)", "deepgram")
        self._combo_stt_engine.addItem("Cloud — Groq Whisper (nhanh, có gói free)", "groq")
        self._combo_stt_engine.currentIndexChanged.connect(self._update_stt_visibility)
        form.addRow("Engine nhận diện (STT):", self._combo_stt_engine)

        # Sherpa-ONNX model preset
        self._combo_sherpa_model = QComboBox()
        for key, info in SHERPA_MODELS.items():
            self._combo_sherpa_model.addItem(info["label"], key)
        self._lbl_sherpa_model = QLabel("Model Sherpa-ONNX:")
        form.addRow(self._lbl_sherpa_model, self._combo_sherpa_model)

        # Source language
        self._combo_src_lang = QComboBox()
        for code, label in SUPPORTED_SOURCE_LANGUAGES:
            self._combo_src_lang.addItem(label, code)
        form.addRow("Ngôn ngữ âm thanh:", self._combo_src_lang)

        # Local Whisper options
        self._combo_local_model = QComboBox()
        for m, desc in [
            ("tiny", "tiny (~75 MB — Nhanh nhất, phù hợp máy yếu)"),
            ("base", "base (~145 MB — Cân bằng tốc độ & độ chuẩn, khuyên dùng)"),
            ("small", "small (~480 MB — Chuẩn hơn cho Nhật/Trung/Việt, CPU cao hơn)"),
            ("medium", "medium (~1.5 GB — Rất chuẩn nhưng chậm trên CPU)"),
            ("large-v3-turbo", "large-v3-turbo (~1.6 GB — Nặng CPU)"),
        ]:
            self._combo_local_model.addItem(desc, m)
        self._lbl_local_model = QLabel("Model Local Whisper:")
        form.addRow(self._lbl_local_model, self._combo_local_model)

        self._spin_threads = QSpinBox()
        self._spin_threads.setRange(2, 16)
        self._lbl_threads = QLabel("Số luồng CPU:")
        form.addRow(self._lbl_threads, self._spin_threads)

        # Deepgram options
        self._edit_dg_key = QLineEdit()
        self._edit_dg_key.setEchoMode(QLineEdit.EchoMode.Password)
        self._edit_dg_key.setPlaceholderText("Nhập Deepgram API Key...")
        self._lbl_dg_key = QLabel("Deepgram API Key:")
        form.addRow(self._lbl_dg_key, self._edit_dg_key)

        self._combo_dg_model = QComboBox()
        self._combo_dg_model.addItems(["nova-2", "nova-3"])
        self._lbl_dg_model = QLabel("Deepgram Model:")
        form.addRow(self._lbl_dg_model, self._combo_dg_model)

        # Groq options
        self._edit_groq_key = QLineEdit()
        self._edit_groq_key.setEchoMode(QLineEdit.EchoMode.Password)
        self._edit_groq_key.setPlaceholderText("Nhập Groq API Key (gsk_...)...")
        self._lbl_groq_key = QLabel("Groq API Key:")
        form.addRow(self._lbl_groq_key, self._edit_groq_key)

        # VAD / Latency tuning
        self._spin_silence = QSpinBox()
        self._spin_silence.setRange(200, 1500)
        self._spin_silence.setSingleStep(50)
        self._spin_silence.setSuffix(" ms")
        form.addRow("Ngắt câu sau im lặng:", self._spin_silence)

        self._spin_max_speech = QDoubleSpinBox()
        self._spin_max_speech.setRange(2.0, 12.0)
        self._spin_max_speech.setSingleStep(0.5)
        self._spin_max_speech.setSuffix(" s")
        form.addRow("Cắt câu tối đa mỗi:", self._spin_max_speech)

        self._spin_interim = QDoubleSpinBox()
        self._spin_interim.setRange(0.30, 2.0)
        self._spin_interim.setSingleStep(0.05)
        self._spin_interim.setSuffix(" s")
        form.addRow("Tần suất cập nhật tạm:", self._spin_interim)

        self._chk_itn = QCheckBox("Tự động đổi số dạng chữ sang chữ số (vd: twenty five → 25)")
        form.addRow("", self._chk_itn)

        self._edit_hotwords = QLineEdit()
        self._edit_hotwords.setPlaceholderText("VD: ChatGPT, Kubernetes, OpenAI, Docker, Claude (cách nhau dấu phẩy)")
        form.addRow("Tên riêng / Từ khóa ưu tiên:", self._edit_hotwords)

        return w

    def _build_translation_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        form.setSpacing(10)

        self._chk_trans_enabled = QCheckBox("Bật dịch phụ đề tự động")
        form.addRow("", self._chk_trans_enabled)

        self._chk_trans_interim = QCheckBox("Dịch ngay cả khi câu đang nói dở (real-time hơn)")
        form.addRow("", self._chk_trans_interim)

        self._combo_tgt_lang = QComboBox()
        for code, label in SUPPORTED_TARGET_LANGUAGES:
            self._combo_tgt_lang.addItem(label, code)
        form.addRow("Dịch sang ngôn ngữ:", self._combo_tgt_lang)

        self._combo_trans_provider = QComboBox()
        self._combo_trans_provider.addItem("Google Translate (Miễn phí, không cần key)", "google_free")
        self._combo_trans_provider.addItem("Google Gemini API (Dịch tự nhiên theo ngữ cảnh)", "gemini")
        self._combo_trans_provider.addItem("OpenAI / Ollama API (Tương thích OpenAI)", "openai")
        self._combo_trans_provider.addItem("DeepL API (Free / Pro)", "deepl")
        self._combo_trans_provider.currentIndexChanged.connect(self._update_trans_visibility)
        form.addRow("Nhà cung cấp dịch:", self._combo_trans_provider)

        # Gemini
        self._edit_gemini_key = QLineEdit()
        self._edit_gemini_key.setEchoMode(QLineEdit.EchoMode.Password)
        self._edit_gemini_key.setPlaceholderText("Nhập Gemini API Key...")
        self._lbl_gemini_key = QLabel("Gemini API Key:")
        form.addRow(self._lbl_gemini_key, self._edit_gemini_key)

        self._edit_gemini_model = QLineEdit()
        self._lbl_gemini_model = QLabel("Gemini Model:")
        form.addRow(self._lbl_gemini_model, self._edit_gemini_model)

        # OpenAI
        self._edit_openai_key = QLineEdit()
        self._edit_openai_key.setEchoMode(QLineEdit.EchoMode.Password)
        self._edit_openai_key.setPlaceholderText("sk-...")
        self._lbl_openai_key = QLabel("OpenAI API Key:")
        form.addRow(self._lbl_openai_key, self._edit_openai_key)

        self._edit_openai_url = QLineEdit()
        self._lbl_openai_url = QLabel("OpenAI Base URL:")
        form.addRow(self._lbl_openai_url, self._edit_openai_url)

        self._edit_openai_model = QLineEdit()
        self._lbl_openai_model = QLabel("OpenAI Model:")
        form.addRow(self._lbl_openai_model, self._edit_openai_model)

        # DeepL
        self._edit_deepl_key = QLineEdit()
        self._edit_deepl_key.setEchoMode(QLineEdit.EchoMode.Password)
        self._edit_deepl_key.setPlaceholderText("Nhập DeepL API Key...")
        self._lbl_deepl_key = QLabel("DeepL API Key:")
        form.addRow(self._lbl_deepl_key, self._edit_deepl_key)

        return w

    def _build_tts_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        form.setSpacing(10)

        self._chk_tts_enabled = QCheckBox("Bật đọc bản dịch real-time (Thuyết minh)")
        form.addRow("", self._chk_tts_enabled)

        self._combo_tts_voice = QComboBox()
        for code, label in TTS_VOICES:
            self._combo_tts_voice.addItem(label, code)
        form.addRow("Giọng đọc (Neural):", self._combo_tts_voice)

        self._spin_tts_rate = QSpinBox()
        self._spin_tts_rate.setRange(-20, 60)
        self._spin_tts_rate.setSingleStep(5)
        self._spin_tts_rate.setPrefix("+")
        self._spin_tts_rate.setSuffix(" %")
        form.addRow("Tốc độ đọc:", self._spin_tts_rate)

        out_row = QHBoxLayout()
        self._combo_tts_out = QComboBox()
        btn_ref_out = QPushButton("Làm mới")
        btn_ref_out.setProperty("secondary", True)
        btn_ref_out.clicked.connect(self._refresh_output_devices)
        out_row.addWidget(self._combo_tts_out, 1)
        out_row.addWidget(btn_ref_out)
        form.addRow("Loa / Tai nghe phát TTS:", out_row)

        self._chk_auto_duck = QCheckBox("Tự giảm tiếng video/app khác khi đang đọc (Auto-Ducking)")
        form.addRow("", self._chk_auto_duck)

        duck_row = QHBoxLayout()
        self._slider_duck = QSlider(Qt.Orientation.Horizontal)
        self._slider_duck.setRange(5, 70)
        self._lbl_duck = QLabel("25%")
        self._slider_duck.valueChanged.connect(lambda v: self._lbl_duck.setText(f"{v}%"))
        duck_row.addWidget(self._slider_duck, 1)
        duck_row.addWidget(self._lbl_duck)
        form.addRow("Âm lượng video khi đọc:", duck_row)

        self._chk_echo_guard = QCheckBox(
            "Chống lặp tiếng (tạm ngưng thu âm lúc đang đọc nếu dùng chung 1 loa)"
        )
        form.addRow("", self._chk_echo_guard)

        tip = QLabel(
            "Mẹo: Nếu bạn chọn Loa phát TTS khác với Loa đang thu (vd: video ra loa màn hình, "
            "TTS ra tai nghe), bạn có thể tắt 'Chống lặp tiếng' để nghe song song không gián đoạn."
        )
        tip.setWordWrap(True)
        tip.setStyleSheet("color: #94A3B8; font-size: 11px;")
        form.addRow(tip)

        return w

    def _build_appearance_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        form.setSpacing(10)

        self._combo_display_mode = QComboBox()
        self._combo_display_mode.addItem("Song ngữ (Câu gốc + Bản dịch)", "bilingual")
        self._combo_display_mode.addItem("Chỉ hiện bản dịch", "translated_only")
        self._combo_display_mode.addItem("Chỉ hiện câu gốc", "original_only")
        form.addRow("Chế độ hiển thị:", self._combo_display_mode)

        self._spin_orig_size = QSpinBox()
        self._spin_orig_size.setRange(10, 40)
        self._spin_orig_size.setSuffix(" px")
        form.addRow("Cỡ chữ câu gốc:", self._spin_orig_size)

        self._spin_trans_size = QSpinBox()
        self._spin_trans_size.setRange(12, 54)
        self._spin_trans_size.setSuffix(" px")
        form.addRow("Cỡ chữ bản dịch:", self._spin_trans_size)

        # Color pickers
        self._btn_orig_color = QPushButton()
        self._btn_orig_color.clicked.connect(lambda: self._pick_color("original_color", self._btn_orig_color))
        form.addRow("Màu chữ câu gốc:", self._btn_orig_color)

        self._btn_trans_color = QPushButton()
        self._btn_trans_color.clicked.connect(lambda: self._pick_color("translated_color", self._btn_trans_color))
        form.addRow("Màu chữ bản dịch:", self._btn_trans_color)

        self._btn_bg_color = QPushButton()
        self._btn_bg_color.clicked.connect(lambda: self._pick_color("bg_color", self._btn_bg_color))
        form.addRow("Màu nền phụ đề:", self._btn_bg_color)

        # Opacity slider
        op_row = QHBoxLayout()
        self._slider_opacity = QSlider(Qt.Orientation.Horizontal)
        self._slider_opacity.setRange(0, 100)
        self._lbl_opacity = QLabel("72%")
        self._slider_opacity.valueChanged.connect(lambda v: self._lbl_opacity.setText(f"{v}%"))
        op_row.addWidget(self._slider_opacity, 1)
        op_row.addWidget(self._lbl_opacity)
        form.addRow("Độ mờ nền:", op_row)

        self._spin_max_lines = QSpinBox()
        self._spin_max_lines.setRange(1, 5)
        form.addRow("Số câu hiển thị tối đa:", self._spin_max_lines)

        self._spin_autohide = QDoubleSpinBox()
        self._spin_autohide.setRange(0.0, 60.0)
        self._spin_autohide.setSingleStep(1.0)
        self._spin_autohide.setSuffix(" s (0 = tắt)")
        form.addRow("Tự ẩn chữ khi im lặng:", self._spin_autohide)

        return w

    def _build_hotkeys_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        form.setSpacing(10)

        hint = QLabel("Định dạng ví dụ: Ctrl+Alt+S, Ctrl+Shift+H, Alt+F9")
        hint.setStyleSheet("color: #94A3B8; font-size: 12px;")
        form.addRow(hint)

        self._edit_hk_listen = QLineEdit()
        form.addRow("Bật / Tắt nghe:", self._edit_hk_listen)

        self._edit_hk_vis = QLineEdit()
        form.addRow("Ẩn / Hiện phụ đề:", self._edit_hk_vis)

        self._edit_hk_lock = QLineEdit()
        form.addRow("Khóa / Mở bấm xuyên qua:", self._edit_hk_lock)

        self._edit_hk_trans = QLineEdit()
        form.addRow("Bật / Tắt dịch thuật:", self._edit_hk_trans)

        return w

    def _refresh_devices(self) -> None:
        self._combo_device.clear()
        self._combo_device.addItem("Tự động (Loa hệ thống mặc định — WASAPI Loopback)", None)
        try:
            self._devices = list_audio_devices()
            for dev in self._devices:
                self._combo_device.addItem(dev.display_name, dev.index)
        except Exception as exc:
            QMessageBox.warning(self, "Lỗi âm thanh", f"Không thể liệt kê thiết bị âm thanh: {exc}")

        idx = self._combo_device.findData(self._config.audio.device_index)
        self._combo_device.setCurrentIndex(idx if idx >= 0 else 0)

    def _refresh_output_devices(self) -> None:
        self._combo_tts_out.clear()
        self._combo_tts_out.addItem("Loa mặc định của Windows", None)
        try:
            for dev in list_output_devices():
                self._combo_tts_out.addItem(dev.display_name, dev.index)
        except Exception:
            pass
        idx = self._combo_tts_out.findData(self._config.tts.output_device_index)
        self._combo_tts_out.setCurrentIndex(idx if idx >= 0 else 0)

    def _set_color_button(self, btn: QPushButton, hex_color: str) -> None:
        btn.setText(hex_color)
        btn.setStyleSheet(
            f"background-color: {hex_color}; color: #0F172A; font-weight: 600; "
            "border: 1px solid #475569; border-radius: 5px; padding: 4px 10px;"
        )

    def _pick_color(self, attr: str, btn: QPushButton) -> None:
        current = QColor(getattr(self._config.overlay, attr))
        chosen = QColorDialog.getColor(current, self, "Chọn màu")
        if chosen.isValid():
            hex_val = chosen.name().upper()
            setattr(self._config.overlay, attr, hex_val)
            self._set_color_button(btn, hex_val)

    def _update_stt_visibility(self) -> None:
        engine = self._combo_stt_engine.currentData()
        is_sherpa = engine == "sherpa"
        is_local = engine == "local"
        is_dg = engine == "deepgram"
        is_groq = engine == "groq"

        for w in (self._lbl_sherpa_model, self._combo_sherpa_model):
            w.setVisible(is_sherpa)
        for w in (self._lbl_local_model, self._combo_local_model):
            w.setVisible(is_local)
        for w in (self._lbl_threads, self._spin_threads):
            w.setVisible(is_local or is_sherpa)
        for w in (self._lbl_dg_key, self._edit_dg_key, self._lbl_dg_model, self._combo_dg_model):
            w.setVisible(is_dg)
        for w in (self._lbl_groq_key, self._edit_groq_key):
            w.setVisible(is_groq)

    def _update_trans_visibility(self) -> None:
        prov = self._combo_trans_provider.currentData()
        for w in (self._lbl_gemini_key, self._edit_gemini_key, self._lbl_gemini_model, self._edit_gemini_model):
            w.setVisible(prov == "gemini")
        for w in (
            self._lbl_openai_key,
            self._edit_openai_key,
            self._lbl_openai_url,
            self._edit_openai_url,
            self._lbl_openai_model,
            self._edit_openai_model,
        ):
            w.setVisible(prov == "openai")
        for w in (self._lbl_deepl_key, self._edit_deepl_key):
            w.setVisible(prov == "deepl")

    def _load_values(self) -> None:
        self._refresh_devices()
        self._refresh_output_devices()

        def _select(combo: QComboBox, val):
            i = combo.findData(val)
            if i >= 0:
                combo.setCurrentIndex(i)

        _select(self._combo_stt_engine, self._config.stt.engine)
        _select(self._combo_sherpa_model, self._config.stt.sherpa_model)
        _select(self._combo_src_lang, self._config.stt.language)
        _select(self._combo_local_model, self._config.stt.local_model)
        self._spin_threads.setValue(self._config.stt.cpu_threads)
        self._edit_dg_key.setText(self._config.stt.deepgram_api_key)
        self._combo_dg_model.setCurrentText(self._config.stt.deepgram_model)
        self._edit_groq_key.setText(self._config.stt.groq_api_key)
        self._spin_silence.setValue(self._config.audio.silence_duration_ms)
        self._spin_max_speech.setValue(self._config.audio.max_speech_duration_s)
        self._spin_interim.setValue(self._config.stt.interim_interval_s)
        self._chk_itn.setChecked(self._config.stt.enable_itn)
        self._edit_hotwords.setText(self._config.stt.hotwords)

        self._chk_trans_enabled.setChecked(self._config.translation.enabled)
        self._chk_trans_interim.setChecked(self._config.translation.translate_interim)
        _select(self._combo_tgt_lang, self._config.translation.target_language)
        _select(self._combo_trans_provider, self._config.translation.provider)
        self._edit_gemini_key.setText(self._config.translation.gemini_api_key)
        self._edit_gemini_model.setText(self._config.translation.gemini_model)
        self._edit_openai_key.setText(self._config.translation.openai_api_key)
        self._edit_openai_url.setText(self._config.translation.openai_base_url)
        self._edit_openai_model.setText(self._config.translation.openai_model)
        self._edit_deepl_key.setText(self._config.translation.deepl_api_key)

        self._chk_tts_enabled.setChecked(self._config.tts.enabled)
        _select(self._combo_tts_voice, self._config.tts.voice)
        self._spin_tts_rate.setValue(int(self._config.tts.rate_percent))
        self._chk_auto_duck.setChecked(self._config.tts.auto_duck)
        self._slider_duck.setValue(int(round(self._config.tts.duck_volume * 100)))
        self._chk_echo_guard.setChecked(self._config.tts.echo_guard)

        _select(self._combo_display_mode, self._config.overlay.display_mode)
        self._spin_orig_size.setValue(self._config.overlay.original_font_size)
        self._spin_trans_size.setValue(self._config.overlay.translated_font_size)
        self._set_color_button(self._btn_orig_color, self._config.overlay.original_color)
        self._set_color_button(self._btn_trans_color, self._config.overlay.translated_color)
        self._set_color_button(self._btn_bg_color, self._config.overlay.bg_color)
        self._slider_opacity.setValue(int(round(self._config.overlay.bg_opacity * 100)))
        self._spin_max_lines.setValue(self._config.overlay.max_lines)
        self._spin_autohide.setValue(self._config.overlay.auto_hide_seconds)

        self._edit_hk_listen.setText(self._config.hotkeys.toggle_listen)
        self._edit_hk_vis.setText(self._config.hotkeys.toggle_visibility)
        self._edit_hk_lock.setText(self._config.hotkeys.toggle_lock)
        self._edit_hk_trans.setText(self._config.hotkeys.toggle_translation)

        self._update_stt_visibility()
        self._update_trans_visibility()

    def _on_accept(self) -> None:
        self._config.audio.device_index = self._combo_device.currentData()
        self._config.audio.device_name = self._combo_device.currentText()
        self._config.audio.silence_duration_ms = self._spin_silence.value()
        self._config.audio.max_speech_duration_s = self._spin_max_speech.value()

        self._config.stt.engine = self._combo_stt_engine.currentData()
        self._config.stt.sherpa_model = self._combo_sherpa_model.currentData()
        self._config.stt.language = self._combo_src_lang.currentData()
        self._config.stt.local_model = self._combo_local_model.currentData()
        self._config.stt.cpu_threads = self._spin_threads.value()
        self._config.stt.deepgram_api_key = self._edit_dg_key.text().strip()
        self._config.stt.deepgram_model = self._combo_dg_model.currentText()
        self._config.stt.groq_api_key = self._edit_groq_key.text().strip()
        self._config.stt.interim_interval_s = self._spin_interim.value()
        self._config.stt.enable_itn = self._chk_itn.isChecked()
        self._config.stt.hotwords = self._edit_hotwords.text().strip()

        self._config.translation.enabled = self._chk_trans_enabled.isChecked()
        self._config.translation.translate_interim = self._chk_trans_interim.isChecked()
        self._config.translation.target_language = self._combo_tgt_lang.currentData()
        self._config.translation.provider = self._combo_trans_provider.currentData()
        self._config.translation.gemini_api_key = self._edit_gemini_key.text().strip()
        self._config.translation.gemini_model = self._edit_gemini_model.text().strip()
        self._config.translation.openai_api_key = self._edit_openai_key.text().strip()
        self._config.translation.openai_base_url = self._edit_openai_url.text().strip()
        self._config.translation.openai_model = self._edit_openai_model.text().strip()
        self._config.translation.deepl_api_key = self._edit_deepl_key.text().strip()

        self._config.tts.enabled = self._chk_tts_enabled.isChecked()
        self._config.tts.voice = self._combo_tts_voice.currentData()
        self._config.tts.rate_percent = self._spin_tts_rate.value()
        self._config.tts.output_device_index = self._combo_tts_out.currentData()
        self._config.tts.output_device_name = self._combo_tts_out.currentText()
        self._config.tts.auto_duck = self._chk_auto_duck.isChecked()
        self._config.tts.duck_volume = self._slider_duck.value() / 100.0
        self._config.tts.echo_guard = self._chk_echo_guard.isChecked()

        self._config.overlay.display_mode = self._combo_display_mode.currentData()
        self._config.overlay.original_font_size = self._spin_orig_size.value()
        self._config.overlay.translated_font_size = self._spin_trans_size.value()
        self._config.overlay.bg_opacity = self._slider_opacity.value() / 100.0
        self._config.overlay.max_lines = self._spin_max_lines.value()
        self._config.overlay.auto_hide_seconds = self._spin_autohide.value()

        self._config.hotkeys.toggle_listen = self._edit_hk_listen.text().strip()
        self._config.hotkeys.toggle_visibility = self._edit_hk_vis.text().strip()
        self._config.hotkeys.toggle_lock = self._edit_hk_lock.text().strip()
        self._config.hotkeys.toggle_translation = self._edit_hk_trans.text().strip()

        self.accept()

    def get_config(self) -> AppConfig:
        return self._config
