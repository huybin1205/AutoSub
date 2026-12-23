# AutoSub — Phụ đề & Dịch Âm Thanh Hệ Thống Real-time cho Windows

Ứng dụng thu trực tiếp âm thanh đang phát trên Windows (**WASAPI Loopback** — không cần cài Virtual Audio Cable hay bật Stereo Mix), nhận diện giọng nói đa ngôn ngữ gần như real-time và tự động dịch, hiển thị dưới dạng khung phụ đề nổi trong suốt.

## Tính năng nổi bật
- **Thu âm hệ thống trực tiếp**: Tự động bắt loa/tai nghe mặc định của Windows, hỗ trợ chọn loa khác hoặc Micro.
- **Hybrid Speech-to-Text (STT)**:
  - **Local miễn phí (mặc định)**: `faster-whisper` (CTranslate2 INT8) tối ưu cho CPU + `Silero VAD ONNX` (không cần GPU rời, không cần cài PyTorch).
  - **Cloud siêu nhanh (tùy chọn)**: Deepgram Nova WebSocket (~300ms) & Groq Whisper (`whisper-large-v3-turbo`).
- **Dịch đa ngôn ngữ**:
  - **Mặc định miễn phí**: Google Translate không cần API key.
  - **Tùy chọn nâng cao**: Gemini (`gemini-2.5-flash`), OpenAI / Ollama, DeepL API.
- **Giao diện Overlay PySide6 nhẹ RAM**:
  - Hiển thị song ngữ (câu gốc + bản dịch), hoặc chỉ câu gốc / chỉ bản dịch.
  - **Click-through (Khóa bấm xuyên qua)**: Không cản thao tác khi xem phim hoặc chơi game.
  - Kéo thả vị trí, thay đổi kích thước, tùy chỉnh cỡ chữ, màu sắc, độ mờ nền, tự ẩn khi im lặng.
- **Lịch sử hội thoại & Xuất file**: Tìm kiếm, sao chép và xuất phụ đề `.srt` / `.txt`.

## Cài đặt & Khởi chạy

```powershell
# 1. Tạo môi trường ảo và cài thư viện (nếu chưa cài)
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt

# 2. Chạy ứng dụng
.\.venv\Scripts\python run.py
```

## Phím tắt toàn cục mặc định
- `Ctrl + Alt + S`: Bật / Tắt nhận diện âm thanh
- `Ctrl + Alt + H`: Ẩn / Hiện khung phụ đề
- `Ctrl + Alt + L`: Khóa / Mở khóa chế độ bấm xuyên qua (Click-through)
- `Ctrl + Alt + T`: Bật / Tắt dịch tự động
