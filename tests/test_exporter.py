from pathlib import Path

from src.core.exporter import (
    TranscriptRecord,
    export_srt,
    export_txt,
    format_srt_timestamp,
)


def test_format_srt_timestamp() -> None:
    assert format_srt_timestamp(0.0) == "00:00:00,000"
    assert format_srt_timestamp(65.432) == "00:01:05,432"
    assert format_srt_timestamp(3661.5) == "01:01:01,500"
    assert format_srt_timestamp(-2.0) == "00:00:00,000"


def test_export_srt_bilingual_and_single(tmp_path: Path) -> None:
    records = [
        TranscriptRecord(
            segment_id=1,
            start_ts=1.0,
            end_ts=3.5,
            original_text="Hello world",
            translated_text="Xin chào thế giới",
            language="en",
            wall_time="12:00:01",
        ),
        TranscriptRecord(
            segment_id=2,
            start_ts=4.0,
            end_ts=6.2,
            original_text="How are you?",
            translated_text="Bạn khỏe không?",
            language="en",
            wall_time="12:00:04",
        ),
    ]

    srt_bi = tmp_path / "bi.srt"
    assert export_srt(records, srt_bi, mode="bilingual") == 2
    content = srt_bi.read_text(encoding="utf-8")
    assert "00:00:01,000 --> 00:00:03,500" in content
    assert "Hello world\nXin chào thế giới" in content

    srt_tr = tmp_path / "tr.srt"
    assert export_srt(records, srt_tr, mode="translated_only") == 2
    tr_content = srt_tr.read_text(encoding="utf-8")
    assert "Hello world" not in tr_content
    assert "Xin chào thế giới" in tr_content


def test_export_txt(tmp_path: Path) -> None:
    records = [
        TranscriptRecord(
            segment_id=1,
            start_ts=0.0,
            end_ts=2.0,
            original_text="Good morning",
            translated_text="Chào buổi sáng",
            wall_time="08:00:00",
        )
    ]
    out = tmp_path / "out.txt"
    assert export_txt(records, out, mode="bilingual") == 1
    txt = out.read_text(encoding="utf-8")
    assert "[08:00:00] Good morning" in txt
    assert "-> Chào buổi sáng" in txt
