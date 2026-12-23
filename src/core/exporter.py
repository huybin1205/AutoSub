"""Transcript history records and .srt / .txt subtitle exporters."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, List


@dataclass
class TranscriptRecord:
    segment_id: int
    start_ts: float
    end_ts: float
    original_text: str
    translated_text: str = ""
    language: str = ""
    wall_time: str = ""

    def __post_init__(self) -> None:
        if not self.wall_time:
            self.wall_time = datetime.now().strftime("%H:%M:%S")


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds as SRT timestamp HH:MM:SS,mmm."""
    total_ms = max(0, int(round(seconds * 1000)))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def export_srt(
    records: Iterable[TranscriptRecord],
    output_path: Path,
    mode: str = "bilingual",  # "bilingual" | "translated_only" | "original_only"
) -> int:
    """Export transcript records to a UTF-8 .srt file. Returns number of entries written."""
    blocks: List[str] = []
    idx = 1
    for rec in records:
        orig = rec.original_text.strip()
        trans = rec.translated_text.strip()
        if not orig and not trans:
            continue

        if mode == "translated_only":
            body = trans or orig
        elif mode == "original_only":
            body = orig or trans
        else:
            body = f"{orig}\n{trans}" if (orig and trans and orig != trans) else (trans or orig)

        start = format_srt_timestamp(rec.start_ts)
        end = format_srt_timestamp(max(rec.end_ts, rec.start_ts + 0.5))
        blocks.append(f"{idx}\n{start} --> {end}\n{body}")
        idx += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n\n".join(blocks) + ("\n" if blocks else ""), encoding="utf-8")
    return idx - 1


def export_txt(
    records: Iterable[TranscriptRecord],
    output_path: Path,
    mode: str = "bilingual",
) -> int:
    """Export transcript records to a readable UTF-8 .txt file. Returns number of lines written."""
    lines: List[str] = []
    for rec in records:
        orig = rec.original_text.strip()
        trans = rec.translated_text.strip()
        if not orig and not trans:
            continue
        ts = rec.wall_time or format_srt_timestamp(rec.start_ts)
        if mode == "translated_only":
            lines.append(f"[{ts}] {trans or orig}")
        elif mode == "original_only":
            lines.append(f"[{ts}] {orig or trans}")
        else:
            if orig and trans and orig != trans:
                lines.append(f"[{ts}] {orig}\n          -> {trans}")
            else:
                lines.append(f"[{ts}] {trans or orig}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)
