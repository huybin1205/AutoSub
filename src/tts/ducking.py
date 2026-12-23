"""Windows Core Audio session auto-ducking (lowers other apps while TTS speaks)."""

from __future__ import annotations

import logging
import os
import threading
from typing import Dict

logger = logging.getLogger(__name__)


class AudioDucker:
    """Temporarily lowers volume of other Windows audio apps during TTS playback."""

    def __init__(self, duck_ratio: float = 0.25) -> None:
        self.duck_ratio = max(0.05, min(0.95, float(duck_ratio)))
        self._own_pid = os.getpid()
        self._lock = threading.Lock()
        self._saved_volumes: Dict[int, float] = {}
        self._ducked = False

    def duck(self) -> None:
        """Lower volume of all other active audio sessions."""
        with self._lock:
            if self._ducked:
                return
            try:
                import comtypes
                from pycaw.pycaw import AudioUtilities

                comtypes.CoInitialize()
                try:
                    sessions = AudioUtilities.GetAllSessions()
                    saved: Dict[int, float] = {}
                    for session in sessions:
                        proc = session.Process
                        if proc is None:
                            continue
                        pid = proc.pid
                        if pid == self._own_pid or pid == 0:
                            continue
                        vol = session.SimpleAudioVolume
                        if vol is None:
                            continue
                        cur = float(vol.GetMasterVolume())
                        if cur > 0.02:
                            saved[pid] = cur
                            vol.SetMasterVolume(max(0.02, cur * self.duck_ratio), None)
                    self._saved_volumes = saved
                    self._ducked = True
                finally:
                    comtypes.CoUninitialize()
            except Exception as exc:
                logger.debug("AudioDucker.duck skipped: %s", exc)

    def restore(self) -> None:
        """Restore previously ducked sessions back to their original volumes."""
        with self._lock:
            if not self._ducked:
                return
            saved = dict(self._saved_volumes)
            self._saved_volumes.clear()
            self._ducked = False
            if not saved:
                return
            try:
                import comtypes
                from pycaw.pycaw import AudioUtilities

                comtypes.CoInitialize()
                try:
                    sessions = AudioUtilities.GetAllSessions()
                    for session in sessions:
                        proc = session.Process
                        if proc is None:
                            continue
                        pid = proc.pid
                        if pid in saved and session.SimpleAudioVolume is not None:
                            session.SimpleAudioVolume.SetMasterVolume(saved[pid], None)
                finally:
                    comtypes.CoUninitialize()
            except Exception as exc:
                logger.debug("AudioDucker.restore error: %s", exc)
