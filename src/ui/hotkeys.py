"""Windows native global hotkeys using Win32 RegisterHotKey + Qt nativeEventFilter."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import logging
import sys
from typing import Callable, Dict, Optional, Tuple

from PySide6.QtCore import QAbstractNativeEventFilter, QCoreApplication

logger = logging.getLogger(__name__)

WM_HOTKEY = 0x0312
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000

_VK_SPECIAL = {
    "SPACE": 0x20,
    "RETURN": 0x0D,
    "ENTER": 0x0D,
    "ESC": 0x1B,
    "ESCAPE": 0x1B,
    "TAB": 0x09,
    "UP": 0x26,
    "DOWN": 0x28,
    "LEFT": 0x25,
    "RIGHT": 0x27,
    "HOME": 0x24,
    "END": 0x23,
    "PGUP": 0x21,
    "PGDN": 0x22,
    "INSERT": 0x2D,
    "DELETE": 0x2E,
}
for _i in range(1, 13):
    _VK_SPECIAL[f"F{_i}"] = 0x70 + (_i - 1)


def parse_hotkey(shortcut: str) -> Optional[Tuple[int, int]]:
    """Parse 'Ctrl+Alt+S' into (win32_modifiers, vk_code)."""
    if not shortcut or not shortcut.strip():
        return None
    parts = [p.strip().upper() for p in shortcut.split("+") if p.strip()]
    if not parts:
        return None

    mods = MOD_NOREPEAT
    vk: Optional[int] = None
    for part in parts:
        if part in ("CTRL", "CONTROL"):
            mods |= MOD_CONTROL
        elif part == "ALT":
            mods |= MOD_ALT
        elif part == "SHIFT":
            mods |= MOD_SHIFT
        elif part in ("WIN", "META", "SUPER"):
            mods |= MOD_WIN
        elif part in _VK_SPECIAL:
            vk = _VK_SPECIAL[part]
        elif len(part) == 1 and part.isalnum():
            vk = ord(part)
        else:
            logger.warning("Unsupported hotkey token: %s", part)
            return None

    if vk is None:
        return None
    return (mods, vk)


class GlobalHotkeyManager(QAbstractNativeEventFilter):
    """Registers and dispatches system-wide hotkeys on Windows without admin rights."""

    def __init__(self, app: QCoreApplication) -> None:
        super().__init__()
        self._app = app
        self._callbacks: Dict[int, Callable[[], None]] = {}
        self._next_id = 100
        self._installed = False

        if sys.platform == "win32":
            self._user32 = ctypes.windll.user32
            self._app.installNativeEventFilter(self)
            self._installed = True
        else:
            self._user32 = None

    def register(self, shortcut: str, callback: Callable[[], None]) -> bool:
        if self._user32 is None:
            return False
        parsed = parse_hotkey(shortcut)
        if parsed is None:
            return False
        mods, vk = parsed
        hk_id = self._next_id
        self._next_id += 1
        ok = bool(self._user32.RegisterHotKey(None, hk_id, mods, vk))
        if ok:
            self._callbacks[hk_id] = callback
            logger.info("Registered global hotkey '%s' (id=%d)", shortcut, hk_id)
        else:
            logger.warning("Could not register global hotkey '%s' (may be in use).", shortcut)
        return ok

    def unregister_all(self) -> None:
        if self._user32 is None:
            return
        for hk_id in list(self._callbacks.keys()):
            try:
                self._user32.UnregisterHotKey(None, hk_id)
            except Exception:
                pass
        self._callbacks.clear()

    def cleanup(self) -> None:
        self.unregister_all()
        if self._installed:
            try:
                self._app.removeNativeEventFilter(self)
            except Exception:
                pass
            self._installed = False

    def nativeEventFilter(self, eventType, message):  # noqa: N802
        if eventType in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
            try:
                addr = int(message)
                if addr == 0:
                    return False, 0
                msg = wintypes.MSG.from_address(addr)
                if msg.message == WM_HOTKEY:
                    hk_id = int(msg.wParam)
                    cb = self._callbacks.get(hk_id)
                    if cb is not None:
                        cb()
                        return True, 0
            except Exception as exc:
                logger.debug("nativeEventFilter error: %s", exc)
        return False, 0
