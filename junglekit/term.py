# SPDX-License-Identifier: AGPL-3.0-or-later
"""Raw terminal control: alternate screen, non-blocking key input, safe restore.

Supports Unix TTYs (termios + select) and Windows 10/11 consoles (Win32 VT100
24-bit TrueColor + UTF-8 codepage + msvcrt non-blocking key input).
"""

import os
import signal
import sys
import time

_IS_WINDOWS = sys.platform == "win32"

if _IS_WINDOWS:
    import ctypes
    import msvcrt
    select = None
    termios = None
else:
    import select
    import termios

_CSI_KEYS = {
    "A": "up", "B": "down", "C": "right", "D": "left",
    "H": "home", "F": "end", "Z": "shift-tab",
    "P": "f1", "Q": "f2", "R": "f3", "S": "f4",
}
_TILDE_KEYS = {
    "1": "home", "2": "insert", "3": "delete", "4": "end",
    "5": "pgup", "6": "pgdn", "7": "home", "8": "end",
    "11": "f1", "12": "f2", "13": "f3", "14": "f4", "15": "f5",
}
_WIN_EXT_KEYS = {
    "H": "up", "P": "down", "K": "left", "M": "right",
    "G": "home", "O": "end", "I": "pgup", "Q": "pgdn",
    "R": "insert", "S": "delete",
    ";": "f1", "<": "f2", "=": "f3", ">": "f4", "?": "f5",
}

# Win32 console constants
_STD_INPUT_HANDLE = -10
_STD_OUTPUT_HANDLE = -11
_ENABLE_PROCESSED_INPUT = 0x0001
_ENABLE_LINE_INPUT = 0x0002
_ENABLE_ECHO_INPUT = 0x0004
_ENABLE_PROCESSED_OUTPUT = 0x0001
_ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004
_DISABLE_NEWLINE_AUTO_RETURN = 0x0008
_CP_UTF8 = 65001


def split_keys(text):
    """Parse decoded terminal input -> (keys, rest).

    `rest` is an escape sequence cut off at the end of the chunk (possibly a
    lone ESC); the caller may wait for more input or settle it with parse_keys.
    """
    keys = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "\x1b":
            if i + 1 >= n:
                return keys, text[i:]
            nxt = text[i + 1]
            if nxt in "[O":
                if i + 2 >= n:
                    return keys, text[i:]
                if nxt == "[" and text[i + 2] == "[":   # Linux console F1-F5: ESC [ [ A..E
                    if i + 3 >= n:
                        return keys, text[i:]
                    if text[i + 3] in "ABCDE":
                        keys.append(f"f{'ABCDE'.index(text[i + 3]) + 1}")
                    i += 4
                    continue
                j = i + 2
                while j < n and " " <= text[j] <= "?":   # parameter / intermediate bytes
                    j += 1
                if j >= n:
                    return keys, text[i:]
                final = text[j]
                if not ("@" <= final <= "~"):            # aborted sequence: drop it
                    i = j
                    continue
                params = text[i + 2:j]
                if final == "M" and params.startswith(("<0;", "<32;")):
                    # SGR left click and drag. Bound the input before parsing coordinates.
                    xy = params.split(";")[1:]
                    if len(xy) == 2 and all(s.isdecimal() and len(s) <= 5 for s in xy):
                        keys.append(f"mouse:{int(xy[0])-1}:{int(xy[1])-1}")
                elif final == "~":
                    keys.append(_TILDE_KEYS.get(params.split(";")[0], "unknown"))
                elif final in _CSI_KEYS:
                    keys.append(_CSI_KEYS[final])
                i = j + 1
                continue
            if nxt == "\x1b":
                keys.append("esc")
                i += 1
                continue
            keys.append("alt-" + nxt)
            i += 2
            continue
        code = ord(c)
        if c in "\r\n":
            keys.append("enter")
        elif c in "\x7f\x08":
            keys.append("backspace")
        elif c == "\t":
            keys.append("tab")
        elif c == " ":
            keys.append("space")
        elif 1 <= code <= 26:
            keys.append(f"ctrl-{chr(ord('a') + code - 1)}")
        elif code >= 32:
            keys.append(c)
        i += 1
    return keys, ""


def parse_keys(text):
    """Turn a chunk of decoded terminal input into a list of key names."""
    keys, rest = split_keys(text)
    if rest == "\x1b":
        keys.append("esc")
    elif len(rest) == 2:
        keys.append("alt-" + rest[1])
    return keys


def parse_win_keys(chars):
    """Translate a sequence of characters from ``msvcrt.getwch()`` into key names."""
    keys = []
    i, n = 0, len(chars)
    while i < n:
        c = chars[i]
        if c in ("\x00", "\xe0"):
            if i + 1 < n:
                mapped = _WIN_EXT_KEYS.get(chars[i + 1])
                if mapped:
                    keys.append(mapped)
                i += 2
            else:
                i += 1
            continue
        code = ord(c)
        if c == "\x1b":
            keys.append("esc")
        elif c in "\r\n":
            keys.append("enter")
        elif c in "\x7f\x08":
            keys.append("backspace")
        elif c == "\t":
            keys.append("tab")
        elif c == " ":
            keys.append("space")
        elif 1 <= code <= 26:
            keys.append(f"ctrl-{chr(ord('a') + code - 1)}")
        elif code >= 32:
            keys.append(c)
        i += 1
    return keys


class Terminal:
    """Context manager owning the tty for the lifetime of the app."""

    def __init__(self, title="JungleKit"):
        self.fd_in = sys.stdin.fileno()
        self.fd_out = sys.stdout.fileno()
        self.title = title
        self._old = None
        self._win_state = None
        self._active = False

    # -- lifecycle -------------------------------------------------------
    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()
        return False

    def start(self):
        if not os.isatty(self.fd_in) or not os.isatty(self.fd_out):
            raise RuntimeError("JungleKit needs an interactive terminal (a TTY).")
        if _IS_WINDOWS:
            self._start_windows()
        else:
            self._start_unix()
        self._active = True
        # alt screen, hide cursor, no autowrap, reset attrs, clear, window title
        self.write(f"\x1b[?1049h\x1b[?25l\x1b[?7l\x1b[0m\x1b[2J\x1b[H\x1b]2;{self.title}\x07")

    def _start_unix(self):
        self._old = termios.tcgetattr(self.fd_in)
        new = termios.tcgetattr(self.fd_in)
        new[0] &= ~(termios.IXON | termios.ICRNL | termios.INLCR | termios.IGNCR)
        new[3] &= ~(termios.ECHO | termios.ICANON | termios.ISIG | termios.IEXTEN)
        new[6][termios.VMIN] = 0
        new[6][termios.VTIME] = 0
        termios.tcsetattr(self.fd_in, termios.TCSANOW, new)
        for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
            if sig is not None:
                signal.signal(sig, self._on_signal)

    def _start_windows(self):
        k32 = ctypes.windll.kernel32
        h_in = k32.GetStdHandle(_STD_INPUT_HANDLE)
        h_out = k32.GetStdHandle(_STD_OUTPUT_HANDLE)
        old_in = ctypes.c_uint32()
        old_out = ctypes.c_uint32()
        have_in = bool(k32.GetConsoleMode(h_in, ctypes.byref(old_in)))
        have_out = bool(k32.GetConsoleMode(h_out, ctypes.byref(old_out)))
        old_cp_in = int(k32.GetConsoleCP())
        old_cp_out = int(k32.GetConsoleOutputCP())
        self._win_state = (h_in, h_out, old_in.value if have_in else None,
                           old_out.value if have_out else None, old_cp_in, old_cp_out)

        k32.SetConsoleCP(_CP_UTF8)
        k32.SetConsoleOutputCP(_CP_UTF8)
        if have_out:
            want_out = old_out.value | _ENABLE_PROCESSED_OUTPUT | _ENABLE_VIRTUAL_TERMINAL_PROCESSING
            if not k32.SetConsoleMode(h_out, want_out | _DISABLE_NEWLINE_AUTO_RETURN):
                k32.SetConsoleMode(h_out, want_out)
        if have_in:
            want_in = old_in.value & ~(_ENABLE_LINE_INPUT | _ENABLE_ECHO_INPUT | _ENABLE_PROCESSED_INPUT)
            k32.SetConsoleMode(h_in, want_in)
        try:
            k32.SetConsoleTitleW(self.title)
        except Exception:
            pass
        try:
            signal.signal(signal.SIGTERM, self._on_signal)
        except (ValueError, OSError):
            pass

    def slider_mouse(self, enabled):
        if not _IS_WINDOWS and self._active:
            self.write("\x1b[?1006h\x1b[?1002h" if enabled else "\x1b[?1002l\x1b[?1006l")

    def stop(self):
        if not self._active:
            return
        try:
            self.slider_mouse(False)
            self.write("\x1b[?2026l\x1b[0m\x1b[2J\x1b[H\x1b[?7h\x1b[?25h\x1b[?1049l")
        except OSError:
            pass
        self._active = False
        if _IS_WINDOWS:
            if self._win_state is not None:
                h_in, h_out, old_in, old_out, old_cp_in, old_cp_out = self._win_state
                self._win_state = None
                try:
                    k32 = ctypes.windll.kernel32
                    if old_out is not None:
                        k32.SetConsoleMode(h_out, old_out)
                    if old_in is not None:
                        k32.SetConsoleMode(h_in, old_in)
                    if old_cp_in:
                        k32.SetConsoleCP(old_cp_in)
                    if old_cp_out:
                        k32.SetConsoleOutputCP(old_cp_out)
                except Exception:
                    pass
        elif self._old is not None:
            try:
                termios.tcsetattr(self.fd_in, termios.TCSADRAIN, self._old)
            except (OSError, termios.error):
                pass

    def _on_signal(self, signum, frame):
        raise SystemExit(128 + signum)

    # -- io ----------------------------------------------------------------
    def write(self, data):
        if isinstance(data, str):
            data = data.encode("utf-8", "replace")
        view = memoryview(data)
        while view:
            try:
                written = os.write(self.fd_out, view)
            except InterruptedError:
                continue
            except BlockingIOError:
                if select is not None:
                    select.select([], [self.fd_out], [], 0.05)
                else:
                    time.sleep(0.005)
                continue
            view = view[written:]

    def size(self):
        try:
            sz = os.get_terminal_size(self.fd_out)
            return max(16, sz.columns), max(8, sz.lines)
        except OSError:
            return 80, 24

    def _wait(self, timeout):
        try:
            return bool(select.select([self.fd_in], [], [], max(0.0, timeout))[0])
        except InterruptedError:
            return False

    def _drain(self):
        chunks = []
        while True:
            try:
                b = os.read(self.fd_in, 4096)
            except (BlockingIOError, InterruptedError):
                break
            if not b:
                break
            chunks.append(b)
            if len(b) < 4096:
                break
        return b"".join(chunks)

    def _read_keys_windows(self, timeout):
        deadline = time.monotonic() + max(0.0, timeout)
        while not msvcrt.kbhit():
            left = deadline - time.monotonic()
            if left <= 0.0:
                return []
            time.sleep(min(0.008, left))
        chars = []
        while msvcrt.kbhit():
            ch = msvcrt.getwch()
            chars.append(ch)
            if ch in ("\x00", "\xe0") and msvcrt.kbhit():
                chars.append(msvcrt.getwch())
        return parse_win_keys(chars)

    def read_keys(self, timeout):
        """Wait up to `timeout` seconds for input; return list of key names."""
        if _IS_WINDOWS:
            return self._read_keys_windows(timeout)
        if not self._wait(timeout):
            return []
        data = self._drain()
        for _ in range(4):
            if not split_keys(data.decode("utf-8", "ignore"))[1] or not self._wait(0.05):
                break
            data += self._drain()
        return parse_keys(data.decode("utf-8", "ignore"))
