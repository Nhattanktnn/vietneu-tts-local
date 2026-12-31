from __future__ import annotations

import logging
import re
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, TextIO

BASE_DIR = Path(__file__).parent.resolve()
LOGS_DIR = BASE_DIR / "logs"
LOG_FILE = LOGS_DIR / "server.log"
MAX_ENTRIES = 600
MAX_LOG_FILE_BYTES = 2 * 1024 * 1024  # 2 MB

_ANSI_ESCAPE_RE = re.compile(r"\x1b(?:\[[0-9;?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])")
_CTRL_CHAR_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences and non-printable control characters."""
    return _CTRL_CHAR_RE.sub("", _ANSI_ESCAPE_RE.sub("", text))


class _LogStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: deque[dict[str, Any]] = deque(maxlen=MAX_ENTRIES)
        self._seq = 0
        self._started_at = time.time()
        self._installed = False
        self._file_fh: TextIO | None = None

    def _ensure_file(self) -> TextIO | None:
        if self._file_fh is not None:
            return self._file_fh
        try:
            LOGS_DIR.mkdir(parents=True, exist_ok=True)
            if LOG_FILE.exists() and LOG_FILE.stat().st_size > MAX_LOG_FILE_BYTES:
                old = LOGS_DIR / "server.old.log"
                try:
                    if old.exists():
                        old.unlink()
                    LOG_FILE.replace(old)
                except OSError:
                    pass
            self._file_fh = open(LOG_FILE, "a", encoding="utf-8", errors="replace")
        except OSError:
            self._file_fh = None
        return self._file_fh

    def append(self, text: str, *, level: str = "INFO", source: str = "app") -> None:
        clean = strip_ansi(text).rstrip("\r\n")
        if not clean.strip():
            return
        # Keep Live Console clean by suppressing routine UI keep-alive heartbeat access logs
        if "/v1/system/heartbeat" in clean or "/v1/system/logs" in clean:
            return
        upper = clean.upper()
        resolved_level = level.upper()
        if resolved_level == "INFO":
            if "ERROR" in upper or "TRACEBACK" in upper or "EXCEPTION" in upper or " 500 " in clean or " 502 " in clean:
                resolved_level = "ERROR"
            elif "WARNING" in upper or "WARN" in upper or " 404 " in clean or " 400 " in clean or " 403 " in clean:
                resolved_level = "WARNING"

        ts = time.strftime("%H:%M:%S")
        with self._lock:
            self._seq += 1
            entry = {
                "seq": self._seq,
                "ts": ts,
                "level": resolved_level,
                "source": source,
                "text": clean,
            }
            self._entries.append(entry)
            fh = self._ensure_file()
            if fh is not None:
                try:
                    fh.write(f"[{ts}] [{resolved_level}] {clean}\n")
                    fh.flush()
                except OSError:
                    pass

    def get_entries(self, since: int = 0) -> dict[str, Any]:
        with self._lock:
            if since > 0:
                items = [e for e in self._entries if e["seq"] > since]
            else:
                items = list(self._entries)
            return {
                "entries": items,
                "latest_seq": self._seq,
                "uptime_sec": round(time.time() - self._started_at, 1),
                "log_file": str(LOG_FILE),
            }

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


store = _LogStore()


class _RingLogHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            store.append(msg, level=record.levelname, source=record.name)
        except Exception:
            pass


class _TeeStream:
    def __init__(self, orig: TextIO | None, level: str, source: str) -> None:
        self._orig = orig
        self._level = level
        self._source = source
        self._buf = ""

    def write(self, data: str) -> int:
        if self._orig is not None:
            try:
                self._orig.write(data)
            except Exception:
                pass
        if not isinstance(data, str):
            data = str(data)
        self._buf += data
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            store.append(line, level=self._level, source=self._source)
        return len(data)

    def flush(self) -> None:
        if self._buf.strip():
            store.append(self._buf, level=self._level, source=self._source)
            self._buf = ""
        if self._orig is not None:
            try:
                self._orig.flush()
            except Exception:
                pass

    def isatty(self) -> bool:
        return bool(self._orig and hasattr(self._orig, "isatty") and self._orig.isatty())

    def __getattr__(self, name: str) -> Any:
        if self._orig is not None:
            return getattr(self._orig, name)
        raise AttributeError(name)


def install_log_capture() -> None:
    """Capture stdout/stderr and uvicorn/Python loggers into memory ring buffer + logs/server.log."""
    handler = _RingLogHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))

    for logger_name in ("", "uvicorn", "uvicorn.error", "uvicorn.access", "Vieneu"):
        lg = logging.getLogger(logger_name)
        if not any(isinstance(h, _RingLogHandler) for h in lg.handlers):
            lg.addHandler(handler)

    if not store._installed:
        if not isinstance(sys.stdout, _TeeStream):
            sys.stdout = _TeeStream(sys.stdout, "INFO", "stdout")  # type: ignore[assignment]
        if not isinstance(sys.stderr, _TeeStream):
            sys.stderr = _TeeStream(sys.stderr, "INFO", "stderr")  # type: ignore[assignment]
        store._installed = True
