from __future__ import annotations

import re
from dataclasses import dataclass

_TIME_RE = re.compile(
    r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})"
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_DIALOGUE_LINE_RE = re.compile(r"^\s*\[([^\]]{1,60})\]\s*:\s*(.+)$")


@dataclass
class SrtCue:
    index: int
    start_ms: int
    end_ms: int
    text: str


@dataclass
class DialogueTurn:
    speaker: str | None
    text: str


def _to_ms(h: str, m: str, s: str, ms: str) -> int:
    ms_val = int(ms.ljust(3, "0")[:3])
    return ((int(h) * 3600) + (int(m) * 60) + int(s)) * 1000 + ms_val


def parse_srt(content: str) -> list[SrtCue]:
    """Parse standard .srt subtitle text into ordered SrtCue entries."""
    text = content.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n\s*\n", text.strip())
    cues: list[SrtCue] = []
    idx_counter = 1

    for block in blocks:
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        if not lines:
            continue
        time_line_idx = None
        match = None
        for i, ln in enumerate(lines[:2]):
            m = _TIME_RE.search(ln)
            if m:
                time_line_idx = i
                match = m
                break
        if match is None or time_line_idx is None:
            continue

        start_ms = _to_ms(*match.groups()[:4])
        end_ms = _to_ms(*match.groups()[4:])
        if end_ms <= start_ms:
            end_ms = start_ms + 500

        body_lines = lines[time_line_idx + 1 :]
        body = " ".join(body_lines)
        body = _HTML_TAG_RE.sub("", body)
        body = re.sub(r"\s+", " ", body).strip()
        if not body:
            continue

        cues.append(SrtCue(index=idx_counter, start_ms=start_ms, end_ms=end_ms, text=body))
        idx_counter += 1

    cues.sort(key=lambda c: c.start_ms)
    return cues


def parse_dialogue(script: str) -> list[DialogueTurn]:
    """Parse multi-speaker dialogue lines like '[Mai Anh]: Xin chào!'."""
    turns: list[DialogueTurn] = []
    current_speaker: str | None = None
    for raw_line in script.replace("\r\n", "\n").split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        m = _DIALOGUE_LINE_RE.match(line)
        if m:
            current_speaker = m.group(1).strip()
            spoken = m.group(2).strip()
            if spoken:
                turns.append(DialogueTurn(speaker=current_speaker, text=spoken))
        else:
            turns.append(DialogueTurn(speaker=current_speaker, text=line))
    return turns


def split_long_text_segments(text: str, max_chars: int = 260) -> list[str]:
    """Split long article/book text into sentence-aware segments for progress tracking."""
    raw = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not raw:
        return []
    paragraphs = [p.strip() for p in re.split(r"\n+", raw) if p.strip()]
    segments: list[str] = []

    for para in paragraphs:
        if len(para) <= max_chars:
            segments.append(para)
            continue
        # Split paragraph by sentence endings
        sentences = re.split(r"(?<=[.!?…])\s+", para)
        buf = ""
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            if len(sent) > max_chars:
                if buf:
                    segments.append(buf)
                    buf = ""
                clauses = re.split(r"(?<=[,;:\-–—])\s+", sent)
                cbuf = ""
                for cl in clauses:
                    cand = f"{cbuf} {cl}".strip()
                    if len(cand) > max_chars and cbuf:
                        segments.append(cbuf)
                        cbuf = cl
                    else:
                        cbuf = cand
                if cbuf:
                    segments.append(cbuf)
            else:
                cand = f"{buf} {sent}".strip()
                if len(cand) > max_chars and buf:
                    segments.append(buf)
                    buf = sent
                else:
                    buf = cand
        if buf:
            segments.append(buf)
    return segments
