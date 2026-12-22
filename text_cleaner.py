from __future__ import annotations

import re

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((?:[^)]+)\)")
_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\((?:[^)]+)\)")
_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_HEADING_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
_BULLET_RE = re.compile(r"(?m)^\s*[-*•▪▫◦●○►▸]+\s+")
_BLOCKQUOTE_RE = re.compile(r"(?m)^\s*>\s*")
_BOLD_ITALIC_RE = re.compile(r"(\*{1,3}|_{1,3})(.+?)\1")
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0000FE00-\U0000FE0F"
    "\U0001F1E6-\U0001F1FF"
    "]+",
    flags=re.UNICODE,
)


def clean_text_for_tts(text: str, *, strip_markdown: bool = True) -> str:
    """Sanitize pasted web/ChatGPT text so VieNeu reads cleanly without dropping words."""
    if not text:
        return ""

    s = _ZERO_WIDTH_RE.sub("", text)
    s = s.replace("\r\n", "\n").replace("\r", "\n")

    if strip_markdown:
        s = _CODE_BLOCK_RE.sub(" ", s)
        s = _MD_IMAGE_RE.sub(r"\1", s)
        s = _MD_LINK_RE.sub(r"\1", s)
        s = _URL_RE.sub(" ", s)
        s = _INLINE_CODE_RE.sub(r"\1", s)
        s = _HEADING_RE.sub("", s)
        s = _BLOCKQUOTE_RE.sub("", s)
        s = _BULLET_RE.sub("", s)
        for _ in range(2):
            s = _BOLD_ITALIC_RE.sub(r"\2", s)
        s = s.replace("**", "").replace("__", "").replace("~~", "")

    # Keep VieNeu emotion cues like [cười], [thở dài], while removing emojis/noise
    s = _EMOJI_RE.sub(" ", s)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()
