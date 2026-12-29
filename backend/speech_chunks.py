"""Split reply text into sentence chunks so speech can start early."""
import re

def split_sentences(text: str, min_len: int = 40) -> list[str]:
    out: list[str] = []
    buf = ""
    for part in re.split(r"(?<=[.!?\u0964])\s+", text.strip()):
        buf = f"{buf} {part}".strip()
        if len(buf) >= min_len:
            out.append(buf)
            buf = ""
    if buf:
        out.append(buf)
    return out
