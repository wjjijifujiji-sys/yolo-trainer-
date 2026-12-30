"""Render terminal colors and plain application messages as safe Qt rich text."""

import html
import re

# Use lighter ANSI foregrounds to keep regular colors legible on the dark UI.
PALETTE = (
    "#475569", "#f87171", "#4ade80", "#facc15", "#60a5fa", "#c084fc", "#22d3ee", "#d1d5db",
    "#94a3b8", "#fca5a5", "#86efac", "#fde047", "#93c5fd", "#e9d5ff", "#67e8f9", "#ffffff",
)
CSI = re.compile(r"\x1b\[([0-9;?]*)([ -/]*[@-~])")
LEVELS = [
    (re.compile(r"\b(?:\w*error|exception|failed|failure|fatal|traceback|crashed)\b|错误|失败|异常|无效|不存在", re.I), 1),
    (re.compile(r"\b(?:\w*warning|warn|skipped|stopped|missing|no validation)\b|警告|跳过|停止|未找到|未选择|缺少", re.I), 3),
    (re.compile(r"\b(?:success(?:ful(?:ly)?)?|done|completed|finished|saved|loaded|valid|ready)\b|完成|成功|有效|已保存|就绪", re.I), 2),
    (re.compile(r"\b(?:info|starting|started|loading|scanning|generating|epoch|training)\b|开始|正在|扫描|加载", re.I), 4),
]


def _indexed(index):
    if index < 16:
        return PALETTE[index]
    if index >= 232:
        return "#" + f"{8 + (index - 232) * 10:02x}" * 3
    levels = (0, 95, 135, 175, 215, 255)
    return "#" + "".join(f"{levels[(index - 16) // step % 6]:02x}" for step in (36, 6, 1))


def _apply_sgr(style, params):
    try:
        codes = iter(int(p or 0) for p in params.split(";"))
        for code in codes:
            if code == 0:
                style.clear()
            elif code in (1, 22):
                style["font-weight"] = "bold" if code == 1 else "normal"
            elif code in (4, 24):
                style["text-decoration"] = "underline" if code == 4 else "none"
            elif code in (39, 49):
                style.pop("color" if code == 39 else "background-color", None)
            elif code in (38, 48):
                prop = "color" if code == 38 else "background-color"
                mode = next(codes)
                if mode == 5:
                    index = next(codes)
                    if 0 <= index < 256:
                        style[prop] = _indexed(index)
                elif mode == 2:
                    rgb = [next(codes) for _ in range(3)]
                    if all(0 <= n <= 255 for n in rgb):
                        style[prop] = "#%02x%02x%02x" % tuple(rgb)
            elif code // 10 in (3, 4, 9, 10) and code % 10 < 8:
                prop = "color" if code // 10 in (3, 9) else "background-color"
                style[prop] = PALETTE[code % 10 + (8 if code >= 90 else 0)]
    except (ValueError, StopIteration):
        return  # Ignore malformed or incomplete escape sequences.


def log_html(message):
    """Keep formatting within one message, including multi-line tracebacks."""
    style = {}
    lines = []
    for line in message.replace("\r\n", "\n").split("\n"):
        plain = CSI.sub("", line)
        fallback = "#9ca3af"
        if not style and not re.search(r"\x1b\[[\d;]*m", line):
            fallback = next((PALETTE[i] for pattern, i in LEVELS if pattern.search(plain)), fallback)
        chunks = []

        def add(text):
            if text:
                css = ";".join(f"{k}:{v}" for k, v in {"color": fallback, **style}.items())
                chunks.append(f'<span style="{css}">{html.escape(text)}</span>')

        start = 0
        for match in CSI.finditer(line):
            add(line[start:match.start()])
            if match[2] == "m":
                _apply_sgr(style, match[1])
            start = match.end()
        add(line[start:])
        lines.append("".join(chunks))
    return '<span style="white-space:pre-wrap">' + "<br/>".join(lines) + "</span>"
