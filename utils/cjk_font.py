"""Make ultralytics draw Chinese labels instead of tofu boxes.

ultralytics Annotator forces Arial.Unicode.ttf for non-ASCII names; that font
is usually missing on Windows, so it falls back to ImageFont.load_default()
which cannot render CJK. Place a system CJK font at the expected path.
"""

import shutil
from pathlib import Path

_CJK_CANDIDATES = (
    Path(r"C:\Windows\Fonts\msyh.ttc"),
    Path(r"C:\Windows\Fonts\msyhbd.ttc"),
    Path(r"C:\Windows\Fonts\simhei.ttf"),
    Path(r"C:\Windows\Fonts\Deng.ttf"),
    Path(r"C:\Windows\Fonts\simsun.ttc"),
    Path(r"C:\Windows\Fonts\msjh.ttc"),
)


def ensure_cjk_font() -> bool:
    """Copy a system CJK font to Ultralytics config as Arial.Unicode.ttf."""
    try:
        from ultralytics.utils import USER_CONFIG_DIR
    except Exception:
        return False

    src = next((p for p in _CJK_CANDIDATES if p.is_file()), None)
    if src is None:
        return False

    try:
        USER_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        dest = USER_CONFIG_DIR / "Arial.Unicode.ttf"
        if dest.is_file() and dest.stat().st_size == src.stat().st_size:
            return True
        shutil.copy2(src, dest)
        return True
    except Exception:
        return False
