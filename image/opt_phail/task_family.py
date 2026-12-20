"""The MolmoSpaces task family of a task text; stdlib only, so the router and the FLUX backend share it."""

import re
from typing import Any

# Task texts of MolmoSpaces' families (matched case-insensitively, trailing period dropped).
FAMILY_PATTERNS = {
    'close': r'close\b.*',
    'open': r'open\b.*',
    'next_to': r'pick up .+ and place it next to .+',
    'place_on': r'pick up .+ and place it on .+',
    'pick': r'pick up (?!.* and place it ).+',
}


def task_family(task: Any) -> str | None:
    """The MolmoSpaces task family of a task text, None when it matches none."""
    text = task.decode() if isinstance(task, bytes) else task
    if not isinstance(text, str):
        return None
    text = text.strip().rstrip('.').strip().lower()
    return next((name for name, pattern in FAMILY_PATTERNS.items() if re.fullmatch(pattern, text)), None)
