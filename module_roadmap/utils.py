from __future__ import annotations

import re


def normalize_skill(name: str) -> str:
    """Canonical key used for comparing skill names.

    Module 1 already unifies skill names; this is only a safety net so that
    'SQL ' and 'sql' are never treated as two different skills.
    """
    return re.sub(r"\s+", " ", name.strip().lower())
