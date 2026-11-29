"""Converts whatever the Gap module outputs into `ValidatedGap`.

Because Job Analyzer + Hidden Gap were merged, adjust `_pick` key names here if
your merged module uses different field names. Nothing else needs to change.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Union

from .schemas import LEVEL_ORDER, ValidatedGap

_INT_TO_LEVEL = {v: k for k, v in LEVEL_ORDER.items()}


def normalize_level(value: Any, default: str = "none") -> str:
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return _INT_TO_LEVEL[max(0, min(3, int(value)))]
    text = str(value).strip().lower()
    aliases = {"basic": "beginner", "junior": "beginner", "mid": "intermediate",
               "senior": "advanced", "expert": "advanced", "": default}
    text = aliases.get(text, text)
    return text if text in LEVEL_ORDER else default


def normalize_known_skills(known: Dict[str, Any] | None) -> Dict[str, str]:
    return {name: normalize_level(level, "beginner") for name, level in (known or {}).items()}


def _pick(raw: Dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in raw and raw[key] is not None:
            return raw[key]
    return default


def to_validated_gaps(raw_gaps: Iterable[Union[ValidatedGap, Dict[str, Any]]]) -> List[ValidatedGap]:
    gaps: List[ValidatedGap] = []
    for raw in raw_gaps:
        if isinstance(raw, ValidatedGap):
            gaps.append(raw)
            continue
        current = normalize_level(_pick(raw, "current_level", "user_level", "level"), "none")
        target = normalize_level(_pick(raw, "target_level", "required_level"), "intermediate")
        if LEVEL_ORDER[target] <= LEVEL_ORDER[current]:
            continue  # not a real gap
        severity = _pick(raw, "severity")
        if severity is None:
            severity = (LEVEL_ORDER[target] - LEVEL_ORDER[current]) / 3
        importance = str(_pick(raw, "importance", "requirement_type", default="required")).lower()
        importance = "preferred" if importance in ("preferred", "nice_to_have", "optional") else "required"
        gap_type = "weak" if str(_pick(raw, "gap_type", default="missing")).lower() in ("weak", "hidden") else "missing"
        evidence = _pick(raw, "evidence", default=[])
        gaps.append(ValidatedGap(
            skill=_pick(raw, "skill", "name", "skill_name"),
            current_level=current,
            target_level=target,
            severity=float(severity),
            importance=importance,
            confidence=float(_pick(raw, "confidence", default=1.0)),
            gap_type=gap_type,
            evidence=[evidence] if isinstance(evidence, str) else list(evidence),
        ))
    return gaps
