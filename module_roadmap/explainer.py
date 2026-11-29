"""Human-readable reasons. The plan itself never depends on the LLM."""
from __future__ import annotations

import json
from typing import Callable, List, Optional, Protocol

from .schemas import PlanNode, RoadmapItem


class Explainer(Protocol):
    def explain_item(self, node: PlanNode) -> str: ...
    def phase_title(self, order: int, items: List[RoadmapItem]) -> str: ...


class TemplateExplainer:
    """Deterministic explanations (no LLM). Safe default and fallback."""

    def explain_item(self, node: PlanNode) -> str:
        if node.is_prerequisite:
            needed = ", ".join(node.required_by) or "later skills"
            return f"Prerequisite for {needed}. Build this foundation first."
        gap = node.gap
        kind = ("Not demonstrated in your profile" if gap.gap_type == "missing"
                else "Used, but the assessment showed weak performance")
        text = (f"{kind}: you are at '{node.current_level}' and the target career "
                f"needs '{node.target_level}' ({gap.importance}).")
        if gap.evidence:
            text += f" Evidence: {gap.evidence[0]}"
        if node.required_by:
            text += f" It also unlocks: {', '.join(node.required_by)}."
        return text

    def phase_title(self, order: int, items: List[RoadmapItem]) -> str:
        label = "Foundations" if all(i.is_prerequisite for i in items) else "Core skills"
        names = ", ".join(i.skill for i in items[:3]) + ("..." if len(items) > 3 else "")
        return f"Phase {order} - {label}: {names}"


class LLMExplainer:
    """Optional: lets an LLM phrase the reason, using ONLY the facts we pass in.

    `llm_call(prompt) -> str` is any function you already have (LangChain, OpenAI...).
    Falls back to the template on any error or empty answer.
    """

    def __init__(self, llm_call: Callable[[str], str], fallback: Optional[Explainer] = None):
        self._llm = llm_call
        self._fallback = fallback or TemplateExplainer()

    def explain_item(self, node: PlanNode) -> str:
        facts = {
            "skill": node.skill,
            "is_prerequisite": node.is_prerequisite,
            "current_level": node.current_level,
            "target_level": node.target_level,
            "required_by": node.required_by,
            "gap_type": node.gap.gap_type if node.gap else None,
            "importance": node.gap.importance if node.gap else None,
            "evidence": node.gap.evidence if node.gap else [],
        }
        prompt = ("Write at most 2 short sentences explaining why this skill is in the "
                  "learner's roadmap. Use ONLY these facts. Do not invent facts or "
                  "mention courses.\n" + json.dumps(facts, ensure_ascii=False))
        try:
            text = (self._llm(prompt) or "").strip()
            return text or self._fallback.explain_item(node)
        except Exception:
            return self._fallback.explain_item(node)

    def phase_title(self, order: int, items: List[RoadmapItem]) -> str:
        return self._fallback.phase_title(order, items)
