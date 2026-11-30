"""Drop skills the LLM returned that the CV text does not support."""

from module3.concept_resolver import concept_labels, label_pattern, skill_key
from module3.graph_store import get_graph


def is_skill_supported(skill: str, cv_text: str, graph=None) -> bool:
    if not isinstance(skill, str) or not skill.strip():
        return False

    cv_text = " ".join(cv_text.split()) 

    graph = graph if graph is not None else get_graph()
    labels = [skill]
    concept_id = skill_key(graph, skill)[1]

    if concept_id:
        labels += concept_labels(graph, concept_id)

    return any(label_pattern(label).search(cv_text) for label in labels)


def filter_unsupported_skills(skills, cv_text, graph=None):
    """Return (supported, dropped)."""
    graph = graph if graph is not None else get_graph()
    supported, dropped = [], []

    for skill in skills:
        (supported if is_skill_supported(skill, cv_text, graph) else dropped).append(skill)

    return supported, dropped