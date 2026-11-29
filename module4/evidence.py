"""Measure how strongly the CV supports each skill.

A skill written only in the skills section is a claim. A skill that also
appears in a project, a course, or a job is backed by evidence.
"""

import re

import networkx as nx

from module3.concept_resolver import find_concepts_in_text, label_pattern, skill_key
from module4.schemas import EVIDENCE_RANK, EvidenceLevel, SkillEvidence

TRAINING_TITLE_PATTERN = re.compile(
    r"\b(course|training|track|bootcamp|trainee)\b",
    re.IGNORECASE,
)


def is_training_title(title) -> bool:
    return isinstance(title, str) and bool(TRAINING_TITLE_PATTERN.search(title))


def _strings(values) -> list[str]:
    if not isinstance(values, list):
        return []
    return [v for v in values if isinstance(v, str) and v.strip()]


def _join(*parts) -> str:
    texts = []
    for part in parts:
        if isinstance(part, str):
            texts.append(part)
        elif isinstance(part, list):
            texts.extend(_strings(part))
    return " ".join(texts)


class _EvidenceBook:
    def __init__(self, graph: nx.DiGraph):
        self.graph = graph
        self.items: dict[str, SkillEvidence] = {}

    def record(self, skill, level, source, key=None, concept_id=None):
        if key is None:
            key, concept_id = skill_key(self.graph, skill)

        if not key:
            return

        item = self.items.get(key)

        if item is None:
            item = SkillEvidence(skill=skill, key=key, concept_id=concept_id, level=level)
            self.items[key] = item
        elif EVIDENCE_RANK[level] > EVIDENCE_RANK[item.level]:
            item.level = level

        if source not in item.sources:
            item.sources.append(source)

    def record_text(self, text, level, source, free_skills):
        """Record graph concepts and known non-graph skills found in text."""

        for concept_id in find_concepts_in_text(self.graph, text):
            name = self.graph.nodes[concept_id]["concept"].name
            self.record(name, level, source, key=concept_id, concept_id=concept_id)

        for skill, key in free_skills:
            if label_pattern(skill).search(text):
                self.record(skill, level, source, key=key)


def build_skill_evidence(extracted_data: dict, graph: nx.DiGraph) -> dict[str, SkillEvidence]:
    """Return evidence for every skill in the CV, keyed by skill key."""

    book = _EvidenceBook(graph)

    for skill in _strings(extracted_data.get("skills")) + _strings(extracted_data.get("all_skills")):
        book.record(skill, EvidenceLevel.CLAIMED_ONLY, "Skills list")

    # Skills outside the graph can only be found in text by their own name.
    free_skills = [(i.skill, k) for k, i in book.items.items() if i.concept_id is None]

    for project in extracted_data.get("projects") or []:
        if not isinstance(project, dict):
            continue
        source = f"Project: {project.get('name') or 'unnamed'}"
        for tech in _strings(project.get("technologies")):
            book.record(tech, EvidenceLevel.USED_IN_PROJECT, source)
        book.record_text(
            _join(project.get("name"), project.get("description")),
            EvidenceLevel.USED_IN_PROJECT, source, free_skills,
        )

    for job in extracted_data.get("experience") or []:
        if not isinstance(job, dict):
            continue
        title = job.get("job_title")
        level = EvidenceLevel.TRAINED if is_training_title(title) else EvidenceLevel.USED_IN_EXPERIENCE
        book.record_text(
            _join(title, job.get("responsibilities")),
            level, f"Experience: {title or 'untitled'}", free_skills,
        )

    for course in extracted_data.get("courses_and_trainings") or []:
        if not isinstance(course, dict):
            continue
        source = f"Course: {course.get('name') or 'unnamed'}"
        for topic in _strings(course.get("topics")):
            book.record(topic, EvidenceLevel.TRAINED, source)
        book.record_text(_join(course.get("name")), EvidenceLevel.TRAINED, source, free_skills)

    for cert in extracted_data.get("certifications") or []:
        if not isinstance(cert, dict):
            continue
        book.record_text(
            _join(cert.get("name"), cert.get("topics")),
            EvidenceLevel.TRAINED, f"Certification: {cert.get('name') or 'unnamed'}", free_skills,
        )

    return book.items