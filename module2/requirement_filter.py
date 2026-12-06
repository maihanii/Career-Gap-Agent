import re

ACADEMIC_REQUIREMENT_PATTERNS = [
    re.compile(r"\bacademic research\b", re.IGNORECASE),
    re.compile(r"\bscholarly research\b", re.IGNORECASE),
    re.compile(r"\bscholarly\b", re.IGNORECASE),

    re.compile(
        r"\b(scientific|academic)\s+publications?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(scientific|academic)\s+papers?\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bdissertations?\b", re.IGNORECASE),
    re.compile(r"\btheses\b|\bthesis\b", re.IGNORECASE),
    re.compile(r"\bpeer[- ]reviewed\b", re.IGNORECASE),
    re.compile(r"\bacademic journals?\b", re.IGNORECASE),

    re.compile(
        r"\bpublish(?:ing|ed)?\s+academic research\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bdisseminat(?:e|es|ed|ing|ion)\b.*"
        r"\bscientific community\b",
        re.IGNORECASE,
    ),

    re.compile(r"\bacademic researcher\b", re.IGNORECASE),
    re.compile(r"\bpostdoctoral researcher\b", re.IGNORECASE),
    re.compile(r"\bpost-doc(?:toral)? researcher\b", re.IGNORECASE),

    re.compile(r"\bacademic lecturer\b", re.IGNORECASE),
    re.compile(r"\bprofessor of\b", re.IGNORECASE),
    re.compile(r"\bacademic dean\b", re.IGNORECASE),


    re.compile(r"^perform scientific research$", re.IGNORECASE),
    re.compile(r"\bresearch funding\b", re.IGNORECASE),
    re.compile(r"\bevaluate research activities\b", re.IGNORECASE),
    re.compile(r"\bintegrity principles in research\b", re.IGNORECASE),
    re.compile(r"\bopen innovation in research\b", re.IGNORECASE),
    re.compile(r"\bresearch across disciplines\b", re.IGNORECASE),
    re.compile(r"\bresearch and professional environments\b", re.IGNORECASE),
    re.compile(r"\bimpact of science on policy\b", re.IGNORECASE),
    re.compile(r"\bresearchers and scientists\b", re.IGNORECASE),
    re.compile(r"\bopen publications\b", re.IGNORECASE),
    re.compile(r"\bgender dimension in research\b", re.IGNORECASE),
    re.compile(r"\bscientific and research activities\b", re.IGNORECASE),

    # The rest of ESCO's standard "researcher" block.
    re.compile(r"\bmanage research data\b", re.IGNORECASE),
    re.compile(r"\bfindable,? accessible,? interoperable\b", re.IGNORECASE),
    re.compile(r"\bdemonstrate disciplinary expertise\b", re.IGNORECASE),
    re.compile(r"\bpromote the transfer of knowledge\b", re.IGNORECASE),
    re.compile(r"\bcommunicate with a non-scientific audience\b", re.IGNORECASE),
]


def is_academic_research_requirement(text):
    if not isinstance(text, str):
        return False

    normalized = re.sub(r"\s+", " ", text.casefold()).strip()

    return any(
        pattern.search(normalized)
        for pattern in ACADEMIC_REQUIREMENT_PATTERNS
    )