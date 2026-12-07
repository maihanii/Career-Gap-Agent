import re
import numpy as np
from module1.skill_normalizer import normalize_skill
from module2.schemas import CareerMatchResult
from module2.semantic_matcher import encode_texts, split_into_sentences
from module2.career_vector_store import get_career_field_embeddings

WEIGHTS = {
    "skills": 0.36,
    "projects": 0.26,
    "knowledge": 0.11,
    "experience": 0.09,
    "education": 0.06,
    "career_direction": 0.12,
}

REQUIRED_WEIGHT = 0.80
OPTIONAL_WEIGHT = 0.20

SEMANTIC_LOW = 0.45
SEMANTIC_HIGH = 0.75

SKILL_THRESHOLDS = {
    "skills": 0.72,
    "projects": 0.63,
    "knowledge": 0.65,
    "experience": 0.65,
}

GENERIC_SKILL_WEIGHT = 0.25
CAREER_DIRECTION_TOP_N = 3
MAX_SKILLS_FOR_SCORE = 20

GENERIC_SKILL_PHRASES = {
    "create solutions to problems",
    "use communication techniques",
    "work in teams",
    "work in textile manufacturing teams",
    "cooperate with colleagues",
    "communicate by telephone",
    "apply strategic thinking",
    "perform multiple tasks at the same time",
    "manage time",
    "solve problems",
    "speak different languages",
    "think abstractly",
    "mentor individuals",
    "manage personal professional development",
}

ACTIVITY_TITLE_PATTERN = re.compile(
    r"\b("
    r"volunteer|volunteering|"
    r"student activity|student member|"
    r"club member|team member|"
    r"participant|participation|"
    r"pr team|marketing team|"
    r"gdg|icpc"
    r")\b"
)

TRAINING_TITLE_PATTERN = re.compile(
    r"\b("
    r"course|training|track|"
    r"bootcamp|trainee"
    r")\b"
)


def get_value(item, key, default=None):
    if isinstance(item, dict):
        return item.get(key, default)

    return getattr(item, key, default)


def to_numpy(values):
    if values is None:
        return None

    if hasattr(values, "detach"):
        values = values.detach().float().cpu().numpy()

    result = np.asarray(values, dtype=np.float32)

    if not np.all(np.isfinite(result)):
        raise ValueError("Embeddings contain NaN or infinite values.")

    return result


def normalize_text(value):
    if not isinstance(value, str):
        return ""

    value = value.casefold().strip()

    value = re.sub(r"[_\-–—/\\]+", " ", value)
    value = re.sub(r"[^\w\s]", " ", value)

    return re.sub(r"\s+", " ", value).strip()


def normalize_skill_name(value):
    if not isinstance(value, str) or not value.strip():
        return ""

    normalized = normalize_skill(value.strip())

    return normalize_text(normalized or value)


def is_generic_skill(skill):
    raw_key = normalize_text(skill)
    skill_key = normalize_skill_name(skill)
    return (
        raw_key in GENERIC_SKILL_PHRASES
        or skill_key in GENERIC_SKILL_PHRASES
    )


def effective_skill_weight(skill, base_weight):
    if is_generic_skill(skill):
        return base_weight * GENERIC_SKILL_WEIGHT

    return base_weight


def clean_texts(values):
    result = []
    seen = set()

    for value in values:
        if not isinstance(value, str):
            continue

        value = re.sub(r"\s+", " ", value).strip()
        key = normalize_text(value)

        if value and key and key not in seen:
            result.append(value)
            seen.add(key)

    return result


MAX_PHRASE_WORDS = 12


def phrase_grams(texts):
    """Every run of 1..MAX_PHRASE_WORDS words in the normalized texts.

    A normalized phrase is inside a normalized text as whole words exactly
    when it is one of these runs, so matching becomes a set lookup.
    """

    grams = set()

    for text in texts:
        words = normalize_text(text).split()

        for start in range(len(words)):
            for end in range(start + 1, min(start + MAX_PHRASE_WORDS, len(words)) + 1):
                grams.add(" ".join(words[start:end]))

    return grams


def contains_phrase(text, phrase):
    text = normalize_text(text)
    phrase = normalize_text(phrase)

    if not text or not phrase:
        return False

    return bool(
        re.search(
            rf"(?<!\w){re.escape(phrase)}(?!\w)",
            text,
        )
    )


def get_skill_name_and_weight(skill):
    if isinstance(skill, str):
        return skill.strip(), 1

    name = get_value(skill, "name", "")
    weight = get_value(skill, "weight", 1)

    if not isinstance(name, str):
        return "", 1

    try:
        weight = max(1, min(5, int(weight)))
    except (TypeError, ValueError):
        weight = 1

    return name.strip(), weight


def get_project_text(project):
    parts = [
        get_value(project, "name", ""),
        get_value(project, "description", ""),
    ]

    technologies = get_value(project, "technologies", []) or []

    if isinstance(technologies, str):
        parts.append(technologies)

    elif isinstance(technologies, (list, tuple, set)):
        parts.extend(technologies)

    return " ".join(
        value.strip()
        for value in parts
        if isinstance(value, str) and value.strip()
    )


def get_education_text(item):
    return " ".join(
        value.strip()
        for value in (
            get_value(item, "degree", ""),
            get_value(item, "field_of_study", ""),
        )
        if isinstance(value, str) and value.strip()
    )


def get_experience_text(item):
    parts = [
        get_value(item, "job_title", ""),
        get_value(item, "responsibilities", []),
    ]

    texts = []

    for part in parts:
        if isinstance(part, str):
            texts.append(part)

        elif isinstance(part, (list, tuple)):
            texts.extend(
                value
                for value in part
                if isinstance(value, str)
            )

    return " ".join(texts)


def is_training_experience(item):
    title = normalize_text(
        get_value(item, "job_title", "")
    )

    # Internships are kept as experience.
    # Only clearly training-related titles are moved to knowledge.
    return bool(TRAINING_TITLE_PATTERN.search(title))


def get_course_text(item):
    parts = [
        get_value(item, "name", ""),
        get_value(item, "provider", ""),
    ]

    topics = get_value(item, "topics", []) or []

    if isinstance(topics, str):
        parts.append(topics)
    elif isinstance(topics, (list, tuple)):
        parts.extend(topics)

    texts = [
        value.strip()
        for value in parts
        if isinstance(value, str) and value.strip()
    ]

    return ". ".join(texts)


def get_certification_text(item):
    return " ".join(
        value.strip()
        for value in (
            get_value(item, "name", ""),
            get_value(item, "issuer", ""),
        )
        if isinstance(value, str) and value.strip()
    )


def prepare_user_embeddings(user):
    skills = clean_texts(
        get_value(user, "skills", []) or []
    )

    projects = clean_texts([
        get_project_text(item)
        for item in (
            get_value(user, "projects", []) or []
        )
    ])

    education = clean_texts([
        get_education_text(item)
        for item in (
            get_value(user, "education", []) or []
        )
    ])

    experience = []
    training = []

    for item in (
        get_value(user, "experience", []) or []
    ):
        text = get_experience_text(item)

        if not text.strip():
            continue

        title = normalize_text(
            get_value(item, "job_title", "")
        )

        # Activities remain separate from professional experience and training.
        if ACTIVITY_TITLE_PATTERN.search(title):
            continue

        if is_training_experience(item):
            training.append(text)
        else:
            experience.append(text)

    courses = clean_texts([
        get_course_text(item)
        for item in (
            get_value(user, "courses_and_trainings", []) or []
        )
    ])

    certifications = clean_texts([
        get_certification_text(item)
        for item in (
            get_value(user, "certifications", []) or []
        )
    ])

    professional_summary = get_value(
        user,
        "professional_summary",
        "",
    )

    sections = {
        "skills": skills,
        "projects": projects,
        "knowledge": clean_texts(
            training + courses + certifications
        ),
        "experience": clean_texts(experience),
        "education": education,
        "career_direction": clean_texts([
            professional_summary
        ]),
    }

    expanded = {}

    for section, texts in sections.items():
        if section == "skills":
            expanded[section] = texts
        else:
            expanded[section] = clean_texts([
                sentence
                for text in texts
                for sentence in split_into_sentences(text)
            ])

    all_texts = [
        text
        for texts in expanded.values()
        for text in texts
    ]

    all_vectors = (
        to_numpy(encode_texts(all_texts))
        if all_texts
        else None
    )

    if all_vectors is not None:
        if all_vectors.ndim != 2:
            raise ValueError(
                "User embeddings must be two-dimensional."
            )

        if len(all_vectors) != len(all_texts):
            raise ValueError(
                "User texts and embeddings are not aligned."
            )

    vectors = {}
    position = 0

    for section, texts in expanded.items():
        count = len(texts)

        vectors[section] = (
            all_vectors[position:position + count]
            if count and all_vectors is not None
            else None
        )

        position += count

    return {
        "texts": expanded,
        "vectors": vectors,
    }


def cosine_matrix(left, right):
    left = to_numpy(left)
    right = to_numpy(right)

    if left is None or right is None:
        return None

    if left.size == 0 or right.size == 0:
        return None

    if left.ndim != 2 or right.ndim != 2:
        raise ValueError(
            "Embeddings must be two-dimensional."
        )

    if left.shape[1] != right.shape[1]:
        raise ValueError(
            "Embedding dimensions do not match."
        )

    left_norms = np.linalg.norm(
        left,
        axis=1,
        keepdims=True,
    )

    right_norms = np.linalg.norm(
        right,
        axis=1,
        keepdims=True,
    )

    left_normalized = np.divide(
        left,
        left_norms,
        out=np.zeros_like(left),
        where=left_norms > 0,
    )

    right_normalized = np.divide(
        right,
        right_norms,
        out=np.zeros_like(right),
        where=right_norms > 0,
    )

    similarities = (
        left_normalized @ right_normalized.T
    )

    return np.clip(
        similarities,
        -1.0,
        1.0,
    )


def soft_similarity(similarity):
    return float(
        np.clip(
            (similarity - SEMANTIC_LOW)
            / (SEMANTIC_HIGH - SEMANTIC_LOW),
            0.0,
            1.0,
        )
    )


def get_aligned_career_vectors(career_index, category):
    documents, vectors = get_career_field_embeddings(
        career_index,
        category,
    )

    documents = list(documents or [])

    if not documents:
        return [], None

    vectors = to_numpy(vectors)

    if vectors is None or vectors.ndim != 2:
        raise ValueError(
            f"Invalid embeddings for category: {category}"
        )

    if len(documents) != len(vectors):
        raise ValueError(
            f"Documents and embeddings do not match: {category}"
        )

    return documents, vectors


def build_skill_evidence(user_embeddings):
    texts = []
    vectors = []
    thresholds = []

    for section, threshold in SKILL_THRESHOLDS.items():
        section_texts = (
            user_embeddings["texts"].get(section) or []
        )

        section_vectors = (
            user_embeddings["vectors"].get(section)
        )

        if (
            section_vectors is None
            or not section_texts
        ):
            continue

        section_vectors = to_numpy(section_vectors)

        if (
            section_vectors.ndim != 2
            or len(section_vectors) != len(section_texts)
        ):
            raise ValueError(
                f"Invalid user evidence alignment: {section}"
            )

        texts.extend(section_texts)
        vectors.append(section_vectors)

        thresholds.extend(
            [threshold] * len(section_texts)
        )

    if not vectors:
        return [], None, None

    return (
        texts,
        np.vstack(vectors),
        np.asarray(
            thresholds,
            dtype=np.float32,
        ),
    )


def match_skill_group(
    career_skills,
    career_vectors,
    evidence_texts,
    evidence_vectors,
    evidence_thresholds,
    exact_skill_keys,
):
    if not career_skills:
        return None, [], []

    weighted_skills = [
        (skill, effective_skill_weight(skill, weight))
        for skill, weight in career_skills
    ]

    total_weight = sum(
        weight
        for _, weight in weighted_skills
    )

    matched = []
    missing = []
    earned_weight = 0.0

    # Calculate semantic similarities only when possible.
    similarities = None

    if (
        evidence_texts
        and evidence_vectors is not None
        and career_vectors is not None
    ):
        similarities = cosine_matrix(
            career_vectors,
            evidence_vectors,
        )

    for row_index, ((skill, _), (_, eff_weight)) in enumerate(
        zip(career_skills, weighted_skills)
    ):
        normalized_skill = normalize_skill_name(skill)

        # Exact matching must work even without embeddings.
        if normalized_skill and normalized_skill in exact_skill_keys:
            matched.append(skill)
            earned_weight += eff_weight
            continue

        # No semantic evidence available.
        if similarities is None:
            missing.append(skill)
            continue

        row = similarities[row_index]

        passing = (
            row >= evidence_thresholds
        )

        if not passing.any():
            missing.append(skill)
            continue

        masked = np.where(
            passing,
            row,
            -1.0,
        )

        best_index = int(masked.argmax())

        best_similarity = float(
            masked[best_index]
        )

        semantic_score = soft_similarity(
            best_similarity
        )

        matched.append(skill)

        earned_weight += (
            eff_weight * semantic_score
        )

    average_weight = total_weight / len(weighted_skills)
    max_weight = MAX_SKILLS_FOR_SCORE * average_weight
    denominator = min(total_weight, max_weight)

    score = earned_weight / denominator

    return float(np.clip(score, 0.0, 1.0)), matched, missing


def get_skill_score(
    user_embeddings,
    career,
    career_index,
):
    required_docs, required_vectors = (
        get_aligned_career_vectors(
            career_index,
            "required_skill",
        )
    )

    optional_docs, optional_vectors = (
        get_aligned_career_vectors(
            career_index,
            "optional_skill",
        )
    )

    if not required_docs and not optional_docs:
        return None, [], [], [], []

    (
        evidence_texts,
        evidence_vectors,
        evidence_thresholds,
    ) = build_skill_evidence(user_embeddings)

    required_weights = {}

    for item in (
        get_value(career, "required_skills", []) or []
    ):
        name, weight = get_skill_name_and_weight(item)

        normalized = normalize_skill_name(name)

        if normalized:
            required_weights[normalized] = (
                required_weights.get(normalized, 0)
                + weight
            )

    required_skills = [
        (
            skill,
            required_weights.get(
                normalize_skill_name(skill),
                1,
            ),
        )
        for skill in required_docs
    ]

    optional_skills = [
        (skill, 1)
        for skill in optional_docs
    ]

    exact_skill_keys = {
        normalize_skill_name(skill)
        for skill in (
            user_embeddings["texts"].get("skills") or []
        )
    }

    exact_skill_keys.discard("")

    required_score, matched_required, missing_required = (
        match_skill_group(
            required_skills,
            required_vectors,
            evidence_texts,
            evidence_vectors,
            evidence_thresholds,
            exact_skill_keys,
        )
    )

    optional_score, matched_optional, missing_optional = (
        match_skill_group(
            optional_skills,
            optional_vectors,
            evidence_texts,
            evidence_vectors,
            evidence_thresholds,
            exact_skill_keys,
        )
    )

    if required_score is None:
        score = optional_score

    elif optional_score is None:
        score = required_score

    else:
        score = (
            required_score * REQUIRED_WEIGHT
            + optional_score * OPTIONAL_WEIGHT
        )

    return (
        score,
        matched_required,
        missing_required,
        matched_optional,
        missing_optional,
    )


def score_keywords(
    category,
    user_texts,
    user_vectors,
    career_index,
):
    keywords, keyword_vectors = (
        get_aligned_career_vectors(
            career_index,
            category,
        )
    )

    if not keywords:
        return None

    if not user_texts:
        return 0.0

    similarities = None

    if user_vectors is not None:
        similarities = cosine_matrix(
            keyword_vectors,
            user_vectors,
        )

    scores = []
    grams = phrase_grams(user_texts)

    for index, keyword in enumerate(keywords):
        short = esco_short_name(keyword)

        if normalize_text(keyword) in grams or (
            short and normalize_text(short) in grams
        ):
            scores.append(1.0)
            continue

        if similarities is None:
            scores.append(0.0)
            continue

        best_similarity = float(
            np.max(similarities[index])
        )

        scores.append(soft_similarity(best_similarity))

    if category == "career_direction_keyword":
        scores = sorted(
            scores,
            reverse=True,
        )[:CAREER_DIRECTION_TOP_N]

    return float(
        np.clip(
            np.mean(scores),
            0.0,
            1.0,
        )
    )


ROLE_NOUN = re.compile(
    r"\b(scientists?|analysts?|engineers?|developers?|designers?|"
    r"managers?|specialists?|consultants?|architects?|administrators?)\b"
)


def title_in_summary(title, summary_texts):
    """True when the CV summary names this career.

    If the summary states a role ('Aspiring Data Scientist'), only that
    exact title counts. If it states no role, an activity is enough
    ('data analysis' counts for 'data analyst')."""

    words = [
        word
        for word in re.findall(r"[a-z]+", (title or "").lower())
        if word not in {"and", "the", "for", "of", "in", "to", "a", "an", "or"}
    ]
    summary = " ".join(re.findall(r"[a-z]+", " ".join(summary_texts or []).lower()))

    if not words or not summary:
        return False

    if ROLE_NOUN.search(summary):
        return bool(
            re.search(r"\b" + r"\s+".join(words) + r"s?\b", summary)
        )

    return all(
        re.search(r"\b" + (re.escape(word) + r"\b" if len(word) <= 3 else re.escape(word[:5])), summary)
        for word in words
    )


def esco_short_name(keyword):
    """'Python (computer programming)' -> 'Python'.

    Returns None for short results: 'ML (computer programming)' is a
    language and must not match a CV's 'ML' (machine learning).
    """

    short = re.sub(r"\s*\([^)]*\)", "", keyword or "").strip()

    if short == keyword or len(short) < 3:
        return None

    return short


def combine_sections(user_embeddings, sections):
    """Texts and vectors of several user sections, kept aligned."""

    texts, vectors = [], []
    all_have_vectors = True

    for section in sections:
        section_texts = user_embeddings["texts"].get(section) or []
        section_vectors = user_embeddings["vectors"].get(section)

        if not section_texts:
            continue

        texts.extend(section_texts)

        if section_vectors is None:
            all_have_vectors = False
        else:
            vectors.append(to_numpy(section_vectors))

    if not vectors or not all_have_vectors:
        return texts, None

    return texts, np.vstack(vectors)


def get_category_score(
    user_embeddings,
    career_index,
    category,
    section,
):
    return score_keywords(
        category,
        user_embeddings["texts"].get(section) or [],
        user_embeddings["vectors"].get(section),
        career_index,
    )


CATEGORY_LABELS = {
    "skills": "skills",
    "projects": "projects",
    "knowledge": "training",
    "experience": "work experience",
    "education": "education",
    "career_direction": "career goals",
}

STRONG_SCORE = 0.5
WEAK_SCORE = 0.35

FIT_LEVELS = [
    (65, "Strong fit"),
    (50, "Good fit"),
    (30, "Partial fit"),
    (0, "Weak fit"),
]


def get_fit_label(match_percentage):
    for minimum, label in FIT_LEVELS:
        if match_percentage >= minimum:
            return label

    return FIT_LEVELS[-1][1]


def build_explanation(
    title,
    match_percentage,
    scores,
    matched_required,
    missing_required,
    has_experience,
):
    """Build a short, readable reason for why a career was recommended."""

    active = {
        name: score
        for name, score in scores.items()
        if score is not None
    }

    ranked = sorted(active.items(), key=lambda item: item[1], reverse=True)

    strong = [
        CATEGORY_LABELS[name]
        for name, score in ranked
        if score >= STRONG_SCORE
    ][:2]

    weak = [
        CATEGORY_LABELS[name]
        for name, score in reversed(ranked)
        if score < WEAK_SCORE
    ][:2]

    parts = [f"{get_fit_label(match_percentage)} for {title}."]

    if strong:
        parts.append(f"Strongest areas: {' and '.join(strong)}.")

    total_required = len(matched_required) + len(missing_required)

    if total_required:
        sentence = (
            f"You match {len(matched_required)} of "
            f"{total_required} required skills"
        )

        if matched_required:
            sentence += ", such as " + ", ".join(matched_required[:3])

        parts.append(sentence + ".")

    gaps = [
        skill
        for skill in missing_required
        if not is_generic_skill(skill)
    ][:3]

    if gaps:
        parts.append("Main skills to learn: " + ", ".join(gaps) + ".")

    if weak:
        parts.append(f"Weaker areas: {' and '.join(weak)}.")

    if not has_experience:
        parts.append(
            "No work experience was found in the CV, "
            "so experience was not scored."
        )

    return " ".join(parts)


def calculate_match(
    user,
    career,
    career_index,
    user_embeddings=None,
):
    if user_embeddings is None:
        user_embeddings = prepare_user_embeddings(user)

    (
        skills_score,
        matched_required,
        missing_required,
        matched_optional,
        missing_optional,
    ) = get_skill_score(
        user_embeddings,
        career,
        career_index,
    )

    projects_score = get_category_score(
        user_embeddings,
        career_index,
        "project_keyword",
        "projects",
    )

    knowledge_texts, knowledge_vectors = combine_sections(
        user_embeddings, ("knowledge", "skills")
    )
    knowledge_score = score_keywords(
        "required_knowledge",
        knowledge_texts,
        knowledge_vectors,
        career_index,
    )

    experience_score = get_category_score(
        user_embeddings,
        career_index,
        "experience_keyword",
        "experience",
    )

    has_experience = bool(user_embeddings["texts"].get("experience"))

    if not has_experience:
        experience_score = None

    education_score = get_category_score(
        user_embeddings,
        career_index,
        "education_field",
        "education",
    )

    career_direction_score = get_category_score(
        user_embeddings,
        career_index,
        "career_direction_keyword",
        "career_direction",
    )

    # The career the person names in their own summary is their goal.
    if title_in_summary(
        get_value(career, "title", ""),
        user_embeddings["texts"].get("career_direction"),
    ):
        career_direction_score = 1.0

    scores = {
        "skills": skills_score,
        "projects": projects_score,
        "knowledge": knowledge_score,
        "experience": experience_score,
        "education": education_score,
        "career_direction": career_direction_score,
    }

    # Exclude unavailable categories.
    active_categories = {
        name: score
        for name, score in scores.items()
        if score is not None
    }

    if not active_categories:
        match_percentage = 0.0

    else:
        active_weight = sum(
            WEIGHTS[name]
            for name in active_categories
        )

        match_percentage = (
            sum(
                WEIGHTS[name] * score
                for name, score in active_categories.items()
            )
            / active_weight
            * 100
        )

    explanation = build_explanation(
        get_value(career, "title", ""),
        match_percentage,
        scores,
        matched_required,
        missing_required,
        has_experience,
    )

    def as_percent(value):
        if value is None:
            return None

        return round(
            float(value) * 100,
            2,
        )

    return CareerMatchResult(
        career_id=get_value(career, "career_id"),
        title=get_value(career, "title", ""),
        match_percentage=round(
            match_percentage,
            2,
        ),
        matched_required_skills=matched_required,
        missing_required_skills=missing_required,
        matched_optional_skills=matched_optional,
        missing_optional_skills=missing_optional,
        skills_score=as_percent(skills_score),
        knowledge_score=as_percent(knowledge_score),
        projects_score=as_percent(projects_score),
        education_score=as_percent(education_score),
        experience_score=as_percent(experience_score),
        career_direction_score=as_percent(
            career_direction_score
        ),
        explanation=explanation,
    )