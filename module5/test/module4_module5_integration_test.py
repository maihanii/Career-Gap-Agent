from unittest.mock import patch

import networkx as nx

from module4.root_cause import collect_assessment_targets
from module4.schemas import (
    GapAnalysisResult,
    SkillGap,
    RootCauseHypothesis,
    HypothesisCandidate,
)
from module5.assessment_session import start_session
from module5.question_bank import QuestionBankData
from module5.schemas import Question


def test_module4_targets_are_passed_to_module5_assessment():
    graph = nx.DiGraph()
    graph.add_nodes_from(["python", "sql", "statistics", "ml"])

    analysis = GapAnalysisResult(
        skill_gaps=[
            SkillGap(skill="Python", concept_id="python"),
            SkillGap(skill="SQL", concept_id="sql"),
        ],
        skills_to_verify=["Statistics"],
        root_cause_hypotheses=[
            RootCauseHypothesis(
                gap_skill="Python",
                concept_id="python",
                candidates=[
                    HypothesisCandidate(
                        concept_id="statistics",
                        concept_name="Statistics",
                        depth=1,
                    ),
                    HypothesisCandidate(
                        concept_id="ml",
                        concept_name="Machine Learning",
                        depth=2,
                    ),
                ],
            )
        ],
    )

    bank = QuestionBankData(
        questions=[
            Question(
                question_id=f"{concept}_q1",
                concept_id=concept,
                text="Test question",
                options=["A", "B"],
                correct_index=0,
            )
            for concept in ["python", "statistics", "ml"]
        ]
    )

    with (
        patch("module4.root_cause.get_graph", return_value=graph),
        patch(
            "module4.root_cause.skill_key",
            return_value=("statistics", "statistics"),
        ),
    ):
        targets = collect_assessment_targets(analysis)

    session = start_session(
        targets,
        cv_id=99993,
        bank=bank,
    )

    assert targets == ["python", "sql", "statistics", "ml"]
    assert session.queue == ["python", "statistics", "ml"]
    assert session.cv_id == 99993