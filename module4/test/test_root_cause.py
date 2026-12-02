from unittest.mock import patch

import networkx as nx

from module4.root_cause import collect_assessment_targets
from module4.schemas import (
    GapAnalysisResult,
    SkillGap,
    RootCauseHypothesis,
    HypothesisCandidate,
)


def test_collect_assessment_targets_priority_and_duplicates():
    graph = nx.DiGraph()
    graph.add_nodes_from(["python", "sql", "statistics", "ml"])

    result = GapAnalysisResult(
        skill_gaps=[
            SkillGap(
                skill="Python",
                concept_id="python",
            ),
            SkillGap(
                skill="SQL",
                concept_id="sql",
            ),
        ],
        skills_to_verify=["Statistics"],
        root_cause_hypotheses=[
            RootCauseHypothesis(
                gap_skill="Python",
                concept_id="python",
                gap_kind="missing",
                candidates=[
                    HypothesisCandidate(
                        concept_id="statistics",
                        concept_name="Statistics",
                        depth=1,
                        path_names=["Python", "Statistics"],
                        in_cv=False,
                    ),
                    HypothesisCandidate(
                        concept_id="ml",
                        concept_name="Machine Learning",
                        depth=2,
                        path_names=["Python", "Statistics", "Machine Learning"],
                        in_cv=False,
                    ),
                ],
            )
        ],
    )

    with patch(
        "module4.root_cause.get_graph",
        return_value=graph,
    ), patch(
        "module4.root_cause.skill_key",
        return_value=("statistics", "statistics"),
    ):
        targets = collect_assessment_targets(result)

    assert targets == [
        "python",
        "sql",
        "statistics",
        "ml",
    ]