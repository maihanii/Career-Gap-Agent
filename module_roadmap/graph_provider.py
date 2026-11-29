"""Knowledge Graph access (Team 2 / Member 4's data)."""
from __future__ import annotations

from typing import Dict, List, Protocol

from .schemas import PrerequisiteEdge
from .utils import normalize_skill


class KnowledgeGraphProvider(Protocol):
    def get_prerequisites(self, skill: str) -> List[PrerequisiteEdge]:
        """Direct prerequisites of `skill` (one hop)."""
        ...


class MockGraphProvider:
    """In-memory graph for development and tests."""

    def __init__(self, requires: Dict[str, List[str]]):
        self._requires = {normalize_skill(k): v for k, v in requires.items()}

    def get_prerequisites(self, skill: str) -> List[PrerequisiteEdge]:
        return [PrerequisiteEdge(skill=skill, prerequisite=p)
                for p in self._requires.get(normalize_skill(skill), [])]


class Neo4jGraphProvider:
    """Real provider. ASSUMED schema: (:Skill {name})-[:REQUIRES]->(:Skill {name}).

    If Member 4 uses other labels / relationship names, only edit QUERY below.
    """
    QUERY = """
    MATCH (s:Skill)-[:REQUIRES]->(p:Skill)
    WHERE toLower(s.name) = toLower($skill)
    RETURN s.name AS skill, p.name AS prerequisite
    """

    def __init__(self, uri: str, user: str, password: str, database: str | None = None):
        from neo4j import GraphDatabase  # imported lazily: optional dependency

        self._driver = GraphDatabase.driver(uri, auth=(user, password))
        self._database = database

    def get_prerequisites(self, skill: str) -> List[PrerequisiteEdge]:
        with self._driver.session(database=self._database) as session:
            rows = session.run(self.QUERY, skill=skill)
            return [PrerequisiteEdge(skill=r["skill"], prerequisite=r["prerequisite"]) for r in rows]

    def close(self) -> None:
        self._driver.close()
