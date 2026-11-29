"""Groups ordered items into time-boxed phases."""
from __future__ import annotations

import math
from typing import Callable, List, Tuple

from .schemas import Phase, RoadmapItem, UserConstraints


def schedule(items: List[RoadmapItem], constraints: UserConstraints,
             title_fn: Callable[[int, List[RoadmapItem]], str]) -> Tuple[List[Phase], float, int]:
    hpw = constraints.hours_per_week
    capacity = hpw * constraints.weeks_per_phase

    groups: List[List[RoadmapItem]] = []
    current: List[RoadmapItem] = []
    current_hours = 0.0
    for item in items:
        current.append(item)
        current_hours += item.est_hours
        if current_hours >= capacity:  # phase is "full": close it (may slightly exceed)
            groups.append(current)
            current, current_hours = [], 0.0
    if current:
        groups.append(current)

    phases: List[Phase] = []
    cumulative = 0.0
    for order, group in enumerate(groups, start=1):
        hours = round(sum(i.est_hours for i in group), 1)
        start_week = int(round(cumulative, 6) // hpw) + 1
        cumulative += hours
        end_week = max(start_week, math.ceil(round(cumulative / hpw, 6)))
        phases.append(Phase(
            order=order,
            title=title_fn(order, group),
            items=group,
            est_hours=hours,
            start_week=start_week,
            end_week=end_week,
            checkpoint="Reassess " + ", ".join(i.skill for i in group)
                       + " - pass at the target levels to finish this phase.",
        ))
    total_weeks = phases[-1].end_week if phases else 0
    return phases, round(cumulative, 1), total_weeks
