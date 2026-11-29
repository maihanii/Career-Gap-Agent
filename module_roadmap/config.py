"""Tunable constants. Change them here, not inside the logic."""
from __future__ import annotations

# Priority weights (sum to 1.0)
W_SEVERITY = 0.40      # how bad the gap is
W_IMPORTANCE = 0.25    # required vs preferred in the job
W_CONFIDENCE = 0.10    # how sure the assessment is about the gap
W_FANOUT = 0.25        # how many other skills depend on this one

IMPORTANCE_SCORE = {"required": 1.0, "preferred": 0.5}

MIN_CONFIDENCE = 0.5            # gaps below this are not "validated" -> skipped
PREREQ_TARGET_LEVEL = "beginner"  # level we aim for in auto-added prerequisites
HOURS_PER_LEVEL_STEP = 15.0     # fallback estimate when no resource has hours
MAX_RESOURCES_PER_SKILL = 3
RAG_TOP_K = 8                   # how many candidates we ask the RAG for

DEFAULT_HOURS_PER_WEEK = 8.0
DEFAULT_WEEKS_PER_PHASE = 2
