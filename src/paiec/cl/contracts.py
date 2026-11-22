"""The interface between continual learners and the prequential protocol.

A learner is a predictor (same call as ``paiec.contracts.Predictor``) that also
starts from a warm-up and observes one benchmark at a time. What it receives is
set by its memory class (docs/cl.md, section 5.3):

* ``observe(task, history)`` gets ``task``: a data root that holds only the
  benchmark just scored;
* ``history`` (every benchmark seen so far) is given only to learners whose
  ``memory`` is ``"all"``; every other learner gets ``None``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Protocol

MEMORY_CLASSES = ("parameters", "memory", "replay", "all")


@dataclass(frozen=True)
class TaskData:
    """A data root that contains exactly ``benchmarks`` (see ``paiec.cl.dataview.subset_view``)."""

    benchmarks: tuple[str, ...]
    data_root: Path


class ContinualLearner(Protocol):
    """A predictor that learns from a stream of benchmarks."""

    memory: ClassVar[str]

    def start(self, warmup: TaskData) -> None:
        """Offline fit on the warm-up benchmarks, before the stream."""

    def __call__(self, subject: dict, item: dict, labeled: Sequence | None) -> float:
        """P(correct), exactly as a ``paiec`` predictor."""

    def observe(self, task: TaskData, history: TaskData | None) -> None:
        """Learn from the benchmark that was just scored."""

    def state(self) -> dict:
        """Numbers to log after each step; include ``state_floats`` (the size of what is kept)."""


__all__ = ["MEMORY_CLASSES", "ContinualLearner", "TaskData"]
