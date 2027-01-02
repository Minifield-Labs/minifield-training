"""Seeded SkyCUA curriculum with proportional replay and fixed-size batches."""

import dataclasses
import random

from examples.skycua import records

REPLAY_PERCENT = 12


def _portrait(row: records.Record) -> bool:
    return row.width < row.height


@dataclasses.dataclass(frozen=True, slots=True)
class Step:
    """An update for one phase. Only the first valid rows carry weight."""

    stage: str
    rows: list[records.Record]
    valid: int

    @property
    def portrait(self) -> bool:
        """Select the resize dimensions shared by every row in the step."""
        return _portrait(self.rows[0])


def _require_size(size: int) -> None:
    if not isinstance(size, int) or isinstance(size, bool) or size < 1:
        raise ValueError("Batch size must be positive")


def batches(stage: str, rows: list[records.Record], size: int) -> list[Step]:
    """Emit full batches as they fill, then pad each orientation's tail."""
    _require_size(size)
    steps: list[Step] = []
    pending: dict[bool, list[records.Record]] = {}
    for row in rows:
        portrait = _portrait(row)
        group = pending.setdefault(portrait, [])
        group.append(row)
        if len(group) == size:
            steps.append(Step(stage, pending.pop(portrait), size))
    for group in pending.values():
        valid = len(group)
        group.extend([group[-1]] * (size - valid))
        steps.append(Step(stage, group, valid))
    return steps


def _replay(
    earlier: list[list[records.Record]], count: int, rng: random.Random
) -> list[records.Record]:
    total = sum(map(len, earlier))
    seen = 0
    selected: list[records.Record] = []
    for pool in earlier:
        seen += len(pool)
        quota = round(count * seen / total) - len(selected)
        cycles, remainder = divmod(quota, len(pool))
        selected.extend(pool * cycles)
        selected.extend(rng.sample(pool, remainder))
    rng.shuffle(selected)
    return selected


def build(
    train: dict[str, list[records.Record]], size: int, seed: int
) -> list[Step]:
    """Visit all fresh rows once with 12% extra rows from completed phases."""
    _require_size(size)
    if not isinstance(seed, int):
        raise ValueError("An integer shuffle seed is required")
    if train.keys() - set(records.STAGES):
        raise ValueError("Unknown SkyCUA stage")
    rng = random.Random(seed)
    earlier: list[list[records.Record]] = []
    steps: list[Step] = []
    for stage in records.STAGES:
        rows = train.get(stage, [])
        if not rows:
            continue
        fresh = rows.copy()
        rng.shuffle(fresh)
        replay = _replay(earlier, round(len(fresh) * REPLAY_PERCENT / 100), rng)
        mixed: list[records.Record] = []
        start = 0
        for i, row in enumerate(replay):
            stop = (2 * i + 1) * len(fresh) // (2 * len(replay))
            mixed.extend(fresh[start:stop])
            mixed.append(row)
            start = stop
        mixed.extend(fresh[start:])
        steps.extend(batches(stage, mixed, size))
        earlier.append(rows)
    return steps
