"""Check fresh exposure, replay quotas and cursor stability on tiny pools."""

import collections
import dataclasses
import itertools

import numpy as np
import pytest

from examples.skycua import audit
from examples.skycua import compare
from examples.skycua import continuation
from examples.skycua import metrics
from examples.skycua import records
from examples.skycua import schedule


def _pool(stage: str, count: int) -> list[records.Record]:
    return [
        records.Record(
            image=f"{i:064x}",
            width=32,
            height=32,
            prompt=f"{stage} {i}",
            action=records.ACTIONS.index("wait"),
            point=None,
            end=None,
            box=None,
            key=-1,
            direction=-1,
            amount=-1,
            text=None,
            flags=(-1, -1, -1),
            handoff=0,
        )
        for i in range(count)
    ]


def test_curriculum_and_resume() -> None:
    """Keep the split order independent of dictionary order and padding."""
    sizes = (20, 30, 50, 100)
    phases = list(zip(records.STAGES, sizes, strict=True))
    train = {stage: _pool(stage, n) for stage, n in reversed(phases)}
    steps = schedule.build(train, 7, 42)
    assert audit.boundaries(steps) == {
        "grounding": 3,
        "action": 8,
        "handoff": 16,
        "collaboration": 32,
    }
    assert steps[5:] == schedule.build(train, 7, 42)[5:]
    assert steps != schedule.build(train, 7, 43)
    assert list(dict.fromkeys(step.stage for step in steps)) == list(
        records.STAGES
    )
    assert all(len(step.rows) == 7 for step in steps)
    for (stage, n), extra in zip(phases, [0, 4, 6, 12], strict=True):
        rows = [
            row
            for step in steps
            if step.stage == stage
            for row in step.rows[: step.valid]
        ]
        assert len(rows) == n + extra
        assert train[stage] == _pool(stage, n)
        assert collections.Counter(rows) >= collections.Counter(train[stage])
        positions = [i for i, row in enumerate(rows) if row not in train[stage]]
        assert len(positions) == extra
        assert all(b - a > 1 for a, b in itertools.pairwise(positions))
        if stage == "collaboration":
            labels = (rows[i].prompt.split()[0] for i in positions)
            assert collections.Counter(labels) == {
                "grounding": 2,
                "action": 4,
                "handoff": 6,
            }


def test_mixed_replay_preserves_multiplicity() -> None:
    """Drop orientation padding and preserve every actual rehearsal row."""
    stages = {"grounding": _pool("grounding", 3), "action": _pool("action", 40)}
    first = schedule.build(stages, 8, 401)
    mixed = continuation.shuffle(first, 8, 402)
    assert mixed == continuation.shuffle(first, 8, 402)
    prompts = [r.prompt for step in mixed for r in step.rows[: step.valid]]
    original = [r.prompt for step in first for r in step.rows[: step.valid]]
    assert len(prompts) == 48 and prompts != original
    assert collections.Counter(prompts) == collections.Counter(original)


def test_small_pool_and_validation_order() -> None:
    """Oversample a tiny prior pool while keeping validation unshuffled."""
    first, second = _pool("grounding", 1), _pool("action", 25)
    steps = schedule.build({"grounding": first, "action": second}, 8, 6)
    assert [s.valid for s in steps] == [1, 8, 8, 8, 4]
    assert sum(s.rows[: s.valid].count(first[0]) for s in steps[1:]) == 3
    valid = schedule.batches("action", second, 8)
    assert [r for s in valid for r in s.rows[: s.valid]] == second
    assert valid[-1].rows == [second[-1]] * 8
    assert not schedule.batches("action", [], 8)
    with pytest.raises(ValueError, match="size"):
        schedule.batches("action", second, 0)
    with pytest.raises(ValueError, match="Unknown"):
        schedule.build({"reasoning": first}, 8, 6)


def test_orientation_order_and_padding() -> None:
    """The portrait batch fills first even though a square row starts."""
    rows = _pool("action", 6)
    for i in (1, 2, 4):
        rows[i] = dataclasses.replace(rows[i], height=64)
    rows[3] = dataclasses.replace(rows[3], width=64)
    steps = schedule.batches("action", rows, 2)
    assert [s.portrait for s in steps] == [True, False, True, False]
    assert [s.valid for s in steps] == [2, 2, 1, 1]
    assert [s.rows for s in steps] == [
        [rows[1], rows[2]],
        [rows[0], rows[3]],
        [rows[4], rows[4]],
        [rows[5], rows[5]],
    ]


def test_checkpoint_groups() -> None:
    """Isolate Act tasks and prior plans from lookup rows and padding."""
    search, act = _pool("handoff", 2)
    rows = [
        dataclasses.replace(
            search, prompt="Find (desktop, landscape): Trash", action=0
        ),
        dataclasses.replace(
            act, prompt="Act (desktop, landscape): Empty Trash", has_plan=True
        ),
    ]
    masks = audit.slices(schedule.batches("handoff", rows, 3)[0])
    assert masks["all"].tolist() == [True, True, False]
    assert masks["op_click"].tolist() == [True, False, False]
    assert masks["lookup"].tolist() == [True, False, False]
    assert (
        masks["plan"].tolist() == masks["task"].tolist() == [False, True, False]
    )
    assert masks["op_wait"].tolist() == [False, True, False]
    assert "landscape" in masks and "portrait" not in masks


def test_control_preserves_inputs() -> None:
    """A repeated screenshot must never swap with a different query on it."""
    rows = _pool("grounding", 5)
    rows[1] = dataclasses.replace(rows[1], image=rows[0].image)
    rows += [dataclasses.replace(row, height=64) for row in rows[::2]]
    donors = audit.mismatch(rows)
    assert collections.Counter(donors) == collections.Counter(rows)
    assert all(
        a.image != b.image and a.height == b.height
        for a, b in zip(rows, donors, strict=True)
    )
    with pytest.raises(ValueError, match="dominant"):
        audit.mismatch(rows[:2])


def test_paired_grounding_counts() -> None:
    """Pair by screenshot across model batch orders and reject query drift."""
    a, b, c = _pool("grounding", 3)
    c = dataclasses.replace(c, image=a.image)
    current, native = metrics.Screens(), metrics.Screens()
    current.update([a, b], np.array([True, False]))
    current.update([c], np.array([True]))
    native.update([b, c, a], np.array([True, False, False]))
    assert current.result()["counts"] == [2, 1]
    result = compare.paired(current.result(), native.result())
    assert result["screens"] == 2
    assert result["delta"] == 1 / 3
    assert result["ci95"] == [-1.0, 1.0]
    with pytest.raises(ValueError, match="queries"):
        compare.paired(current.result(), dict(native.result(), queries="other"))
    with pytest.raises(ValueError, match="counts"):
        compare.paired(current.result(), dict(native.result(), hits=[3, 0]))
