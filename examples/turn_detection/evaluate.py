"""Sequence-level comparisons and replayable logits for the same sessions."""

from collections.abc import Mapping, Sequence
import dataclasses
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from examples.turn_detection import train_data
from examples.turn_detection import train_model
from minifield_training.artifacts import files
from minifield_training.batching import dense
from minifield_training.core import json_io
from minifield_training.kernels import types

type Forward = train_model.Forward
OPEN_STATES = (1, 3, 5, 6)


def report(output: Path, values: Mapping[str, object]) -> None:
    """Write the same canonical training event to the console and run log."""
    line = json_io.canonical(values)
    print(line, flush=True)
    with (output / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def summary(name: str, metrics: Mapping[str, float]) -> dict[str, object]:
    """Select macro F1 and accuracy for each available reference."""
    event: dict[str, object] = {"evaluation": name}
    for key, value in metrics.items():
        if key.endswith(("/macro_f1", "/accuracy")):
            event[key] = value
    return event


def compare(
    reference: NDArray[np.int32],
    prediction: NDArray[np.int32],
    playing: NDArray[np.bool_],
    starts: NDArray[np.bool_],
) -> dict[str, float]:
    """Score supported classes and exact raw event starts within sessions."""
    valid = reference >= 0
    count = int(valid.sum())
    if not count:
        return {}
    matrix = np.bincount(
        reference[valid] * 8 + prediction[valid], minlength=64
    ).reshape(8, 8)
    metrics = {
        "steps": float(count),
        "accuracy": float(matrix.trace() / count),
        "false_end_steps": float(matrix[:7, 7].sum()),
        "premature_end_steps": float(matrix[OPEN_STATES, 7].sum()),
        "ack_as_interrupt": float(
            np.count_nonzero(playing & (reference == 4) & (prediction == 3))
        ),
    }
    supported = []
    for index, name in enumerate(train_model.STATES):
        actual = int(matrix[index].sum())
        chosen = int(matrix[:, index].sum())
        tp = int(matrix[index, index])
        f1 = 2 * tp / max(1, actual + chosen)
        if actual:
            supported.append(f1)
        metrics.update(
            {
                f"{name}/support": float(actual),
                f"{name}/precision": tp / max(1, chosen),
                f"{name}/recall": tp / max(1, actual),
                f"{name}/f1": f1,
            }
        )
    metrics["macro_f1"] = float(np.mean(supported))

    known = valid & (starts | np.roll(valid, 1))
    for index in (3, 4, 5, 6, 7):
        name = train_model.STATES[index]
        onsets = known & (playing if index in (3, 4) else True)
        actual_start = (
            onsets
            & (reference == index)
            & (starts | (np.roll(reference, 1) != index))
        )
        predicted_start = (
            onsets
            & (prediction == index)
            & (starts | (np.roll(prediction, 1) != index))
        )
        metrics[f"{name}/matched"] = float(
            np.sum(predicted_start & actual_start)
        )
        metrics[f"{name}/missed"] = float(
            np.sum(~predicted_start & actual_start)
        )
        metrics[f"{name}/extra"] = float(
            np.sum(predicted_start & ~actual_start)
        )
    return metrics


def timeline(
    records: Sequence[train_data.Window],
) -> tuple[
    list[str],
    NDArray[np.int64],
    NDArray[np.float32],
    NDArray[np.int32],
    NDArray[np.bool_],
]:
    """Recover session order and target rows once per scored interval."""
    lengths: dict[str, int] = {}
    for row in records:
        lengths[row.session] = (
            lengths.get(row.session, 0) + len(row.input_ids) - row.context
        )
    offsets = np.cumsum([0, *lengths.values()])
    teacher = np.concatenate([row.logits[row.context :] for row in records])
    labels = np.concatenate([row.labels[row.context :] for row in records])
    playing = np.concatenate(
        [row.input_ids[row.context :] for row in records]
    ).astype(np.bool_)
    return list(lengths), offsets, teacher, labels, playing


@dataclasses.dataclass(frozen=True)
class Evaluator:
    """Run a fixed-shape prediction function and save chronological traces."""

    predict: Forward
    base: types.Parameters
    batches: dense.DenseBatchStrategy[train_data.Window]
    directory: Path
    synthetic: bool = False

    def logits(
        self, records: Sequence[train_data.Window], adapters: types.Parameters
    ) -> NDArray[np.float32]:
        """Return one prediction per fresh interval in session order."""
        traces: list[NDArray[np.float32]] = []
        for update in self.batches.iter_updates(records, seed=0, shuffle=False):
            batch = {
                key: value[0] for key, value in update.microbatches.items()
            }
            observed = train_model.observations(batch)
            logits = self.predict(self.base, adapters, observed)
            traces.append(np.asarray(logits)[np.asarray(batch["score"])])
        scores = np.concatenate(traces)
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite turn predictions")
        return scores

    def score(
        self,
        records: Sequence[train_data.Window],
        adapters: types.Parameters,
        name: str,
    ) -> dict[str, float]:
        """Gather fresh, unpadded predictions in the original session order."""
        scores = self.logits(records, adapters)
        sessions, offsets, teacher, labels, playing = timeline(records)
        starts = np.zeros(playing.size, dtype=np.bool_)
        starts[offsets[:-1]] = True
        self.directory.mkdir(parents=True, exist_ok=True)
        with files.staged_file(self.directory / f"{name}.npz") as staged:
            np.savez(
                staged,
                sessions=np.asarray(sessions),
                offsets=offsets,
                playing=playing,
                labels=labels,
                teacher_logits=teacher,
                student_logits=scores,
            )
        proposed = scores.argmax(-1).astype(np.int32)
        target = teacher.argmax(-1).astype(np.int32)
        metrics = {}
        origin = "synthetic" if self.synthetic else "human"
        for prefix, ref, pred in (
            ("agreement", target, proposed),
            (f"{origin}_student", labels, proposed),
            (f"{origin}_teacher", labels, target),
        ):
            for key, value in compare(ref, pred, playing, starts).items():
                metrics[f"{prefix}/{key}"] = value
        files.write_json(self.directory / f"{name}.json", metrics)
        return metrics
