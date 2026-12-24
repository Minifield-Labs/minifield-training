"""Validate saved turn experiments and publish a compact, paired comparison."""

import argparse
import collections
import dataclasses
import hashlib
import json
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

from examples.turn_detection import compare_runs
from examples.turn_detection import decisions
from examples.turn_detection import extra_corpora
from examples.turn_detection import independent
from examples.turn_detection import precision
from examples.turn_detection import replay
from examples.turn_detection import series
from examples.turn_detection import train_model
from minifield_training.artifacts import files
from minifield_training.core import json_io
from minifield_training.models.d1_omni import pretrained

type Data = dict[str, Any]
type Rows = list[list[str]]
_TRAINED = {"B": "lora", "C": "lora", "D": "upper", "E": "full"}
_VARIANTS = ("A", *_TRAINED, *precision.VARIANTS)
_CORPORA = ("turn", "processed", "v2")
_SUMMARY = "evaluations/comparison"
_F1 = "agreement/macro_f1"
_ACCURACY = "agreement/accuracy"


def _json(path: Path) -> Data:
    data = json_io.object_map(json.loads(path.read_bytes()))
    json_io.canonical(data)
    return data


def _rate(value: float) -> str:
    if not 0 <= value <= 1:
        raise ValueError("Invalid proportion")
    return f"{value:.4f}"


def _timeline(path: Path) -> str:
    digest = hashlib.sha256()
    with np.load(path, allow_pickle=False) as data:
        for key in (
            "sessions",
            "offsets",
            "playing",
            "teacher_logits",
            "labels",
        ):
            x = np.asarray(data[key])
            digest.update(str((key, x.shape, x.dtype.str)).encode())
            digest.update(x.tobytes())
    return digest.hexdigest()


def _routes(report: Data) -> list[bool]:
    expected = [route for route, _ in decisions.prompts()]
    predicted = report["predicted"]
    if (
        report["task"] != "six-route-transcript-v1"
        or report["suite_sha256"] != decisions.suite_digest()
        or report["expected"] != expected
        or report["count"] != len(expected)
        or len(predicted) != len(expected)
        or not set(predicted) <= set(decisions.ROUTES)
    ):
        raise ValueError("Mismatched decision suite")
    hits = [p == e for p, e in zip(predicted, expected, strict=True)]
    if sum(hits) != report["correct"]:
        raise ValueError("Incorrect decision total")
    return hits


def _annotations(path: Path, onsets: dict[str, independent.Codes]) -> None:
    """Match every scored interval to its immutable onset sidecar."""
    with np.load(path, allow_pickle=False) as trace:
        sessions = trace["sessions"].tolist()
        offsets = np.asarray(trace["offsets"])
        labels = np.asarray(trace["labels"])
        if set(sessions) != set(onsets):
            raise ValueError("External onset inventory changed")
        for i, key in enumerate(sessions):
            if not np.array_equal(
                labels[offsets[i] : offsets[i + 1]], onsets[key]
            ):
                raise ValueError("External labels differ from revised onsets")


def _observations(root: Path) -> dict[str, Data]:
    rows: dict[str, Data] = {}
    extra = root / "datasets/independent"
    onsets = extra_corpora.onsets(extra)
    decoded = extra / "teacher-labels"
    identities = set()
    for name in _VARIANTS:
        result = _json(root / _SUMMARY / name / "metrics.json")
        _, descriptor, test = compare_runs.inputs(root, name)
        external = root / _SUMMARY / name / "external.npz"
        paths = {
            "test": test.relative_to(root).as_posix(),
            "external": external.relative_to(root).as_posix(),
        }
        if (
            len(result["external_cache_sha256"]) != 64
            or result["variant"] != name
            or result["paths"] != paths
            or not result["independent"]
            or not result.get("independent_decoded")
        ):
            raise ValueError(f"Incomplete comparison for {name}")
        compare_runs.verify(
            root,
            result,
            {
                "variant": name,
                "descriptor": descriptor.relative_to(root).as_posix(),
                "sha256": json_io.digest_file(descriptor),
                "model": "models/d1-omni",
            },
        )
        _routes(result["decisions"])
        if replay.trace(test) != result["replay"]:
            raise ValueError(f"Test scores differ from trace for {name}")
        result["replay_decoded"] = replay.trace(
            test, decoded=root / "teacher-labels"
        )
        _annotations(external, onsets)
        if (
            independent.measure(external, decoded=decoded)
            != result["independent_decoded"]
        ):
            raise ValueError(f"Decoded comparison differs for {name}")
        report = independent.measure(external)
        if report != result["independent"] or set(report["corpora"]) != set(
            _CORPORA
        ):
            raise ValueError(f"External scores or sources differ for {name}")
        human = report["corpora"]["turn"]["annotated"]
        if not human or not all(x["steps"] for x in human["recall"].values()):
            raise ValueError("Need both annotation classes")
        identities.add(
            (
                _timeline(test),
                _timeline(external),
                result["external_cache_sha256"],
            )
        )
        rows[name] = result
    if len(identities) != 1:
        raise ValueError("Comparison timelines or external caches differ")
    return rows


@dataclasses.dataclass
class _Tables:
    """Render matching Markdown and short plain-text results."""

    markdown: list[str] = dataclasses.field(default_factory=list)
    blocks: list[str] = dataclasses.field(default_factory=list)

    def add(self, title: str, headers: str, rows: Rows) -> None:
        """Render Markdown and short blocks with repeated headers."""
        names = headers.split()
        grid = [names, *rows]
        widths = [max(map(len, column)) for column in zip(*grid, strict=True)]
        self.markdown.extend(["## " + title, ""])
        lines = []
        for i, row in enumerate(grid):
            self.markdown.append("| " + " | ".join(row) + " |")
            if i == 0:
                self.markdown.append("|" + "---|" * len(names))
            lines.append(
                " ".join(
                    cell.ljust(w) for cell, w in zip(row, widths, strict=True)
                ).rstrip()
            )
        self.markdown.append("")
        heading = f"{title}\n{lines[0]}"
        block = heading
        for line in lines[1:]:
            if len(block) + 1 + len(line) > 450:
                self.blocks.append(block)
                block = heading
            block += "\n" + line
        self.blocks.append(block)


def _epochs(run: Path, name: str, tables: Rows) -> Data:
    config = _json(run / "run.json")
    settings = config["settings"]
    descriptors = "selected.json" if name == "E" else "adapter/config.json"
    descriptor = run / descriptors
    selected = _json(descriptor)
    best = selected["selected_step" if name == "E" else "step"]
    events = [
        json.loads(line)
        for line in (run / "events.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    sizes = {row["epoch_size"] for row in events if "epoch_size" in row}
    counts = {row["trainable"] for row in events if "trainable" in row}
    if (
        len(sizes) != 1
        or len(counts) != 1
        or {row["selected_step"] for row in events if "selected_step" in row}
        != {best}
    ):
        raise ValueError(f"Missing or inconsistent events for {name}")
    size = int(sizes.pop())
    params = int(counts.pop())
    if name != "qat-int4" and config["source"] != dataclasses.asdict(
        pretrained.BASE
    ):
        raise ValueError("Unexpected d1 release")
    if name != "E" and settings["rank"] != (64 if name == "C" else 32):
        raise ValueError("Wrong adapter rank")
    if name == "E":
        descriptor = run / "checkpoints" / f"step-{best:08d}" / "manifest.json"
        if selected["identity"] != json_io.digest_file(run / "run.json"):
            raise ValueError("Wrong full checkpoint identity")
    scores: dict[int, float] = {}
    for epoch in range(1, settings["epochs"] + 1):
        step = epoch * size
        metrics = _json(run / f"evaluations/validation-{step:08d}.json")
        scores[step] = metrics[_F1]
        tables.append(
            [
                name,
                str(params),
                str(epoch),
                str(step),
                _rate(metrics[_ACCURACY]),
                _rate(scores[step]),
                "yes" if step == best else "",
            ]
        )
        if step - max(scores, key=scores.__getitem__) >= 2 * size:
            break
    if not scores or max(scores, key=scores.__getitem__) != best:
        raise ValueError(f"Invalid selected epoch for {name}")
    return {
        "mode": _TRAINED.get(name, "qat"),
        "step": best,
        _F1: scores[best],
        "checkpoint_sha256": json_io.digest_file(descriptor),
    }


def _selection(root: Path, tables: _Tables) -> str:
    runs = series.paths(root)
    folder = root / "checkpoints/precision"
    select = _json(folder / "selection.json")
    base = _json(runs["B"] / "evaluations/base-validation.json")
    epochs: Rows = [
        ["A", "0", "0", "0", _rate(base[_ACCURACY]), _rate(base[_F1]), ""]
    ]

    candidates = {k: _epochs(runs[k], k, epochs) for k in _TRAINED}
    by_hash = {v["checkpoint_sha256"]: k for k, v in candidates.items()}
    chosen = max(select["candidates"], key=lambda row: row[_F1])
    if (
        select["selected"] != chosen
        or len(select["candidates"]) != len(candidates)
        or len(by_hash) != len(candidates)
        or not all(v in select["candidates"] for v in candidates.values())
    ):
        raise ValueError("Invalid precision selection")
    winner = by_hash[chosen["checkpoint_sha256"]]
    _epochs(folder / "qat-int4/training", "qat-int4", epochs)
    tables.add(
        "Validation by epoch",
        "Run Trainable Epoch Update Accuracy Macro-F1 Selected",
        epochs,
    )
    return winner


def _outcomes(actions: Data, key: str) -> str:
    return "/".join(
        str(int(actions[f"{key}/{field}"]))
        for field in ("matched", "missed", "extra")
    )


def _native(rows: dict[str, Data], tables: _Tables) -> None:
    base = _routes(rows["A"]["decisions"])
    overview: Rows = []
    decoded: Rows = []
    states: Rows = []
    routes: Rows = []
    actions: Rows = []
    for name, item in rows.items():
        raw = item["replay"]["agreement"]
        acts = item["replay"]["actions"]
        hits = _routes(item["decisions"])
        lost = sum(a and not b for a, b in zip(base, hits, strict=True))
        recovered = sum(b and not a for a, b in zip(base, hits, strict=True))
        routes.append(
            [name, str(len(hits)), str(sum(hits)), str(lost), str(recovered)]
        )
        overview.append(
            [
                name,
                str(int(raw["steps"])),
                _rate(raw["accuracy"]),
                _rate(raw["macro_f1"]),
                _rate(acts["action_accuracy"]),
                str(int(acts["early_responses"])),
                str(int(acts["stopped_on_ack"])),
            ]
        )
        states.append(
            [name, *[_rate(raw[f"{key}/f1"]) for key in train_model.STATES]]
        )
        actions.append([name, *[_outcomes(acts, k) for k in replay.ACTIONS]])
        ref = item["replay_decoded"]["agreement"]
        counts = item["replay_decoded"]["actions"]
        decoded.append(
            [
                name,
                _rate(ref["accuracy"]),
                _rate(ref["macro_f1"]),
                _rate(counts["action_accuracy"]),
                str(int(counts["early_responses"])),
                str(int(counts["stopped_on_ack"])),
                _outcomes(counts, "stop"),
                _outcomes(counts, "respond"),
            ]
        )
    tables.add(
        "Held-out vs Teacher-decoded, matched/missed/extra",
        "Run Accuracy Macro-F1 Action Early AckStops Stop Respond",
        decoded,
    )
    tables.add(
        "Held-out agreement with teacher argmax",
        "Run Steps Accuracy Macro-F1 Action Early AckStops",
        overview,
    )
    for start in (0, 4):
        stop = start + 4
        for grid, keys, title in (
            (states, train_model.STATES, "State F1"),
            (actions, replay.ACTIONS, "Actions, matched/missed/extra"),
        ):
            tables.add(
                title,
                "Run " + " ".join(keys[start:stop]),
                [[r[0], *r[1 + start : 1 + stop]] for r in grid],
            )
    tables.add(
        "Routing changes from A", "Run Prompts Correct Lost Recovered", routes
    )


def _pair(item: Data, key: str = "independent") -> Data:
    human: Data = item[key]["corpora"]["turn"]["annotated"]
    return human


def _ci(interval: list[float] | None) -> str:
    if interval is None:
        return "n/a"
    return f"[{interval[0]:.4f},{interval[1]:.4f}]"


def _participants(root: Path, reference: Data, tables: _Tables) -> None:
    raw = root / "datasets/raw/manifest.json"
    holdout = _json(root / "datasets/independent/raw/manifest.json")
    if not holdout["evaluation_only"] or holdout[
        "excluded_sha256"
    ] != json_io.digest_file(raw):
        raise ValueError("Independent exclusion list does not match")
    original = _json(raw)["sessions"]
    prior_pairs = {
        tuple(
            sorted(
                hashlib.sha256(str(x).encode()).hexdigest()
                for x in row["speakers"]
            )
        )
        for row in original.values()
    }
    prior = {key for pair in prior_pairs for key in pair}
    sessions = holdout["sessions"]
    corpora = reference["independent"]["corpora"]
    with np.load(
        files.contained_file(root, reference["paths"]["external"]),
        allow_pickle=False,
    ) as trace:
        expected = {key + suffix for key in sessions for suffix in ("", "--1")}
        if set(trace["sessions"].tolist()) != expected:
            raise ValueError("External sessions differ from sampling metadata")
    ids: dict[str, list[str]] = {source: [] for source in _CORPORA}
    for row in sessions.values():
        pair = tuple(sorted(row["speakers"]))
        if len(set(pair)) != 2 or len(pair) != 2 or pair in prior_pairs:
            raise ValueError("External comparison repeats a speaker pair")
        prior_pairs.add(pair)
        if len(set(pair) & prior) != row["prior_speaker_count"]:
            raise ValueError("Speaker overlap counts differ")
        ids[row["source"]].extend(pair)
    counts: Rows = []
    for source, values in ids.items():
        population = collections.Counter(values)
        n = corpora[source]["conversations"]
        if len(values) != 2 * n or holdout["source_counts"][source] != n:
            raise ValueError("External conversation counts differ")
        counts.append(
            [
                source,
                str(n),
                str(len(population)),
                str(len(set(population) & prior)),
                str(sum(c > 1 for c in population.values())),
                str(len(values) - len(population)),
            ]
        )
    tables.add(
        "Speaker IDs in held-out recordings",
        "Source Pairs Unique SeenIn20h Repeated RepeatSlots",
        counts,
    )


def _paired_table(
    values: dict[str, Data], tables: _Tables, title: str, teacher: str
) -> None:
    ref = values["A"]
    steps, total = ref["steps"], ref["conversations"]
    scores = [
        [teacher, _rate(ref["teacher"]), _ci(ref["teacher_ci95"]), "-", "-"]
    ]
    for name, paired in values.items():
        scores.append(
            [
                name,
                _rate(paired["student"]),
                _ci(paired["student_ci95"]),
                format(paired["student_minus_teacher"], "+.4f"),
                _ci(paired["student_minus_teacher_ci95"]),
            ]
        )
    tables.add(
        f"{title} vs {teacher}, {steps} steps in {total} conversations",
        "Run Rate CI95 Delta Delta-CI95",
        scores,
    )


def _external(rows: dict[str, Data], tables: _Tables) -> None:
    labels: Rows = []
    outcomes = ("both_correct", "teacher_only", "student_only", "neither")
    predictions = {}
    for key, teacher in (
        ("independent", "Teacher-argmax"),
        ("independent_decoded", "Teacher-decoded"),
    ):
        human = {name: _pair(item, key) for name, item in rows.items()}
        predictions[teacher] = human["A"]["teacher"]
        accuracy = {name: row["paired"] for name, row in human.items()}
        _paired_table(accuracy, tables, "Annotated accuracy", teacher)
        for event, title in (
            ("take_turn", "Interruption recall"),
            ("acknowledge", "Acknowledgement recall"),
        ):
            recall = {name: row["recall"][event] for name, row in human.items()}
            _paired_table(recall, tables, title, teacher)
        tables.add(
            f"Matched annotation outcomes vs {teacher}",
            "Run Both TeacherOnly StudentOnly Neither",
            [
                [name, *(str(p[k]) for k in outcomes)]
                for name, p in accuracy.items()
            ],
        )
    predictions.update(
        {name: _pair(item)["student"] for name, item in rows.items()}
    )
    for name, data in predictions.items():
        labels.append(
            [
                name,
                *[
                    "/".join(
                        str(data[k][v])
                        for v in ("take_turn", "acknowledge", "other")
                    )
                    for k in ("take_turn", "acknowledge")
                ],
            ]
        )
    tables.add(
        "Predictions as interruption/acknowledgement/other",
        "Run TrueInterruption TrueAcknowledgement",
        labels,
    )
    for source in _CORPORA:
        scores: Rows = []
        for name, item in rows.items():
            entry = item["independent"]["corpora"][source]
            agree = entry["agreement"]
            bounds = entry["agreement_ci95"]
            scores.append(
                [
                    name,
                    _rate(agree["accuracy"]),
                    _ci(bounds["accuracy"]),
                    _rate(agree["macro_f1"]),
                    _ci(bounds["macro_f1"]),
                ]
            )
        ref = rows["A"]["independent"]["corpora"][source]
        steps, total = ref["steps"], ref["conversations"]
        title = (
            f"{source} agreement with argmax, {total} conversations, "
            f"{steps} steps"
        )
        tables.add(title, "Run Accuracy CI95 Macro-F1 CI95", scores)


def _merge(root: Path, winner: str, tables: _Tables) -> None:
    report = _json(root / "checkpoints/precision/bf16/evaluations/merge.json")
    controls = ["native_to_export"]
    if winner != "E":
        controls.extend(("native_to_replay", "merge_only"))
    rows: Rows = []
    for key in controls:
        item = report[key]
        rows.append(
            [
                key,
                str(item["steps"]),
                str(item["class_changes"]),
                format(item["mean_kl_nats"], ".6g"),
                format(item["max_logit_abs"], ".6g"),
                format(
                    item["macro_f1_after"] - item["macro_f1_before"], "+.5f"
                ),
            ]
        )
    tables.add(
        "BF16 validation replay",
        "Control Steps Changes MeanKL MaxLogitError Delta-F1",
        rows,
    )


def _storage(root: Path, rows: dict[str, Data], tables: _Tables) -> None:
    folder = root / "checkpoints/precision"
    selection = json_io.digest_file(folder / "selection.json")
    summaries: dict[str, Data] = {}
    storage: Rows = []
    for name in precision.VARIANTS:
        directory = folder / name
        summary = _json(directory / "summary.json")
        manifest = _json(directory / "model/manifest.json")
        coverage = manifest["coverage"]
        metadata = manifest["metadata"]
        count = coverage["quantized_parameters"]
        total = count + coverage["bf16_parameters"]
        raw = rows[name]["replay"]["agreement"]
        if (
            metadata["selection_sha256"] != selection
            or metadata["variant"] != name
            or summary["variant"] != name
            or summary["manifest_sha256"] != rows[name]["source"]["sha256"]
            or summary["coverage"] != coverage
            or summary["reconstructed_bytes"] != 2 * total
            or summary["compute_weights"] != "bfloat16"
            or summary["test"][_F1] != raw["macro_f1"]
            or summary["test"][_ACCURACY] != raw["accuracy"]
        ):
            raise ValueError(f"Wrong precision measurements for {name}")
        summaries[name] = summary
        storage.append(
            [
                name,
                str(summary["model_bytes"]),
                str(2 * total),
                str(count),
                f"{100*count/total:.2f}%",
                _rate(summary[_ACCURACY]),
                _rate(summary[_F1]),
            ]
        )
    tables.add(
        "Export sizes, coverage and validation",
        "Run Bytes Decoded Quantized Coverage Accuracy Macro-F1",
        storage,
    )
    deltas: Rows = []
    for before, after in (
        ("bf16", "fp8"),
        ("bf16", "int8"),
        ("bf16", "int4"),
        ("int4", "qat-int4"),
    ):

        def values(key: str) -> list[float]:
            raw = rows[key]["replay"]
            return [
                summaries[key][_F1],
                raw["agreement"]["accuracy"],
                raw["agreement"]["macro_f1"],
                raw["actions"]["action_accuracy"],
                _pair(rows[key])["paired"]["student"],
            ]

        deltas.append(
            [
                after,
                before,
                *[
                    f"{a-b:+.4f}"
                    for a, b in zip(values(after), values(before), strict=True)
                ],
            ]
        )
    tables.add(
        "Deltas, run minus reference",
        "Run Reference Val-F1 Test-Acc Test-F1 Actions Annotated",
        deltas,
    )


def _held_out(root: Path, rows: dict[str, Data]) -> Data:
    """Preserve every state and action count under both references."""
    return {
        "format": "minifield.held-out-replay/1",
        "teacher_manifest_sha256": json_io.digest_file(
            root / "teacher-labels/manifest.json"
        ),
        "runs": {
            name: {
                "source": item["source"],
                "trace": item["paths"]["test"],
                "trace_sha256": item["sha256"]["test"],
                "argmax": item["replay"],
                "decoded": item["replay_decoded"],
            }
            for name, item in rows.items()
        },
    }


def publish(root: Path) -> list[str]:
    """Publish after all ten observations and their sources agree."""
    rows = _observations(root)
    tables = _Tables()
    winner = _selection(root, tables)
    source = pretrained.BASE
    intro = [
        "# Turn model comparison",
        "",
        f"The source is {source.model_id} at `{source.revision}`.",
        "",
        "A is the original model. B and C train rank-32 and rank-64 "
        "text and projector adapters. D also tunes the final 2 speech "
        "blocks and normalization with rank-32 adapters. E tunes the "
        "full model.",
        "",
        f"Run {winner} supplied the precision exports. Selection uses "
        "validation macro F1 against the teacher, taking the first "
        "candidate on a tie. The validation table includes the "
        "additional INT4-aware training epoch.",
        "",
    ]
    tables.blocks.insert(
        0,
        f"{source.model_id} {source.revision}\n"
        "A base, B rank 32, C rank 64, D rank 32 plus upper speech, E full."
        f" Precision source {winner} by validation macro F1.",
    )
    _native(rows, tables)
    _storage(root, rows, tables)
    _merge(root, winner, tables)
    _participants(root, rows["A"], tables)
    _external(rows, tables)
    notes = [
        "Each test step spans 320 ms. Macro F1 averages classes with "
        "teacher support. The action replay holds playback fixed. "
        "Early counts model replies during teacher speech, takeover, "
        "tentative end or resumption. AckStops counts stops during "
        "teacher acknowledgements.",
        "Routing uses 48 fixed transcript requests. Lost and "
        "recovered counts compare each response with A on the same "
        "prompt. Routing and external speech use merged weights. "
        "Native B, C and D test scores use separate adapters.",
        "The BF16 controls compare the original checkpoint with the "
        "export. For an adapter winner, native_to_replay measures "
        "the speech input change and merge_only isolates combining "
        "the low-rank factors with BF16 matrices. KL is in nats.",
        "Coverage is the share of parameters encoded below BF16. "
        "Decoded bytes count BF16 weights. The last row of the delta "
        "table compares INT4 QAT with INT4 post-training "
        "quantization. Its effect includes an extra epoch of updates. "
        "These measurements cover storage and quality only.",
        "Each source uses distinct recording pairs. SeenIn20h counts "
        "distinct IDs also in the original sample. Repeated counts "
        "IDs in multiple conversations within a source. RepeatSlots "
        "counts appearances beyond each ID's first. Opaque identifiers "
        "can differ between releases. Speakers may recur.",
        "Teacher-argmax takes the largest logit at each step. "
        "Teacher-decoded uses the streaming decoder's saved decision. "
        "Both comparisons score the same student argmax and revised "
        "cue onsets. Validation, state F1 and per-source agreement "
        "use teacher argmax.",
        "The turn corpus supplies sparse annotations for clear "
        "floor-taking interruptions and backchannels during playback. "
        "Each selected cue contributes one step. Other predictions "
        "count as errors. These labels cannot establish independent "
        "silence detection, free-running specificity or endpoint "
        "quality. Processed and v2 scores measure "
        "teacher agreement only.",
        "Approximate intervals use 2,000 seeded bootstrap draws of whole "
        "conversations with both perspectives together. Rates pool "
        "qualifying steps. Positive annotated deltas favor the "
        "student over the teacher. Intervals require 2 contributing "
        "conversations. Small samples and repeated speakers limit "
        "generalization. Multiple comparisons are descriptive.",
    ]
    notes.append(
        "Recordings by otoearth. The task-oriented 20h, processed 141h and "
        "task-oriented v2 datasets use CC BY 4.0. The turn 104h evaluation "
        "uses the oto Speech License v1.0. Preparation resampled audio, "
        "derived partner playback flags and aligned sparse turn annotations."
    )
    tables.blocks.extend(notes)
    if any(len(block) > 450 for block in tables.blocks):
        raise ValueError("Oversized display block")
    markdown = "\n".join(
        [
            *intro,
            *tables.markdown,
            "## Reading the results",
            "",
            *["- " + s for s in notes],
            "",
        ]
    )
    directory = root / _SUMMARY
    files.write_json(directory / "held-out.json", _held_out(root, rows))
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        report = Path(tmp) / "report.md"
        report.write_text(markdown, encoding="utf-8")
        report.replace(directory / "report.md")
    files.write_json(directory / "summary.json", tables.blocks)
    return tables.blocks


def main() -> None:
    """Summarize completed runs from the mounted experiment directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    blocks = publish(args.root)
    print(f"Published {len(blocks)} display blocks under {args.root/_SUMMARY}")


if __name__ == "__main__":
    main()
