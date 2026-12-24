"""Run every Colab stage against isolated synthetic setup boundaries."""

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest

_NOTEBOOK = (
    Path(__file__).resolve().parents[2]
    / "examples/colab_d1_turn_detection.ipynb"
)


def _cells() -> list[str]:
    notebook = json.loads(_NOTEBOOK.read_text(encoding="utf-8"))
    assert not notebook["metadata"].get("accelerator")
    return [
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code" and not cell["outputs"]
    ]


def _cache(root: Path) -> None:
    sessions = {}
    paths = {}
    counts = {"train": 46, "validation": 6, "test": 6}
    mics = {"train": 13, "validation": 3, "test": 3}
    for name, count in counts.items():
        for i in range(count):
            key = f"{name}{i}"
            sessions[key] = {
                "speakers": [f"{name}{i%mics[name]}", "playback"],
                "playing_steps": {key: 0},
                "split": name,
                "steps": 24,
            }
            paths[f"{name}/{key}.npz"] = "fixture"
    manifest = dict(
        sessions=sessions,
        split_counts=counts,
        microphone_counts=mics,
        reverse=False,
        shared_microphones={},
    )
    for directory, data in [
        ("datasets/raw", manifest),
        ("datasets/features", paths),
        (
            "runs/smoke/teacher-labels",
            {
                path: value
                for path, value in paths.items()
                if path.endswith(("train0.npz", "validation0.npz", "test0.npz"))
            },
        ),
    ]:
        target = root / directory
        target.mkdir(parents=True)
        (target / "manifest.json").write_text(
            json.dumps(data), encoding="utf-8"
        )


def _summary(cell: str, variables: dict[str, Any]) -> None:
    """Verify saved JSON reports without loading the training environment."""
    stage = variables["STAGE"]
    if stage in ("data-challenge", "tpu-challenge"):
        _supplement(cell, variables)
        return
    if stage in ("replay", "tpu-research"):
        directory = variables["ROOT"] / "evaluations/replay"
        directory.mkdir(parents=True)
        actions = {
            f"{a}/{m}": 5
            for a in [
                "wait",
                "listen",
                "ignore",
                "stop",
                "continue",
                "prepare",
                "discard",
                "respond",
            ]
            for m in ("matched", "missed", "extra")
        }
        actions.update(early_responses=1, stopped_on_ack=2)
        for run in "AB":
            for suffix, f1 in (("", 0.75), ("-decoded", 0.72)):
                agreement = {"accuracy": 0.93, "macro_f1": f1}
                (directory / f"{run}{suffix}.json").write_text(
                    json.dumps({"actions": actions, "agreement": agreement}),
                    encoding="utf-8",
                )
        if stage == "tpu-research":
            report = variables["ROOT"] / "evaluations/comparison"
            report.mkdir()
            (report / "summary.json").write_text(
                '["Measured"]', encoding="utf-8"
            )
        results: list[str] = []
        variables["display"] = lambda block, raw: results.append(
            block["text/plain"]
        )
        # pylint: disable-next=exec-used
        exec(cell, variables)
        assert "Stopped on ack 2" in results[0]
        assert "Macro F1 0.75000" in results[1]
        if stage == "tpu-research":
            assert results[2:] == ["Measured"]
        else:
            assert len(results) == 4
            assert "B vs decoded teacher" in results[3]
            assert "Macro F1 0.72000" in results[3]
        return
    if stage in ("data-probe", "data-sample", "data-inventory", "data-realign"):
        root = variables["EXTRA"]
        (root / "raw").mkdir(parents=True)
        (root / "probe.json").write_text(
            '{"turn":{"revision":"pin","items":[],"schema":{"channels":2}}}',
            encoding="utf-8",
        )
        (root / "raw/manifest.json").write_text(
            '{"source_counts":{"turn":1},"skipped":{}}', encoding="utf-8"
        )
        if stage == "data-inventory":
            (root / "inventory").mkdir()
            cohort = {
                "tasks": 3,
                "interruptions": 2,
                "backchannels": 1,
                "counts": {},
            }
            stats = dict.fromkeys(("all", "current", "remaining"), cohort)
            (root / "inventory/summary.json").write_text(
                json.dumps({**stats, "ranking": []}), encoding="utf-8"
            )
        if stage == "data-realign":
            (root / "onsets").mkdir()
            fields = (
                "class_before",
                "class_after",
                "changed_steps",
                "late_removed",
                "moved",
                "dropped",
                "added",
                "selected",
            )
            (root / "onsets/manifest.json").write_text(
                json.dumps(dict.fromkeys(fields, 5)), encoding="utf-8"
            )
        shown: list[str] = []
        variables["display"] = lambda block, raw: shown.append(
            block["text/plain"]
        )
        # pylint: disable-next=exec-used
        exec(cell, variables)
        assert "credential" not in str(shown)
        assert ("class_before" if stage == "data-realign" else "turn") in shown[
            0
        ]
        return
    if stage not in ("tpu-test", "tpu-train"):
        # pylint: disable-next=exec-used
        exec(cell, variables)
        return
    directory = variables["OUTPUT"] / "evaluations"
    directory.mkdir(parents=True)
    states = [
        "silent",
        "speaking",
        "third_party",
        "take_turn",
        "acknowledge",
        "eager_end",
        "resumed",
        "confirmed_end",
    ]
    names = ["base-validation", "validation-00000012"]
    if stage == "tpu-test":
        names.extend(("base-test", "adapted-test"))
    for index, name in enumerate(names):
        metrics = dict(accuracy=0.61, macro_f1=0.41 + 0.1 * index)
        for state in states:
            metrics[f"{state}/f1"] = index / 10
            for key in ("matched", "missed", "extra"):
                metrics[f"{state}/{key}"] = index
        for key in (
            "false_end_steps",
            "premature_end_steps",
            "ack_as_interrupt",
        ):
            metrics[key] = index
        saved = {f"agreement/{k}": v for k, v in metrics.items()}
        (directory / f"{name}.json").write_text(
            json.dumps(saved), encoding="utf-8"
        )
    blocks: list[str] = []

    def capture(data: dict[str, str], *, raw: bool) -> None:
        assert raw and len(data["text/plain"]) < 450
        blocks.append(data["text/plain"])

    variables["display"] = capture
    # pylint: disable-next=exec-used
    exec(cell, variables)
    assert "epoch 1 step 12" in blocks[0] and "0.6100    0.5100" in blocks[0]
    if stage == "tpu-train":
        assert len(blocks) == 1
    else:
        assert "test adapted" in blocks[0] and "0.7100" in blocks[0]
        assert all(state in blocks[1] for state in states)
        assert "0.2000  0.3000" in blocks[1]
        assert "2/2/2" in blocks[2] and "3/3/3" in blocks[2]
        assert blocks[3].splitlines()[-1].split() == [
            "ack_as_interrupt",
            "2",
            "3",
        ]


def _supplement(cell: str, variables: dict[str, Any]) -> None:
    """The supplemental notebook imports only its own saved counts."""
    if variables["STAGE"] == "data-challenge":
        path = variables["EXTRA"].parent / "challenge/raw/manifest.json"
        info = dict(
            pool=46, selected=12, cues={}, eligible={}, items=["secret-id"]
        )
        data = dict(
            strata={"competitive": info},
            unique_speakers=24,
            prior_speakers=0,
            repeated_speakers=0,
        )
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"challenge": data}), encoding="utf-8")
        expected = "competitive pool 46"
    else:
        path = variables["ROOT"] / "evaluations/challenge/summary.json"
        path.parent.mkdir(parents=True)
        path.write_text('["Challenge recall"]', encoding="utf-8")
        expected = "Challenge recall"
    blocks: list[str] = []
    variables["display"] = lambda block, raw: blocks.append(block["text/plain"])
    # pylint: disable-next=exec-used
    exec(cell, variables)
    assert blocks[0] == expected and "secret-id" not in str(blocks)


def test_revision_field_requires_full_commit() -> None:
    """Keep form input out of paths and Git arguments until validated."""
    settings = _cells()[0]
    line = next(
        row for row in settings.splitlines() if row.startswith("REVISION = ")
    )
    assert line.endswith('# @param {type:"string"}')
    with pytest.raises(ValueError, match="pinned revision"):
        # pylint: disable-next=exec-used
        exec(settings.replace(line, 'REVISION = "../main"'), {})


def test_optional_launchers_leave_tpu_free() -> None:
    """Optional launchers must import without acquiring devices."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from examples.turn_detection import "
            "all_cache, all_eval, expand_cache, finalist, tuning",
        ],
        env={**os.environ, "JAX_PLATFORMS": "unavailable_for_launcher"},
        check=True,
    )


@pytest.mark.parametrize("names", ["", "attention64,attention64", "--test"])
def test_tuning_rejects_invalid_trials(names: str) -> None:
    """Reject empty, repeated or unknown trial names before checkout."""
    settings = _cells()[0].replace(
        'STAGE = "cpu-smoke"', 'STAGE = "tpu-tuning"'
    )
    with pytest.raises(ValueError, match="distinct trial"):
        # pylint: disable-next=exec-used
        exec(settings.replace("attention64,conv64", names), {})


@pytest.mark.parametrize(
    ("stage", "flag"),
    [("tpu-tuning", "--probe-only"), ("tpu-finalist", "--qat")],
)
def test_expanded_trials(tmp_path: Path, stage: str, flag: str) -> None:
    """Preserve the ordered trial list and scope probes to training."""
    cells = _cells()
    settings, training = cells[0], cells[-2]
    names = (
        "conv64, attention64, all256, all128, lr32, rare32, expanded32, "
        "expanded-rare32"
    )
    settings = settings.replace('STAGE = "cpu-smoke"', f'STAGE = "{stage}"')
    settings = settings.replace("attention64,conv64", names)
    commands: list[tuple[str, ...]] = []
    variables: dict[str, Any] = {
        "run": lambda *args: commands.append(tuple(map(str, args)))
    }
    # pylint: disable-next=exec-used
    exec(settings, variables)
    variables.update(HOST=tmp_path, TUNING_PROBE_ONLY=True)
    # pylint: disable-next=exec-used
    exec(training, variables)
    assert len(commands) == 1
    command = commands[0]
    assert command[6:-3:2] == ("--trial",) * 8
    assert command[7:-3:2] == tuple(names.split(", "))
    assert command[-3:] == ("--combined", str(tmp_path / "expanded"), flag)


@pytest.mark.parametrize("receipts", [0, 3, 4])
def test_diagnostics(
    tmp_path: Path, receipts: int, capsys: pytest.CaptureFixture[str]
) -> None:
    """Run both default cohorts, keeping completed finalists separate."""
    folder = tmp_path / "evaluations/tuning/finalist"
    names = ("native", "bf16", "int4", "qat-int4")
    for name in names[:receipts]:
        (folder / name).mkdir(parents=True)
        (folder / name / "receipt.json").touch()
    commands: list[tuple[str, ...]] = []
    variables: dict[str, Any] = {
        "STAGE": "diagnostics",
        "ROOT": tmp_path,
        "run": lambda *args: commands.append(tuple(map(str, args))),
    }
    # pylint: disable-next=exec-used
    exec(_cells()[-2], variables)
    output = capsys.readouterr().out
    cues = ("-m", "examples.turn_detection.cue_timing", "--root", str(tmp_path))
    pairs = ("-m", "examples.turn_detection.paired_external", *cues[2:])
    assert commands[:2] == [
        cues,
        (
            *pairs,
            "--pair",
            "B",
            "E",
            "--pair",
            "int4",
            "qat-int4",
            "--pair",
            "bf16",
            "int8",
            "--save",
        ),
    ]
    if receipts == 4:
        assert not output
        assert commands[2:] == [
            (
                *cues,
                "--variant",
                "finalist-native",
                "--variant",
                "finalist-bf16",
                "--variant",
                "finalist-int4",
                "--variant",
                "finalist-qat-int4",
            ),
            (*pairs, "--pair", "E", "finalist-native", "--save"),
        ]
    else:
        assert len(commands) == 2
        assert output.strip() == (
            "Primary diagnostics ran. Missing finalist receipts for "
            + ", ".join(names[receipts:])
        )


@pytest.mark.parametrize(
    "stage",
    (
        "cpu-smoke",
        "data",
        "parity",
        "teacher-smoke",
        "teacher",
        "features-smoke",
        "features",
        "tpu-smoke",
        "tpu-probe",
        "tpu-train",
        "tpu-test",
        "tpu-extend",
        "data-probe",
        "data-sample",
        "data-inventory",
        "data-challenge",
        "data-realign",
        "tpu-challenge",
        "replay",
        "tpu-research",
        "data-expansion",
        "tpu-expand",
        "tpu-tuning",
        "tpu-finalist",
        "diagnostics",
        "data-all",
        "tpu-all-prelabel",
        "tpu-all-cache",
        "tpu-all-pilot",
        "tpu-all-train",
        "tpu-all-eval",
    ),
)
def test_stage_boundaries(
    stage: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Exercise the notebook's control flow without Drive, network or jobs."""
    settings, setup, *stages = _cells()
    settings = settings.replace('Path("/content")', f"Path({str(tmp_path)!r})")
    if stage != "cpu-smoke":
        settings = settings.replace('STAGE = "cpu-smoke"', f'STAGE = "{stage}"')
    variables: dict[str, Any] = {}
    # The notebook wrapper is executable Python. Intercept all external calls.
    # pylint: disable-next=exec-used
    exec(compile(settings, "settings", "exec"), variables)
    assert variables["STAGE"] == stage
    variables["RUNTIME_SHA256"] = "b" * 64
    root = variables["ROOT"]
    root.mkdir(parents=True)
    _cache(root)
    (root / "teacher-manifest.sha256").write_text("a" * 64, encoding="utf-8")
    if stage == "tpu-test":
        adapter = variables["OUTPUT"] / "adapter"
        adapter.mkdir(parents=True)
        (adapter / "model.safetensors").touch()
    if stage == "tpu-all-eval":
        output = root / "checkpoints/full-all/one-epoch"
        (output / "evaluations").mkdir(parents=True)
        (output / "selected.json").touch()
        for suffix in ("json", "npz"):
            (output / f"evaluations/adapted-test.{suffix}").touch()
    sentinel = "synthetic-credential"
    colab = SimpleNamespace(drive=None, userdata={"HF_TOKEN": sentinel})
    monkeypatch.setitem(sys.modules, "google", SimpleNamespace(colab=colab))
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    monkeypatch.setenv("HF_TOKEN", "ambient")
    monkeypatch.delenv("TURN_MAX_RSS_GIB", raising=False)
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def capture(command: list[object], **kwargs: Any) -> None:
        calls.append((list(map(str, command)), kwargs))

    popen = subprocess.Popen

    def emit(command: list[object], **kwargs: Any) -> subprocess.Popen[str]:
        capture(command, **kwargs)
        assert kwargs["stderr"] == subprocess.STDOUT
        assert kwargs["stdout"] == subprocess.PIPE
        kwargs["cwd"] = tmp_path
        source = (
            "import sys; print('progress'); print('detail', file=sys.stderr)"
        )
        if "--fail" in command:
            source += "; sys.exit(7)"
        return popen([sys.executable, "-u", "-c", source], **kwargs)

    monkeypatch.setattr(subprocess, "Popen", emit)
    monkeypatch.setattr(subprocess, "run", capture)
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda args, **kwargs: {
            "--version": "uv 0.11.30",
            "rev-parse": variables["REVISION"],
            "status": "",
        }[args[1]],
    )
    summary = stages.pop()
    for cell in [setup, *stages]:
        # pylint: disable-next=exec-used
        exec(compile(cell, "colab", "exec"), variables)
    _summary(summary, variables)
    assert "--no-checkout" in calls[0][0]
    assert calls[1][0][-2:] == ["--detach", variables["REVISION"]]
    invoked = [(args, kw) for args, kw in calls if "env" in kw]
    assert any("--reinstall-package" in call for call, _ in calls)
    preflight, options = invoked.pop(0)
    assert options.get("input") is None and "HF_TOKEN" not in options["env"]
    assert "TURN_MAX_RSS_GIB" not in options["env"]
    assert "TURN_MAX_RSS_GIB" not in os.environ
    compile(preflight[preflight.index("-c") + 1], "preflight", "exec")
    twice = stage in ("cpu-smoke", "tpu-smoke", "diagnostics")
    assert len(invoked) == (2 if twice else 1)
    if stage == "diagnostics":
        assert preflight[-2] == "diagnostics"
        assert all(kw["env"]["JAX_PLATFORMS"] == "cpu" for _, kw in invoked)
    for args, kw in invoked:
        assert sentinel not in repr(args)
        assert "HF_TOKEN" not in kw["env"]
        assert (kw.get("input") == sentinel) == stage.startswith("data")
        tpu = stage.startswith(("tpu", "teacher", "features"))
        assert (kw["env"]["JAX_PLATFORMS"] == "tpu,cpu") == tpu
        nested = stage in (
            "tpu-extend",
            "tpu-research",
            "tpu-challenge",
            "tpu-expand",
            "tpu-tuning",
            "tpu-finalist",
            "tpu-all-pilot",
            "tpu-all-train",
            "tpu-all-prelabel",
            "tpu-all-cache",
            "tpu-all-eval",
        )
        assert kw["env"].get("TURN_MAX_RSS_GIB") == ("35" if nested else None)
        module = {
            "data-all": "all_corpora",
            "tpu-all-prelabel": "prelabel",
            "tpu-all-cache": "all_cache",
            "tpu-all-eval": "all_eval",
            "data-expansion": "expansion",
            "tpu-expand": "expand_cache",
            "tpu-tuning": "tuning",
            "tpu-finalist": "finalist",
        }.get(stage)
        if module:
            assert preflight[-1] == module
            assert args[3:6] == [
                f"examples.turn_detection.{module}",
                "--root",
                str(root),
            ]
        if stage == "tpu-all-eval":
            assert args[6:] == [
                "--run",
                "one-epoch",
                "--revision",
                variables["REVISION"],
            ]
        if stage == "tpu-all-prelabel":
            assert args[6:] == [
                "--runtime-sha256",
                "b" * 64,
                "--through-batch",
                "1",
            ]
            assert not any("transformers==5.19.0" in call for call, _ in calls)
        if stage == "tpu-all-cache":
            assert args[-4:] == [
                "--runtime-sha256",
                "b" * 64,
                "--max-recordings",
                "1",
            ]
            assert any("transformers==5.19.0" in call for call, _ in calls)
        if stage in ("tpu-all-pilot", "tpu-all-train"):
            assert preflight[-1] == "train"
            assert args[2] == "-c" and "series.invoke" in args[3]
            compile(args[3], "launcher", "exec")
            pilot = stage == "tpu-all-pilot"
            data = root / ("datasets/full" if pilot else "datasets/all/full")
            assert args[4:13] == [
                "train",
                "--mode",
                "full",
                "--platform",
                "tpu",
                "--model",
                str(variables["MODEL"]),
                "--data",
                str(data),
            ]
            assert args[13] == "--output"
            if pilot:
                assert Path(args[14]).parent == root / "runs"
                assert Path(args[14]).name.startswith("full-pilot-r4-")
            else:
                assert Path(args[14]) == root / "checkpoints/full-all/one-epoch"
            assert args[15:] == [
                "--block-mib",
                "1024",
                "--rows",
                "4",
                "--checkpoint-every",
                "1000",
                "--epochs",
                "1",
                "--trace-phases",
                "--max-steps",
                "3" if pilot else "2",
            ]
        if stage == "tpu-expand":
            assert args[-4:] == [
                "--runtime-sha256",
                "b" * 64,
                "--output",
                str(tmp_path / "expanded"),
            ]
        if stage in ("tpu-tuning", "tpu-finalist"):
            assert args[6:] == [
                "--revision",
                variables["REVISION"],
                "--trial",
                "attention64",
                "--trial",
                "conv64",
            ] + (["--qat"] if stage == "tpu-finalist" else [])
        assert ("--runtime" in args) == stage.startswith("teacher")
        if stage.startswith("teacher"):
            runtime = root / "models/tpu_teacher-bbbbbbbbbbbb.zip"
            assert args[args.index("--runtime") + 1] == str(runtime)
        if stage.startswith(("teacher", "features")):
            assert args[args.index("--runtime-sha256") + 1] == "b" * 64
        if stage == "tpu-challenge":
            assert args[args.index("--challenge-sha256") + 1] == "b" * 64
        if stage == "data-all":
            assert args[-4:] == ["--sources", "all", "--max-batches", "1"]
            assert kw["env"]["HF_HUB_DISABLE_PROGRESS_BARS"] == "1"
            assert "HF_HUB_OFFLINE" not in kw["env"]
        elif stage == "data-expansion":
            assert args[-4:] == ["--count", "24", "--seed", "61"]
            assert "HF_HUB_OFFLINE" not in kw["env"]
        elif stage.startswith("data-"):
            assert (
                args[args.index("examples.turn_detection.extra_corpora") + 1]
                == stage.split("-")[1]
            )
            assert "--count" in args and "--seed" in args
            assert "HF_HUB_OFFLINE" not in kw["env"]
        elif stage == "data":
            compile(args[args.index("-c") + 1], "data", "exec")
        else:
            assert kw["env"]["HF_HUB_OFFLINE"] == "1"
        assert ("--test" in args) == (stage == "tpu-test")
        assert ("--limit" in args) == (
            stage in ("features-smoke", "teacher-smoke")
        )
        assert ("--trace-phases" in args) == (
            stage in ("tpu-probe", "tpu-all-pilot", "tpu-all-train")
        )
        if stage == "tpu-probe":
            assert args[-3:] == ["--trace-phases", "--max-steps", "2"]
        if stage == "cpu-smoke":
            assert "--smoke" in args and str(root) not in repr(args)

    captured = capsys.readouterr().out
    assert sentinel not in captured
    assert ("progress\ndetail\n" in captured) == (not stage.startswith("data"))
    logs = list((root / "runs").glob("*.log"))
    if (
        stage.startswith(("teacher", "features", "tpu"))
        and stage != "tpu-smoke"
    ):
        (log,) = logs
        assert log.name.startswith(stage + "-")
        assert log.read_text(encoding="utf-8") == "progress\ndetail\n" * 2
    else:
        assert not logs
    if stage == "teacher-smoke":
        with pytest.raises(subprocess.CalledProcessError) as failure:
            variables["run"]("--fail")
        assert failure.value.returncode == 7
        assert logs[0].read_text(encoding="utf-8") == "progress\ndetail\n" * 3

    if stage == "data":
        raw = variables["RAW"]
        path = raw / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        del manifest["shared_microphones"]
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with pytest.raises(ValueError, match="microphone-disjoint"):
            variables["check_split"](raw)
        manifest["shared_microphones"] = {}
        for row in manifest["sessions"].values():
            if row["speakers"][0] == "test0":
                row["speakers"][0] = "train0"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with pytest.raises(ValueError, match="microphone-disjoint"):
            variables["check_split"](raw)


def test_full_train_controls(tmp_path: Path) -> None:
    """Isolate pilot runs, resume the named schedule and gate test access."""
    cells = _cells()
    settings = cells[0].replace(
        'STAGE = "cpu-smoke"', 'STAGE = "tpu-all-train"'
    )
    with pytest.raises(ValueError, match="run name"):
        # pylint: disable-next=exec-used
        exec(settings.replace("one-epoch", "../bad"), {})
    commands: list[tuple[str, ...]] = []
    variables: dict[str, Any] = {
        "run": lambda *args: commands.append(tuple(map(str, args)))
    }
    # pylint: disable-next=exec-used
    exec(settings, variables)
    variables.update(ROOT=tmp_path, ALL_ACTION="train", ALL_ROWS=8)

    def launch() -> tuple[str, ...]:
        # pylint: disable-next=exec-used
        exec(cells[-2], variables)
        return commands.pop()

    train = launch()
    assert train[train.index("--rows") + 1] == "8"
    assert "--max-steps" not in train and "--test" not in train
    variables["ALL_ACTION"] = "test"
    with pytest.raises(RuntimeError, match="before testing"):
        launch()
    directory = tmp_path / "checkpoints/full-all/one-epoch"
    directory.mkdir(parents=True)
    (directory / "selected.json").touch()
    assert launch() == (*train, "--test")
    variables["STAGE"] = "tpu-all-eval"
    with pytest.raises(RuntimeError, match="ALL_ACTION=test"):
        launch()
    variables["STAGE"] = "tpu-all-pilot"
    first, second = launch(), launch()
    assert first != second
    assert first[-2:] == ("--max-steps", "3")
    assert "full-pilot-r8-" in first[first.index("--output") + 1]
    variables.update(STAGE="tpu-all-cache", ALL_CACHE_RECORDINGS=0)
    default = launch()
    assert "--max-recordings" not in default and "--prelabels" not in default
    variables["ALL_PRELABELS"] = True
    assert launch() == (*default, "--prelabels")
    variables.update(STAGE="tpu-all-prelabel", ALL_THROUGH_BATCH=12)
    assert launch()[-2:] == ("--through-batch", "12")


@pytest.mark.parametrize(
    "stage,setting,value",
    [
        ("tpu-all-prelabel", "ALL_THROUGH_BATCH", "0"),
        ("tpu-all-prelabel", "ALL_THROUGH_BATCH", "True"),
        ("tpu-all-cache", "ALL_PRELABELS", '"False"'),
    ],
)
def test_prelabel_guards(stage: str, setting: str, value: str) -> None:
    """Reject ambiguous prelabel controls before installing or mounting."""
    source = _cells()[0].replace("cpu-smoke", stage, 1)
    default = "1" if setting == "ALL_THROUGH_BATCH" else "False"
    source = source.replace(f"{setting} = {default}", f"{setting} = {value}")
    with pytest.raises(ValueError, match=setting):
        # pylint: disable-next=exec-used
        exec(source, {})
