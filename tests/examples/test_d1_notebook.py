"""Run every Colab stage against isolated synthetic setup boundaries."""

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest

_NOTEBOOK = (
    Path(__file__).resolve().parents[2]
    / "examples/colab_d1_turn_detection.ipynb"
)
_STAGES = [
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
]


def _cells() -> list[str]:
    notebook = json.loads(_NOTEBOOK.read_text(encoding="utf-8"))
    assert not notebook["metadata"].get("accelerator")
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert all(not cell["outputs"] for cell in code)
    return ["".join(cell["source"]) for cell in code]


def _execute(source: str, variables: dict[str, Any]) -> None:
    # pylint: disable-next=exec-used
    exec(compile(source, "d1-notebook", "exec"), variables)


def _settings(
    stage: str, host: Path | None = None, /, **changes: object
) -> dict[str, Any]:
    source = _cells()[0]
    if host is not None:
        source = source.replace('Path("/content")', f"Path({str(host)!r})")
    for name, value in {"STAGE": stage, **changes}.items():
        prefix = f"{name} = "
        line = next(s for s in source.splitlines() if s.startswith(prefix))
        source = source.replace(line, f"{prefix}{value!r}")
    variables: dict[str, Any] = {}
    _execute(source, variables)
    return variables


def _commands(variables: dict[str, Any]) -> list[tuple[str, ...]]:
    commands: list[tuple[str, ...]] = []
    variables["run"] = lambda *args: commands.append(tuple(map(str, args)))
    _execute(_cells()[-2], variables)
    return commands


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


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
    _write(root / "datasets/raw/manifest.json", manifest)
    _write(root / "datasets/features/manifest.json", paths)
    smoke = {f"{name}/{name}0.npz": "fixture" for name in counts}
    _write(root / "runs/smoke/teacher-labels/manifest.json", smoke)


def _summary(cell: str, variables: dict[str, Any]) -> None:
    """Verify saved JSON reports without loading the training environment."""
    stage = variables["STAGE"]
    root = variables["ROOT"]
    extra = variables["EXTRA"]
    blocks: list[str] = []

    def capture(data: dict[str, str], *, raw: bool) -> None:
        assert raw and len(data["text/plain"]) < 450
        blocks.append(data["text/plain"])

    variables["display"] = capture
    if stage in ("replay", "tpu-research"):
        directory = root / "evaluations/replay"
        actions = {
            f"{action}/{metric}": 5
            for action in [
                "wait",
                "listen",
                "ignore",
                "stop",
                "continue",
                "prepare",
                "discard",
                "respond",
            ]
            for metric in ("matched", "missed", "extra")
        }
        actions.update(early_responses=1, stopped_on_ack=2)
        for run in "AB":
            for suffix, f1 in (("", 0.75), ("-decoded", 0.72)):
                agreement = dict(accuracy=0.93, macro_f1=f1)
                _write(
                    directory / f"{run}{suffix}.json",
                    dict(actions=actions, agreement=agreement),
                )
        if stage == "tpu-research":
            _write(root / "evaluations/comparison/summary.json", ["Measured"])
        _execute(cell, variables)
        assert "Stopped on ack 2" in blocks[0]
        assert "Macro F1 0.75000" in blocks[1]
        if stage == "tpu-research":
            assert blocks[2:] == ["Measured"]
        else:
            assert len(blocks) == 4
            assert "B vs decoded teacher" in blocks[3]
            assert "Macro F1 0.72000" in blocks[3]
        return
    if stage == "data-probe":
        _write(
            extra / "probe.json",
            {"turn": dict(revision="pin", items=[], schema={"channels": 2})},
        )
        expected = "turn pin 0 items"
    elif stage == "data-sample":
        _write(
            extra / "raw/manifest.json",
            dict(source_counts={"turn": 1}, skipped={}),
        )
        expected = "{'turn': 1} skipped {}"
    elif stage == "data-inventory":
        cohort = dict(tasks=3, interruptions=2, backchannels=1, counts={})
        stats = dict.fromkeys(("all", "current", "remaining"), cohort)
        _write(extra / "inventory/summary.json", {**stats, "ranking": []})
        expected = "turn all tasks 3 interruptions 2 backchannels 1"
    elif stage == "data-realign":
        fields = [
            "class_before",
            "class_after",
            "changed_steps",
            "late_removed",
            "moved",
            "dropped",
            "added",
            "selected",
        ]
        _write(extra / "onsets/manifest.json", dict.fromkeys(fields, 5))
        expected = "class_before 5"
    elif stage == "data-challenge":
        info = dict(
            pool=46, selected=12, cues={}, eligible={}, items=["secret-id"]
        )
        data = dict(
            strata={"competitive": info},
            unique_speakers=24,
            prior_speakers=0,
            repeated_speakers=0,
        )
        path = extra.parent / "challenge/raw/manifest.json"
        _write(path, {"challenge": data})
        expected = "competitive pool 46"
    elif stage == "tpu-challenge":
        expected = "Challenge recall"
        _write(root / "evaluations/challenge/summary.json", [expected])
    elif stage in ("tpu-test", "tpu-train"):
        _scores(cell, variables, blocks)
        return
    else:
        _execute(cell, variables)
        assert not blocks
        return
    _execute(cell, variables)
    assert blocks[0] == expected
    assert "secret-id" not in str(blocks) and "credential" not in str(blocks)


def _scores(cell: str, variables: dict[str, Any], blocks: list[str]) -> None:
    stage = variables["STAGE"]
    directory = variables["OUTPUT"] / "evaluations"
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
        _write(directory / f"{name}.json", saved)
    _execute(cell, variables)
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


def test_revision_field_requires_full_commit() -> None:
    """Admit a lowercase commit and reject unsafe paths and loose Git refs."""
    settings = _cells()[0]
    revision = next(
        s for s in settings.splitlines() if s.startswith("REVISION = ")
    )
    assert revision.endswith('# @param {type:"string"}')
    stage = next(s for s in settings.splitlines() if s.startswith("STAGE = "))
    assert stage.startswith('STAGE = "cpu-smoke"')
    assert json.loads(stage.split("# @param ")[1]) == _STAGES
    valid = "0123456789abcdef" * 2 + "01234567"
    values = _settings("cpu-smoke", REVISION=valid)
    assert values["CHECKOUT"].name == f"d1-source-{valid}"
    assert values["STAGES"] == set(_STAGES)
    for bad in ("../main", valid[:-1], valid + "0", valid.upper(), "g" * 40):
        with pytest.raises(ValueError, match="pinned revision"):
            _settings("cpu-smoke", REVISION=bad)


@pytest.mark.parametrize("existing", [False, True])
def test_invalid_checkout(tmp_path: Path, existing: bool) -> None:
    """Discard failed staging and preserve local edits on reuse."""
    variables = _settings("cpu-smoke", tmp_path)
    checkout = variables["CHECKOUT"]
    if existing:
        checkout.mkdir()
        (checkout / "local").touch()
    outputs = [variables["REVISION"], b"?? local"] if existing else ["wrong"]
    error = "unmodified checkout" if existing else "source revision"
    with (
        mock.patch.object(subprocess, "run") as run,
        mock.patch.object(subprocess, "check_output", side_effect=outputs),
        pytest.raises(RuntimeError, match=error),
    ):
        _execute(_cells()[1], variables)
    if existing:
        run.assert_not_called()
        assert (checkout / "local").is_file()
    else:
        assert not list(tmp_path.iterdir())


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
    with pytest.raises(ValueError, match="distinct trial"):
        _settings("tpu-tuning", TUNING_TRIALS=names)


@pytest.mark.parametrize(
    ("stage", "flag"),
    [("tpu-tuning", "--probe-only"), ("tpu-finalist", "--qat")],
)
def test_expanded_trials(tmp_path: Path, stage: str, flag: str) -> None:
    """Preserve the ordered trial list and scope probes to training."""
    names = (
        "conv64, attention64, all256, all128, lr32, rare32, expanded32, "
        "expanded-rare32"
    )
    variables = _settings(
        stage, tmp_path, TUNING_TRIALS=names, TUNING_PROBE_ONLY=True
    )
    commands = _commands(variables)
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
    commands = _commands({"STAGE": "diagnostics", "ROOT": tmp_path})
    output = capsys.readouterr().out
    root = ("--root", str(tmp_path))
    cues = ("-m", "examples.turn_detection.cue_timing", *root)
    pairs = ("-m", "examples.turn_detection.paired_external", *root)
    comparisons = [
        "--pair",
        "B",
        "E",
        "--pair",
        "int4",
        "qat-int4",
        "--pair",
        "bf16",
        "int8",
    ]
    assert commands[:2] == [cues, (*pairs, *comparisons, "--save")]
    if receipts == 4:
        assert not output
        variants = [
            arg for name in names for arg in ("--variant", f"finalist-{name}")
        ]
        assert commands[2:] == [
            (*cues, *variants),
            (*pairs, "--pair", "E", "finalist-native", "--save"),
        ]
    else:
        assert len(commands) == 2
        assert output.strip() == (
            "Primary diagnostics ran. Missing finalist receipts for "
            + ", ".join(names[receipts:])
        )


def _full_train(
    args: list[str], env: dict[str, str], pilot: bool, root: Path
) -> None:
    """Run the inline launcher through series.invoke up to its child process."""
    assert args[2] == "-c"
    with (
        mock.patch.dict(os.environ, env, clear=True),
        mock.patch.object(sys, "argv", ["-c", *args[4:]]),
        mock.patch.object(sys, "executable", args[0]),
        mock.patch.object(subprocess, "Popen") as start,
    ):
        child = start.return_value.__enter__.return_value
        child.poll.return_value = 0
        child.returncode = 0
        _execute(args[3], {"__name__": "__main__"})
    data = root / ("datasets/full" if pilot else "datasets/all/full")
    output = root / "checkpoints/full-all/one-epoch"
    if pilot:
        (output,) = (root / "runs").glob("full-pilot-r4-*")
        assert output.is_dir()
    schedule = [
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
    ]
    start.assert_called_once_with(
        [
            args[0],
            "-u",
            "-m",
            "examples.turn_detection.train",
            "--mode",
            "full",
            "--platform",
            "tpu",
            "--model",
            str(root / "models/d1-omni"),
            "--data",
            str(data),
            "--output",
            str(output),
            *schedule,
            "3" if pilot else "2",
        ]
    )


def _dispatch(
    stage: str,
    args: list[str],
    env: dict[str, str],
    module: str,
    variables: dict[str, Any],
) -> None:
    root = variables["ROOT"]
    runtime = "b" * 64
    revision = variables["REVISION"]
    assert ("--test" in args) == (stage == "tpu-test")
    assert ("--limit" in args) == (stage in ("features-smoke", "teacher-smoke"))
    assert ("--trace-phases" in args) == (
        stage in ("tpu-probe", "tpu-all-pilot", "tpu-all-train")
    )
    assert ("--runtime" in args) == stage.startswith("teacher")
    if stage in ("tpu-all-pilot", "tpu-all-train"):
        assert module == "train"
        _full_train(args, env, stage == "tpu-all-pilot", root)
        return
    if stage == "data":
        assert args[2] == "-c"
        assert args[4:] == [
            str(root / "models/d1-omni"),
            str(root / "datasets/raw"),
        ]
        compile(args[3], "data", "exec")
        return
    assert args[2] == "-m" and args[3].startswith("examples.turn_detection.")
    target = args[3].removeprefix("examples.turn_detection.")
    if stage == "diagnostics":
        assert target in ("cue_timing", "paired_external")
    elif stage == "parity":
        assert target == "verify"
    elif stage in ("cpu-smoke", "tpu-smoke"):
        assert target == "train" and "--smoke" in args
        assert str(root) not in repr(args)
    elif stage.startswith(("teacher", "features")):
        assert target == "prepare" and args[4] == stage.split("-")[0]
        assert args[args.index("--runtime-sha256") + 1] == runtime
        if stage.startswith("teacher"):
            archive = root / "models/tpu_teacher-bbbbbbbbbbbb.zip"
            assert args[args.index("--runtime") + 1] == str(archive)
    elif stage in ("tpu-probe", "tpu-train", "tpu-test"):
        assert target == "train"
        if stage == "tpu-probe":
            assert args[-3:] == ["--trace-phases", "--max-steps", "2"]
    elif stage == "tpu-extend":
        assert target == "series"
    elif stage in ("replay", "tpu-research", "tpu-challenge"):
        assert target == "research"
        if stage == "replay":
            assert args[-1] == "--replay-only"
        else:
            flag = (
                "--challenge-sha256"
                if stage == "tpu-challenge"
                else "--runtime-sha256"
            )
            assert args[-2:] == [flag, runtime]
    elif stage.startswith("data-") and stage not in {
        "data-all",
        "data-expansion",
    }:
        assert target == "extra_corpora"
        assert args[4] == stage.removeprefix("data-")
        assert args[-4:] == ["--count", "12", "--seed", "43"]
    else:
        assert module == target
        assert args[4:6] == ["--root", str(root)]
        tail = args[6:]
        if stage == "data-all":
            assert target == "all_corpora"
            assert tail == ["--sources", "all", "--max-batches", "1"]
            assert env["HF_HUB_DISABLE_PROGRESS_BARS"] == "1"
        elif stage == "data-expansion":
            assert target == "expansion"
            assert tail == ["--count", "24", "--seed", "61"]
        elif stage == "tpu-all-eval":
            assert target == "all_eval"
            assert tail == ["--run", "one-epoch", "--revision", revision]
        elif stage in ("tpu-tuning", "tpu-finalist"):
            assert target == stage.removeprefix("tpu-")
            trials = ["--trial", "attention64", "--trial", "conv64"]
            if stage == "tpu-finalist":
                trials.append("--qat")
            assert tail == ["--revision", revision, *trials]
        else:
            assert tail[:2] == ["--runtime-sha256", runtime]
            if stage == "tpu-all-prelabel":
                assert target == "prelabel"
                assert tail[2:] == ["--through-batch", "1"]
            elif stage == "tpu-all-cache":
                assert target == "all_cache"
                assert tail[2:] == ["--max-recordings", "1"]
            else:
                assert stage == "tpu-expand" and target == "expand_cache"
                output = variables["HOST"] / "expanded"
                assert tail[2:] == ["--output", str(output)]


@pytest.mark.parametrize("stage", _STAGES)
def test_stage_boundaries(
    stage: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Exercise the notebook's control flow without Drive, network or jobs."""
    _, *stages = _cells()
    variables = _settings(stage, tmp_path, RUNTIME_SHA256="b" * 64)
    assert variables["STAGE"] == stage and variables["HOST"] == tmp_path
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
    secret = mock.Mock(return_value=sentinel)
    colab = SimpleNamespace(drive=None, userdata=SimpleNamespace(get=secret))
    monkeypatch.setitem(sys.modules, "google", SimpleNamespace(colab=colab))
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    monkeypatch.setenv("HF_TOKEN", "ambient")
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TURN_MAX_RSS_GIB", raising=False)
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def capture(command: list[object], **kwargs: Any) -> None:
        assert sentinel not in repr(command)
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
    for cell in stages:
        _execute(cell, variables)
    _summary(summary, variables)
    data = stage.startswith("data")
    if data:
        secret.assert_called_once_with("HF_TOKEN")
    else:
        secret.assert_not_called()
    revision = variables["REVISION"]
    repo = "https://github.com/Minifield-Labs/minifield-training.git"
    assert [cmd for cmd, _ in calls[:3]] == [
        ["git", "init"],
        ["git", "fetch", "--depth=1", "--no-tags", repo, revision],
        ["git", "checkout", "--detach", revision],
    ]
    assert variables["CHECKOUT"].is_dir()
    (install,) = [cmd for cmd, _ in calls if "--reinstall-package" in cmd]
    if stage == "tpu-all-prelabel":
        assert all("transformers==5.19.0" not in cmd for cmd, _ in calls)
    elif stage == "tpu-all-cache":
        assert "transformers==5.19.0" in install
    (preflight, options), *invoked = [
        (args, kw) for args, kw in calls if "env" in kw
    ]
    assert options.get("input") is None and "HF_TOKEN" not in options["env"]
    assert "TURN_MAX_RSS_GIB" not in options["env"]
    assert "TURN_MAX_RSS_GIB" not in os.environ
    assert preflight[-2] == stage.split("-")[0]
    compile(preflight[preflight.index("-c") + 1], "preflight", "exec")
    twice = stage in ("cpu-smoke", "tpu-smoke", "diagnostics")
    assert len(invoked) == (2 if twice else 1)
    tpu = stage.startswith(("tpu", "teacher", "features"))
    guarded = stage.startswith("tpu-all-") or stage in (
        "tpu-extend",
        "tpu-research",
        "tpu-challenge",
        "tpu-expand",
        "tpu-tuning",
        "tpu-finalist",
    )
    for args, kw in invoked:
        env = kw["env"]
        assert "HF_TOKEN" not in env and sentinel not in repr(env)
        assert kw.get("input") == (sentinel if data else None)
        assert env["JAX_PLATFORMS"] == ("tpu,cpu" if tpu else "cpu")
        assert env.get("TURN_MAX_RSS_GIB") == ("35" if guarded else None)
        assert env.get("HF_HUB_OFFLINE") == (None if data else "1")
        _dispatch(stage, args, env, preflight[-1], variables)

    captured = capsys.readouterr().out
    assert sentinel not in captured
    assert ("progress\ndetail\n" in captured) == (not data)
    logs = list((root / "runs").glob("*.log"))
    if tpu and stage != "tpu-smoke":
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
        _write(path, manifest)
        with pytest.raises(ValueError, match="microphone-disjoint"):
            variables["check_split"](raw)
        manifest["shared_microphones"] = {}
        for row in manifest["sessions"].values():
            if row["speakers"][0] == "test0":
                row["speakers"][0] = "train0"
        _write(path, manifest)
        with pytest.raises(ValueError, match="microphone-disjoint"):
            variables["check_split"](raw)


def test_full_train_controls(tmp_path: Path) -> None:
    """Isolate pilot runs, resume the named schedule and gate test access."""
    with pytest.raises(ValueError, match="run name"):
        _settings("tpu-all-train", ALL_RUN="../bad")
    variables = _settings(
        "tpu-all-train", tmp_path, ALL_ACTION="train", ALL_ROWS=8
    )

    def launch() -> tuple[str, ...]:
        commands = _commands(variables)
        assert len(commands) == 1
        return commands[0]

    train = launch()
    assert train[train.index("--rows") + 1] == "8"
    assert "--max-steps" not in train and "--test" not in train
    variables["ALL_ACTION"] = "test"
    with pytest.raises(RuntimeError, match="before testing"):
        launch()
    directory = variables["ROOT"] / "checkpoints/full-all/one-epoch"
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
        ("tpu-all-prelabel", "ALL_THROUGH_BATCH", 0),
        ("tpu-all-prelabel", "ALL_THROUGH_BATCH", True),
        ("tpu-all-cache", "ALL_PRELABELS", "False"),
    ],
)
def test_prelabel_guards(stage: str, setting: str, value: object) -> None:
    """Reject ambiguous prelabel controls before installing or mounting."""
    with pytest.raises(ValueError, match=setting):
        _settings(stage, **{setting: value})
