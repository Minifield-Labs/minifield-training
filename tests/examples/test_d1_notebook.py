"""Run every Colab stage against isolated synthetic setup boundaries."""

import json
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
    ),
)
def test_stage_boundaries(
    stage: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
    root = variables["ROOT"]
    root.mkdir(parents=True)
    (root / "teacher-manifest.sha256").write_text("a" * 64, encoding="utf-8")
    if stage == "tpu-test":
        adapter = variables["OUTPUT"] / "adapter"
        adapter.mkdir(parents=True)
        (adapter / "model.safetensors").touch()
    sentinel = "synthetic-credential"
    colab = SimpleNamespace(drive=None, userdata={"HF_TOKEN": sentinel})
    monkeypatch.setitem(sys.modules, "google", SimpleNamespace(colab=colab))
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    monkeypatch.setenv("HF_TOKEN", "ambient")
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def capture(command: list[object], **kwargs: Any) -> None:
        calls.append((list(map(str, command)), kwargs))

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
    for cell in [setup, *stages]:
        # pylint: disable-next=exec-used
        exec(compile(cell, "colab", "exec"), variables)
    assert "--no-checkout" in calls[0][0]
    assert calls[1][0][-2:] == ["--detach", variables["REVISION"]]
    invoked = [(args, kw) for args, kw in calls if "env" in kw]
    assert len(invoked) == (2 if stage in ("cpu-smoke", "tpu-smoke") else 1)
    for args, kw in invoked:
        assert sentinel not in repr(args)
        assert "HF_TOKEN" not in kw["env"]
        assert (kw["input"] == sentinel) == (stage == "data")
        assert (kw["env"]["JAX_PLATFORMS"] == "tpu") == stage.startswith("tpu")
        if stage == "data":
            compile(args[args.index("-c") + 1], "data", "exec")
        else:
            assert kw["env"]["HF_HUB_OFFLINE"] == "1"
        assert ("--test" in args) == (stage == "tpu-test")
        assert ("--limit" in args) == (
            stage in ("features-smoke", "teacher-smoke")
        )
        if stage == "tpu-probe":
            assert args[-2:] == ["--max-steps", "2"]
        if stage == "cpu-smoke":
            assert "--smoke" in args and str(root) not in repr(args)
