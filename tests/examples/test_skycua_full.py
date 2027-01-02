"""Micro-model checks for full SFT and paired retention metrics."""

from pathlib import Path
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from examples.skycua import full
from examples.skycua import learn
from examples.skycua import persist
from examples.skycua import policy
from examples.skycua import records
from examples.skycua import retention
from examples.skycua import train
from minifield_training.kernels import types
from minifield_training.models.d1_omni import text
from minifield_training.models.d1_omni import vision


def _fixture() -> tuple[full.Full, learn.State, types.HostBatch]:
    cfg = text.Config(
        hidden=16,
        heads=2,
        kv_heads=1,
        intermediate=24,
        vocab=12,
        layers=("conv", "full_attention"),
        taps=3,
    )
    tower = vision.Config(
        hidden=16, heads=2, kv_heads=1, intermediate=24, projector=32, output=16
    )
    rng = np.random.default_rng(123)

    def weights(shapes: dict[str, tuple[int, ...]]) -> types.Parameters:
        return {
            k: jnp.asarray(
                rng.normal(float("norm.weight" in k), 0.08, shape), jnp.bfloat16
            )
            for k, shape in shapes.items()
        }

    pixels = vision.pack(weights(vision.shapes(tower)))
    base = weights(text.shapes(cfg))
    adapter = policy.init(cfg, jax.random.key(11), rank=2, depth=8)
    for name, value in adapter.items():
        if name.endswith(".lora_B"):
            adapter[name] = jnp.full_like(value, 0.003)
    frame = policy.Layout((1,), (2,), (3,))
    model = learn.Learner(
        cfg, frame, learn.Recipe(rank=2), 20, separate_heads=True
    )
    trainer = full.Full(model, learn.Encoder(tower, pixels))
    state = trainer.initialize(pixels | base, adapter)
    host: types.HostBatch = {
        "pixels": rng.integers(256, size=(1, 32, 64, 3), dtype=np.uint8),
        "ids": np.array([[4, 5, 6]], np.int32),
        "lengths": np.array([3], np.int32),
        "valid": np.array([True]),
        "action": np.array([0], np.int32),
        "point": np.array([[0.15, 0.4]], np.float32),
        "box": np.array([[0.05, 0.2, 0.25, 0.6]], np.float32),
        "end": np.full((1, 2), -1, np.float32),
        "span": np.full((1, 2), -1, np.int32),
        "flags": np.full((1, 3), -1, np.int32),
        **{
            k: np.array([-1], np.int32)
            for k in ("direction", "amount", "key", "handoff")
        },
    }
    return trainer, state, host


def test_prompt_matcher() -> None:
    """A zero residual preserves initial logits and still learns on step one."""
    trainer, state, host = _fixture()
    opt = trainer.learner
    body, heads = policy.split(state["params"])
    pixels, base = full.compute(body)
    batch = learn.Encoder(trainer.tower, pixels)(host)
    model = learn.Learner(
        opt.cfg,
        opt.layout,
        opt.recipe,
        20,
        separate_heads=True,
        match_prompt=True,
    )
    params = heads | policy.init_match(opt.cfg, jax.random.key(2), depth=8)
    before = opt.scores(heads, base, batch)
    initial = model.scores(params, base, batch)
    for name in before:
        np.testing.assert_array_equal(before[name], initial[name])
    first = {"params": params, "opt": model.tx.init(params)}
    second, terms = model.train(first, base, batch)
    assert float(terms["match_grad"]) > 0
    assert bool(jnp.any(second["params"]["match.output"]))
    for _ in range(9):
        second, _ = model.train(second, base, batch)
    updated = model.scores(second["params"], base, batch)
    muted = model.scores(policy.ablate(second["params"], "off"), base, batch)
    assert bool(jnp.any(updated["patch"] != muted["patch"]))
    for name in updated.keys() - {"patch"}:
        np.testing.assert_array_equal(updated[name], muted[name])
    with pytest.raises(ValueError, match="trained"):
        policy.ablate({}, "uniform")


def test_matching_mask() -> None:
    """Ignore suffix tokens, padding and examples with no prompt."""
    eye = jnp.eye(4)
    params = {name: eye for name in policy.MATCH_KEYS}
    patches = jnp.array([[[1.0, 1.0, 1.0, 1.0], [-1.0, -1.0, -1.0, -1.0]]] * 2)
    tokens = jnp.array(
        [[[1.0, 1.0, 1.0, 1.0], [-1.0, -1.0, -1.0, -1.0], [20.0] * 4]] * 2
    )
    live = jnp.arange(3) < jnp.array([2, 0])[:, None, None]
    points = policy.match_prompt(params, patches, tokens, live)
    np.testing.assert_array_equal(points[1], patches[1])
    assert float(points[0, 0, 0]) > 1.5 and float(points[0, 1, 0]) < -1.5
    changed = tokens.at[:, 2].set(-20.0)
    np.testing.assert_array_equal(
        policy.match_prompt(params, patches, changed, live), points
    )
    pooled = policy.ablate(params, "uniform")
    np.testing.assert_array_equal(
        policy.match_prompt(pooled, patches, tokens, live), patches
    )
    assert np.all(
        np.isfinite(
            jax.grad(
                lambda v: policy.match_prompt(params, patches, v, live).sum()
            )(tokens)
        )
    )


def test_full_gradient_and_resume(tmp_path: Path) -> None:
    """Compare split backpropagation with a single differentiated graph."""
    trainer, state, host = _fixture()
    body, params = policy.split(state["params"])
    visual, language = full.compute(body)
    batch = learn.place(host)

    def joint(image: types.Parameters, base: types.Parameters) -> jax.Array:
        features = vision.encode(
            trainer.tower, image, jnp.asarray(host["pixels"]), trainable=True
        )
        return trainer.learner.loss(params, base, dict(batch, images=features))[
            0
        ]

    image_grad, text_grad = jax.jit(jax.grad(joint, (0, 1)))(visual, language)
    _, gradients, heads = trainer.gradient(body, params, host)
    assert not any(".lora_" in k for k in heads)
    assert np.any(np.asarray(heads["action"]))
    expected = image_grad | text_grad
    assert gradients.keys() == expected.keys() == body.keys()
    samples = (
        "model.vision_tower.patchifier.weight",
        "model.multi_modal_projector.linear_2.weight",
        "model.language_model.embed_tokens.weight",
    )
    for k in samples:
        target = np.asarray(expected[k], np.float32)
        actual = np.asarray(gradients[k], np.float32)
        assert np.linalg.norm(actual - target) <= 0.025 * np.linalg.norm(target)
        assert np.any(actual)
    split = trainer.encode(trainer.tower, visual, host["pixels"])
    primal = jax.jit(
        lambda w, p: vision.encode(trainer.tower, w, p, trainable=True)
    )(visual, host["pixels"])
    np.testing.assert_array_equal(split, primal)
    learner = trainer.learner
    control = {
        "params": jax.tree.map(lambda x: x.copy(), params),
        "opt": learner.tx.init(params),
    }
    control, _ = learner.train(control, language, dict(batch, images=split))
    before = {k: np.array(body[k]) for k in samples}
    residual = {k: np.array(v) for k, v in params.items() if ".lora_" in k}
    state, _ = trainer.advance(state, host, 0, jnp.asarray(1e-6))
    masters, after = policy.split(state["params"])
    for k in samples:
        assert masters[k].dtype == jnp.float32
        assert np.any(before[k] != np.asarray(masters[k]))
    for k, v in residual.items():
        np.testing.assert_array_equal(v, after[k])
    assert any(
        np.any(np.asarray(control["params"][k]) != v)
        for k, v in residual.items()
    )
    np.testing.assert_allclose(
        after["action"], control["params"]["action"], atol=1e-7
    )
    identity: dict[str, object] = {"mode": "test-full"}
    path = persist.save(tmp_path, 1, state, identity)
    step, recovered = persist.restore(path, state, identity)
    assert step == 1
    for a, b in zip(
        jax.tree.leaves(state), jax.tree.leaves(recovered), strict=True
    ):
        np.testing.assert_array_equal(a, b)


def test_scale_rechecks_parent_before_new_reference() -> None:
    """A failed parent audit must stop scoring at the new scale."""
    original = learn.Recipe()
    large = original.resized([1152, 768])
    assert original.size == (768, 512)
    assert large.size == (1152, 768)
    with pytest.raises(ValueError, match="aligned"):
        original.resized([1153, 768])
    run = mock.Mock(spec=train.Run, encoder=None, base={})
    review = retention.Review(run, mock.Mock(recipe=large))
    recorded = {
        name: {"all": {"metrics": {"hits": 2}, "screens": [1, 1]}}
        for name in records.STAGES
    }
    audit: dict[str, object] = {
        "scores": {
            name: {"collaboration": {"all": {"hits": 2}}}
            for name in records.STAGES
        },
        "screens": [1, 1],
    }
    with mock.patch.object(
        retention.Review,
        "evaluate",
        autospec=True,
        side_effect=[recorded, {"new": 1}, recorded],
    ) as score:
        assert review.baseline(original, {}, audit) == {"new": 1}
        first, second = score.call_args_list
        assert first.args[0].recipe.size == (768, 512)
        assert second.args[0] is review
        assert first.args[1:] == second.args[1:]
        with pytest.raises(ValueError, match="by screen"):
            review.baseline(original, {}, dict(audit, screens=[2, 0]))
        assert score.call_count == 3


def test_turnover_and_kl() -> None:
    """A flat total can hide two opposite changes. Ignore the padded row."""
    old = retention.Decisions(
        np.log([[0.75, 0.25], [0.5, 0.5], [0.01, 0.99]]),
        np.array([True, False, True]),
        np.array([[0.2, 0.5], [-1, -1], [0.8, 0.2]], np.float32),
    )
    new = retention.Decisions(
        np.log([[0.25, 0.75], [0.5, 0.5], [0.99, 0.01]]),
        np.array([False, True, False]),
        np.array([[0.5, 0.9], [-1, -1], [0.3, 0.9]], np.float32),
    )
    change = retention.Change()
    change.update(old, new, np.array([True, True, False]))
    assert (change.total, change.lost, change.gained, change.changed) == (
        2,
        1,
        1,
        1,
    )
    assert change.points == 1
    np.testing.assert_allclose(change.result()["mean_point_shift"], 0.5)
    np.testing.assert_allclose(change.result()["mean_kl"], np.log(3) / 4)


def test_mismatched_control() -> None:
    """Reject changes in exposure even if both checkpoints have equal counts."""

    def report(mode: str, step: int, seed: int) -> dict[str, object]:
        screens = {"queries": "a", "counts": [1, 1], "hits": [1, 0]}
        scores = {p: {"all": {"screens": screens}} for p in records.STAGES}
        spec = {"mode": mode, "parent": "a", "order_seed": seed}
        return {
            "step": step,
            "identity": {"continuation": spec},
            "scores": scores,
        }

    parent = report("full", 0, 4)
    trained = report("full", 5, 4)
    with pytest.raises(ValueError, match="order"):
        retention.paired(parent, report("lora", 5, 5), trained)
    with pytest.raises(ValueError, match="matched"):
        retention.paired(parent, report("lora", 3, 4), trained)
    measured = retention.paired(parent, report("lora", 5, 4), trained)
    assert measured["step"] == 5


def test_scale_contrast() -> None:
    """Hold visits and method fixed, even with a different prediction grid."""
    screens = {"queries": "a", "counts": [1, 1], "hits": [0, 1]}
    scores = {p: {"all": {"screens": screens}} for p in records.STAGES}
    run = {"width": 768, "height": 512, "seed": 1}
    control: dict[str, object] = {
        "identity": {"recipe": run},
        "step": 5,
        "scores": scores,
    }
    high = dict(control, identity={"recipe": run, "score_size": [1152, 768]})
    result = retention.scale(control, high)
    assert result["candidate"] == {"train": [768, 512], "score": [1152, 768]}
    changed = dict(run, width=1152, height=768)
    result = retention.scale(high, dict(high, identity={"recipe": changed}))
    assert result["candidate"] == {"train": [1152, 768], "score": [1152, 768]}
    with pytest.raises(ValueError, match="matched"):
        retention.scale(control, dict(high, step=6))
    with pytest.raises(ValueError, match="matched"):
        changed["seed"] = 2
        retention.scale(control, dict(high, identity={"recipe": changed}))
    match = {"recipe": run, "matcher": "four-head-v1"}
    learned = dict(control, identity=match)
    pooled = dict(control, identity=dict(match, ablate="uniform"))
    assert retention.matcher(control, learned)["control"] == "unchanged"
    assert retention.matcher(pooled, learned)["control"] == "uniform"
    with pytest.raises(ValueError, match="matched"):
        retention.matcher(high, learned)
    with pytest.raises(ValueError, match="matched"):
        retention.matcher(learned, learned)
