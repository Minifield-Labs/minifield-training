"""Full image and language SFT with the original LoRA residual held fixed."""

import jax
import jax.numpy as jnp
import numpy as np

from examples.skycua import learn
from minifield_training.kernels import types
from minifield_training.models.d1_omni import vision
from minifield_training.optimizers import adafactor

_BACKBONE = "backbone."


def split(
    params: types.Parameters,
) -> tuple[types.Parameters, types.Parameters]:
    """Separate the learned backbone masters from the original policy layout."""
    return (
        types.slice_parameters(params, _BACKBONE),
        {k: v for k, v in params.items() if not k.startswith(_BACKBONE)},
    )


def _partition(
    policy: types.Parameters,
) -> tuple[types.Parameters, types.Parameters]:
    fixed = {k: v for k, v in policy.items() if learn.is_adapter(k)}
    heads = {k: v for k, v in policy.items() if k not in fixed}
    if not fixed or not heads:
        raise ValueError("Expected the parent LoRA and decision heads")
    return fixed, heads


def _state(
    body: adafactor.State, policy: types.Parameters, slots: object
) -> learn.State:
    return {
        "params": {_BACKBONE + k: v for k, v in body.params.items()} | policy,
        "opt": {"heads": slots, "rows": body.rows, "columns": body.columns},
    }


@jax.jit
def compute(
    masters: types.Parameters,
) -> tuple[types.Parameters, types.Parameters]:
    """Round only the forward copy of each master to the base precision."""
    image: types.Parameters = {}
    text: types.Parameters = {}
    for k, v in masters.items():
        target = image if k.startswith(vision.PREFIXES) else text
        target[k] = v.astype(jnp.bfloat16)
    return image, text


class Full:
    """Separate the two backward compilations at the projected image tokens."""

    def __init__(self, learner: learn.Learner, encoder: learn.Encoder) -> None:
        self.learner = learner
        self.tower = encoder.tower
        self.encode = encoder.encode
        self.language = jax.jit(
            jax.value_and_grad(self._loss, argnums=(0, 1, 2), has_aux=True)
        )
        self.visual = jax.jit(self._backward)
        self.update = jax.jit(learner.apply, donate_argnums=(0,))

    def initialize(
        self, base: types.Parameters, policy: types.Parameters
    ) -> learn.State:
        """Allocate masters and new moments. Keep the adapter separate."""
        _, heads = _partition(policy)
        if any(k.startswith(vision.PREFIXES) for k in policy):
            raise ValueError(
                "Expected only language adapters and decision heads"
            )
        masters = {k: v.astype(jnp.float32) for k, v in base.items()}
        return _state(
            adafactor.initialize(masters, fp32=True),
            policy,
            self.learner.tx.init(heads),
        )

    def _loss(
        self,
        heads: types.Parameters,
        base: types.Parameters,
        features: jax.Array,
        fixed: types.Parameters,
        batch: types.DeviceBatch,
    ) -> tuple[jax.Array, types.DeviceBatch]:
        return self.learner.loss(
            heads | fixed, base, dict(batch, images=features)
        )

    def _backward(
        self, image: types.Parameters, pixels: jax.Array, cotangent: jax.Array
    ) -> types.Parameters:
        _, pullback = jax.vjp(
            lambda p: vision.encode(self.tower, p, pixels, trainable=True),
            image,
        )
        result: types.Parameters
        (result,) = pullback(cotangent)
        return result

    def gradient(
        self,
        body: types.Parameters,
        policy: types.Parameters,
        host: types.HostBatch,
    ) -> tuple[types.DeviceBatch, types.Parameters, types.Parameters]:
        """Return metrics, dense backbone gradients and decision gradients."""
        image, text = compute(body)
        fixed, heads = _partition(policy)
        pixels = jax.device_put(host["pixels"])
        features = self.encode(self.tower, image, pixels)
        (value, terms), (dh, dt, dx) = self.language(
            heads, text, features, fixed, learn.place(host)
        )
        if not np.isfinite(float(value)):
            raise FloatingPointError("Nonfinite SFT loss")
        del text, features
        dt.update(self.visual(image, pixels, dx))
        return terms, dt, dh

    def advance(
        self,
        state: learn.State,
        host: types.HostBatch,
        index: int,
        rate: jax.Array,
    ) -> tuple[learn.State, types.DeviceBatch]:
        """Update all weights and keep both optimizer states resumable."""
        body, policy = split(state["params"])
        fixed, heads = _partition(policy)
        terms, grads, dh = self.gradient(body, policy, host)
        slots = state["opt"]
        updated, terms = self.update(
            {"params": heads, "opt": slots["heads"]}, dh, terms
        )
        weights = adafactor.advance(
            adafactor.State(body, slots["rows"], slots["columns"]),
            grads,
            index,
            rate,
            self.learner.recipe.seed,
            consume_gradients=True,
        )
        if not np.isfinite(float(terms["grad"])):
            raise FloatingPointError("Nonfinite decision gradients")
        return _state(weights, updated["params"] | fixed, updated["opt"]), terms
