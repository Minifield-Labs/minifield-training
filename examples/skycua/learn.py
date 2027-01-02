"""Single-chip D1 optimizer and validation functions with a shared forward."""

from collections.abc import Callable, Sequence
import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
import optax  # type: ignore[import-untyped]

from examples.skycua import objective
from examples.skycua import policy
from minifield_training.kernels import types
from minifield_training.models.d1_omni import text
from minifield_training.models.d1_omni import vision


@dataclasses.dataclass(frozen=True)
class Recipe:
    """Everything needed to reconstruct a shuffled optimizer trajectory."""

    batch_size: int = 8
    height: int = 512
    width: int = 768
    length: int = 224
    seed: int = 401
    rank: int = 32
    rate: float = 8e-5

    def __post_init__(self) -> None:
        if min(self.batch_size, self.length, self.rank) < 1:
            raise ValueError("Invalid training dimensions")
        policy.validate_canvas(self.width, self.height)
        if not 0 < self.rate < 1:
            raise ValueError("Invalid learning rate")

    @property
    def size(self) -> tuple[int, int]:
        """Return the landscape canvas as width and height."""
        return self.width, self.height

    def resized(self, size: Sequence[int] | None) -> "Recipe":
        """Change only the landscape dimensions. The loader handles rotation."""
        if size is None:
            return self
        width, height = size
        return dataclasses.replace(self, width=width, height=height)


type State = dict[str, Any]


class Learner:
    """Keep frozen weights as explicit arguments to every compiled kernel."""

    def __init__(
        self,
        cfg: text.Config,
        layout: policy.Layout,
        recipe: Recipe,
        steps: int,
        *,
        separate_heads: bool = False,
        match_prompt: bool = False,
    ) -> None:
        self.cfg = cfg
        self.layout = layout
        self.recipe = recipe
        self.rate = optax.warmup_cosine_decay_schedule(
            init_value=recipe.rate / 10,
            peak_value=recipe.rate,
            warmup_steps=min(300, max(1, steps // 40)),
            decay_steps=max(steps, 2),
            end_value=recipe.rate / 4,
        )
        self.tx = optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.adamw(self.rate, weight_decay=0.01),
        )
        self.separate_heads = separate_heads
        if match_prompt:

            def group(name: str) -> str:
                if name in policy.MATCH_KEYS:
                    return "match"
                return "lora" if policy.is_adapter(name) else "heads"

            self.tx = optax.partition(
                {
                    "match": optax.chain(self.tx, optax.scale(10.0)),
                    "lora": self.tx,
                    "heads": self.tx,
                },
                lambda params: {k: group(k) for k in params},
            )
        elif separate_heads:
            self.tx = optax.partition(
                {False: self.tx, True: self.tx},
                lambda params: {k: policy.is_adapter(k) for k in params},
            )
        self.train: Callable[
            [State, types.Parameters, types.DeviceBatch],
            tuple[State, types.DeviceBatch],
        ] = jax.jit(self._train, donate_argnums=(0,))
        self.predict = jax.jit(self._predict)

    def initialize(self) -> State:
        """Initialize only the low-rank factors, heads and AdamW state."""
        params = policy.init(
            self.cfg, jax.random.key(self.recipe.seed), self.recipe.rank
        )
        return {"params": params, "opt": self.tx.init(params)}

    def scores(
        self,
        params: types.Parameters,
        base: types.Parameters,
        batch: types.DeviceBatch,
    ) -> types.DeviceBatch:
        """Return unnormalized policy predictions without reading labels."""
        return policy.forward(
            self.cfg,
            self.layout,
            base,
            params,
            batch["images"],
            batch["ids"],
            batch["lengths"],
            2.0 * self.recipe.rank,
        )

    def loss(
        self,
        params: types.Parameters,
        base: types.Parameters,
        batch: types.DeviceBatch,
    ) -> tuple[jax.Array, types.DeviceBatch]:
        """Compute the same masked objective for either gradient path."""
        return objective.loss(
            self.scores(params, base, batch), batch, batch["grid"]
        )

    def _train(
        self, state: State, base: types.Parameters, batch: types.DeviceBatch
    ) -> tuple[State, types.DeviceBatch]:
        (_, terms), gradients = jax.value_and_grad(self.loss, has_aux=True)(
            state["params"], base, batch
        )
        return self.apply(state, gradients, terms)

    def apply(
        self,
        state: State,
        gradients: types.Parameters,
        terms: types.DeviceBatch,
    ) -> tuple[State, types.DeviceBatch]:
        """Update the trainable policy factors and heads with AdamW."""
        terms["grad"] = optax.tree.norm(gradients)
        if self.separate_heads:
            norm = optax.tree.norm(
                {
                    k: v
                    for k, v in gradients.items()
                    if not policy.is_adapter(k) and k not in policy.MATCH_KEYS
                }
            )
            terms.update(
                head_grad=norm, head_clip=(norm > 1.0).astype(jnp.float32)
            )
        if "match.output" in gradients:
            terms["match_grad"] = optax.tree.norm(
                {k: gradients[k] for k in policy.MATCH_KEYS}
            )
        updates, slots = self.tx.update(
            gradients, state["opt"], state["params"]
        )
        params = optax.apply_updates(state["params"], updates)
        return {"params": params, "opt": slots}, terms

    def _predict(
        self,
        params: types.Parameters,
        base: types.Parameters,
        batch: types.DeviceBatch,
    ) -> types.DeviceBatch:
        return objective.decode(self.scores(params, base, batch), batch["grid"])


class Encoder:
    """Compile the frozen tower separately for the two orientations."""

    def __init__(self, tower: vision.Config, weights: types.Parameters) -> None:
        self.weights = weights
        self.tower = tower
        self.encode = jax.jit(vision.encode, static_argnums=(0,))

    def __call__(self, host: types.HostBatch) -> types.DeviceBatch:
        """Send a host batch to the accelerator and replace the pixels."""
        inputs = place(host)
        inputs["images"] = self.encode(self.tower, self.weights, host["pixels"])
        return inputs


def place(host: types.HostBatch) -> types.DeviceBatch:
    """Place the labels, text and grid on the accelerator."""
    _, height, width, _ = host["pixels"].shape
    inputs: types.DeviceBatch = jax.device_put(
        {k: v for k, v in host.items() if k != "pixels"}
    )
    inputs["grid"] = jnp.asarray(
        [width // vision.STRIDE, height // vision.STRIDE], jnp.int32
    )
    return inputs
