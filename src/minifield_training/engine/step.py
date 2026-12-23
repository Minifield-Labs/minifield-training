"""Token-normalized optimizer updates over fixed-shape microbatches."""

from collections.abc import Callable
from dataclasses import dataclass
import functools
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from minifield_training.core import parameters as core_parameters
from minifield_training.kernels import types
from minifield_training.optimizers import adamw
from minifield_training.optimizers import state

type LossTerms = Callable[
    [types.Parameters, types.DeviceBatch], tuple[jax.Array, jax.Array]
]
type LogicalStep = Callable[
    [state.State, types.DeviceBatch, jax.Array], adamw.CommitResult
]
type Accumulation = tuple[jax.Array, jax.Array, types.Parameters, jax.Array]
type Transition = Callable[
    [state.State, types.Parameters, jax.Array, jax.Array], adamw.CommitResult
]
type Transaction = Callable[
    [core_parameters.FullParameterInventory, adamw.AdamWConfig], Transition
]
type PhysicalGradient = Callable[
    [types.Parameters, types.DeviceBatch],
    tuple[jax.Array, jax.Array, types.Parameters],
]


def _parallel_gradient(
    gradient: PhysicalGradient, mesh: jax.sharding.Mesh
) -> PhysicalGradient:
    """Split rows and replicate global loss, count, and gradient sums."""
    if mesh.axis_names != ("data",):
        raise ValueError(
            "Data parallelism requires a one-dimensional data mesh"
        )

    def reduce_gradient(
        parameters: types.Parameters, batch: types.DeviceBatch
    ) -> tuple[jax.Array, jax.Array, types.Parameters]:
        """Prevent positive counts from hiding an invalid replica count."""
        # Mark replica-local differentiation inputs before value_and_grad.
        # Otherwise VMA autodiff inserts its own psum for invariant masters,
        # and the explicit reduction below multiplies gradients by mesh.size.
        # JAX 0.7.2's collective APIs don't carry type annotations.
        local = jax.lax.pvary(  # type: ignore[no-untyped-call]
            parameters, "data"
        )
        loss, count, gradients = gradient(local, batch)
        count = jnp.where(
            jnp.isfinite(count) & (count >= 0), count, jnp.float32(jnp.nan)
        )
        return cast(
            tuple[jax.Array, jax.Array, types.Parameters],
            jax.lax.psum(  # type: ignore[no-untyped-call]
                (loss, count, gradients), "data"
            ),
        )

    # JAX 0.7.2's PartitionSpec constructor has no type annotations.
    replicated = jax.sharding.PartitionSpec()  # type: ignore[no-untyped-call]
    rows = jax.sharding.PartitionSpec("data")  # type: ignore[no-untyped-call]
    return cast(
        PhysicalGradient,
        jax.shard_map(
            reduce_gradient,
            mesh=mesh,
            in_specs=(replicated, rows),
            out_specs=(replicated, replicated, replicated),
        ),
    )


def _physical_gradient(
    loss_terms: LossTerms,
    inventory: core_parameters.FullParameterInventory,
    mesh: jax.sharding.Mesh | None,
) -> PhysicalGradient:
    """Differentiate trainable leaves of one physical batch, optionally split.

    Frozen masters join the forward pass without receiving a gradient.
    """
    if not inventory.trainable_names:
        raise ValueError("Logical updates need a trainable parameter")
    trainable_names = inventory.trainable_names
    frozen_names = inventory.frozen_names

    def gradient(
        parameters: types.Parameters, batch: types.DeviceBatch
    ) -> tuple[jax.Array, jax.Array, types.Parameters]:
        """Differentiate one physical batch without optimizer state."""
        trainable = {name: parameters[name] for name in trainable_names}
        frozen = {name: parameters[name] for name in frozen_names}

        def objective(
            selected: types.Parameters,
        ) -> tuple[jax.Array, jax.Array]:
            """Join frozen masters only for the forward pass."""
            loss, count = loss_terms({**frozen, **selected}, batch)
            if loss.shape or count.shape:
                raise ValueError("loss and count must be scalars")
            if np.dtype(loss.dtype) != np.dtype(np.float32) or np.dtype(
                count.dtype
            ) != np.dtype(np.float32):
                raise ValueError("loss and count must be float32")
            return loss, count

        (loss, count), gradients = jax.value_and_grad(objective, has_aux=True)(
            trainable
        )
        return loss, count, gradients

    return gradient if mesh is None else _parallel_gradient(gradient, mesh)


def _require_divisible_rows(
    microbatches: types.DeviceBatch, mesh: jax.sharding.Mesh | None
) -> None:
    """Reject physical rows that cannot split evenly across the data mesh."""
    if mesh is not None and any(
        value.ndim < 2 or value.shape[1] % mesh.size
        for value in microbatches.values()
    ):
        raise ValueError("Physical rows must be divisible by device count")


@dataclass(frozen=True)
class StreamingStep:
    """Compile physical gradients and the commit as separate programs.

    The host only selects active slots. Gradients, sums, normalization, and
    the transactional update stay on device, with one commit per logical step.
    This bounds the reverse pass to one physical batch per device. An optional
    data mesh splits global rows while keeping masters and moments replicated.
    """

    gradient: PhysicalGradient
    add: Callable[[types.Parameters, types.Parameters], types.Parameters]
    normalize: Callable[[types.Parameters, jax.Array], types.Parameters]
    transition: Callable[
        [state.State, types.Parameters, jax.Array, jax.Array],
        adamw.CommitResult,
    ]
    inventory: core_parameters.FullParameterInventory
    accumulate: (
        Callable[
            [types.Parameters, types.DeviceBatch, Accumulation], Accumulation
        ]
        | None
    ) = None
    mesh: jax.sharding.Mesh | None = None
    report_phase: Callable[[str], None] | None = None

    def _phase(self, name: str, ready: object = None) -> None:
        """Synchronize diagnostic boundaries only when explicitly enabled."""
        if self.report_phase is not None:
            # JAX 0.7.2 leaves this pytree synchronization API untyped.
            jax.block_until_ready(ready)  # type: ignore[no-untyped-call]
            self.report_phase(name)

    def __call__(
        self,
        full_state: state.State,
        microbatches: types.DeviceBatch,
        active: NDArray[np.bool_] | jax.Array,
    ) -> adamw.CommitResult:
        """Sum active decision gradients, then attempt one donated commit."""
        adamw.validate_full_weight_state_structure(full_state, self.inventory)
        if active.ndim != 1 or np.dtype(active.dtype) != np.dtype(bool):
            raise ValueError("active must be a boolean microbatch vector")
        if not microbatches or any(
            value.ndim < 1 or value.shape[0] != active.shape[0]
            for value in microbatches.values()
        ):
            raise ValueError("microbatches need a common leading axis")
        _require_divisible_rows(microbatches, self.mesh)
        enabled = np.asarray(active)
        total: Accumulation | None = None
        for index in np.flatnonzero(enabled):
            batch = {
                name: value[int(index)] for name, value in microbatches.items()
            }
            if total is None:
                self._phase("gradient.begin")
                loss, count, gradients = self.gradient(
                    full_state["params"], batch
                )
                self._phase("gradient.end", (loss, count, gradients))
                total = (
                    loss,
                    count,
                    gradients,
                    jnp.isfinite(count) & (count >= 0),
                )
            elif self.accumulate is not None:
                self._phase("accumulation.begin")
                total = self.accumulate(full_state["params"], batch, total)
                self._phase("accumulation.end", total)
            else:
                self._phase("gradient.begin")
                loss, count, gradients = self.gradient(
                    full_state["params"], batch
                )
                self._phase("gradient.end", (loss, count, gradients))
                self._phase("accumulation.begin")
                old_loss, old_count, old_gradients, counts_valid = total
                total = (
                    old_loss + loss,
                    old_count + count,
                    self.add(old_gradients, gradients),
                    counts_valid & jnp.isfinite(count) & (count >= 0),
                )
                self._phase("accumulation.end", total)
        if total is None:
            nan = jnp.float32(jnp.nan)
            return adamw.CommitResult(
                full_state,
                jnp.asarray(False),
                jnp.int32(adamw.CommitCode.ACCUMULATION_INVALID),
                jnp.float32(0),
                nan,
                nan,
                nan,
            )
        loss, count, gradients, counts_valid = total
        valid = counts_valid & jnp.isfinite(count) & (count > 0)
        denominator = jnp.where(valid, count, jnp.float32(1))
        self._phase("normalization.begin", (loss, denominator, valid))
        normalized = self.normalize(gradients, denominator)
        self._phase("normalization.end", normalized)
        self._phase("optimizer.begin")
        result = self.transition(
            full_state, normalized, loss / denominator, valid
        )
        self._phase("optimizer.end", result)
        return result


def make_streaming_step(
    loss_terms: LossTerms,
    inventory: core_parameters.FullParameterInventory,
    config: adamw.AdamWConfig,
    *,
    fuse_accumulation: bool = False,
    mesh: jax.sharding.Mesh | None = None,
) -> StreamingStep:
    """Build accumulation with optional row parallelism and fused sums.

    Fusing later physical gradients with their previous sums needs device
    memory for both the reverse pass and the carried gradients. Keep it opt-in
    until target-device peak memory and throughput are measured.
    """
    physical_gradient = _physical_gradient(loss_terms, inventory, mesh)
    return _streaming(
        jax.jit(physical_gradient),
        inventory,
        adamw.make_donated_transaction(inventory, config),
        mesh,
        fused_gradient=physical_gradient if fuse_accumulation else None,
    )


def _streaming(
    physical_gradient: PhysicalGradient,
    inventory: core_parameters.FullParameterInventory,
    transition: Transition,
    mesh: jax.sharding.Mesh | None,
    *,
    fused_gradient: PhysicalGradient | None = None,
) -> StreamingStep:
    """Compose separately compiled gradients and commits with common sums."""

    def add(
        accumulated: types.Parameters,
        gradients: types.Parameters,
    ) -> types.Parameters:
        """Keep the full gradient sum on device between physical batches."""
        return cast(
            types.Parameters, jax.tree.map(jnp.add, accumulated, gradients)
        )

    def normalize(
        gradients: types.Parameters, denominator: jax.Array
    ) -> types.Parameters:
        """Divide the complete sum by its decision count exactly once."""
        return cast(
            types.Parameters,
            jax.tree.map(lambda value: value / denominator, gradients),
        )

    def accumulate(
        parameters: types.Parameters,
        batch: types.DeviceBatch,
        previous: Accumulation,
    ) -> Accumulation:
        """Differentiate and add one later slot in the same JIT program."""
        assert fused_gradient is not None
        loss, count, gradients = fused_gradient(parameters, batch)
        old_loss, old_count, old_gradients, counts_valid = previous
        return (
            old_loss + loss,
            old_count + count,
            cast(
                types.Parameters,
                jax.tree.map(jnp.add, old_gradients, gradients),
            ),
            counts_valid & jnp.isfinite(count) & (count >= 0),
        )

    return StreamingStep(
        physical_gradient,
        jax.jit(add, donate_argnums=(0,)),
        jax.jit(normalize, donate_argnums=(0,)),
        transition,
        inventory,
        jax.jit(accumulate, donate_argnums=(2,))
        if fused_gradient is not None
        else None,
        mesh,
    )


def make_step(
    loss_terms: LossTerms,
    inventory: core_parameters.FullParameterInventory,
    config: adamw.AdamWConfig,
    *,
    mesh: jax.sharding.Mesh | None = None,
    transaction: Transaction = adamw.make_transaction,
) -> LogicalStep:
    """Build a pure logical update from unaveraged loss and target count.

    ``microbatches`` is a dictionary of arrays with a common leading
    microbatch axis. ``active`` is a boolean vector on that axis. Inactive
    slots skip the objective and contribute zeros. Only trainable inventory
    leaves are differentiated; the full FP32 tree reaches the forward call.
    The returned function is compatible with ``jax.jit``. An optional data
    mesh splits each physical batch's rows as in ``make_streaming_step``.
    ``transaction`` builds the commit; ``optimizers.optax_adamw`` is the
    optional optax alternative to the default transactional AdamW.
    """
    physical_gradient = _physical_gradient(loss_terms, inventory, mesh)
    transition = transaction(inventory, config)
    trainable_names = inventory.trainable_names

    def step(
        full_state: state.State,
        microbatches: types.DeviceBatch,
        active: jax.Array,
    ) -> adamw.CommitResult:
        """Accumulate sums, normalize once, and attempt one AdamW commit."""
        adamw.validate_full_weight_state_structure(full_state, inventory)
        if active.ndim != 1 or np.dtype(active.dtype) != np.dtype(bool):
            raise ValueError("active must be a boolean microbatch vector")
        if not microbatches or any(
            value.ndim < 1 or value.shape[0] != active.shape[0]
            for value in microbatches.values()
        ):
            raise ValueError("microbatches need a common leading axis")
        _require_divisible_rows(microbatches, mesh)
        zeros = {
            name: jnp.zeros_like(full_state["params"][name])
            for name in trainable_names
        }

        def accumulate(
            carry: tuple[jax.Array, jax.Array, types.Parameters, jax.Array],
            item: tuple[types.DeviceBatch, jax.Array],
        ) -> tuple[
            tuple[jax.Array, jax.Array, types.Parameters, jax.Array], None
        ]:
            """Skip inactive slots without evaluating their objective."""
            batch, enabled = item

            def evaluate(
                _: None,
            ) -> tuple[jax.Array, jax.Array, types.Parameters]:
                """Differentiate the summed loss of an active slot."""
                return physical_gradient(full_state["params"], batch)

            def skip(_: None) -> tuple[jax.Array, jax.Array, types.Parameters]:
                """Supply finite neutral values for an inactive slot."""
                return jnp.float32(0), jnp.float32(0), zeros

            loss, count, gradients = jax.lax.cond(enabled, evaluate, skip, None)
            old_loss, old_count, old_gradients, counts_valid = carry
            return (
                old_loss + loss,
                old_count + count,
                jax.tree.map(jnp.add, old_gradients, gradients),
                counts_valid & jnp.isfinite(count) & (count >= 0),
            ), None

        initial = (jnp.float32(0), jnp.float32(0), zeros, jnp.asarray(True))
        (loss_sum, count_sum, gradient_sum, counts_valid), _ = jax.lax.scan(
            accumulate, initial, (microbatches, active)
        )
        valid_count = counts_valid & jnp.isfinite(count_sum) & (count_sum > 0)
        denominator = jnp.where(valid_count, count_sum, jnp.float32(1))
        gradients = cast(
            types.Parameters,
            jax.tree.map(lambda value: value / denominator, gradient_sum),
        )
        adamw.validate_gradient_tree(gradients, inventory)
        return transition(
            full_state, gradients, loss_sum / denominator, valid_count
        )

    return step


@dataclass(frozen=True)
class JitStep:
    """One donated program for gradients, accumulation, and the commit.

    ``update`` compiles the scanned logical update once per batch shape and
    consumes its state argument. Continue from ``CommitResult.state`` after
    both committed and rejected updates. ``gradient`` is the separately
    compiled physical gradient for diagnostics and gradient comparisons; the
    training update never calls it.
    """

    update: LogicalStep
    gradient: PhysicalGradient
    mesh: jax.sharding.Mesh | None = None

    def __call__(
        self,
        full_state: state.State,
        microbatches: types.DeviceBatch,
        active: NDArray[np.bool_] | jax.Array,
    ) -> adamw.CommitResult:
        """Run the compiled logical update."""
        return self.update(full_state, microbatches, jnp.asarray(active))

    def lower(
        self,
        full_state: state.State,
        microbatches: types.DeviceBatch,
        active: NDArray[np.bool_] | jax.Array,
    ) -> jax.stages.Lowered:
        """Lower the exact call signature for an ahead-of-time compile.

        Compiling the result populates the cache that later calls use.
        """
        # jax.jit returns a wrapper with lower(); the LogicalStep alias can't
        # express that attribute.
        args = (full_state, microbatches, jnp.asarray(active))
        if isinstance(self.update, functools.partial):
            compiled = cast(jax.stages.Wrapped, self.update.func)
            return compiled.lower(
                *self.update.args, *args, **self.update.keywords
            )
        return cast(jax.stages.Wrapped, self.update).lower(*args)


def make_jit_step(
    loss_terms: LossTerms,
    inventory: core_parameters.FullParameterInventory,
    config: adamw.AdamWConfig,
    *,
    mesh: jax.sharding.Mesh | None = None,
    transaction: Transaction = adamw.make_transaction,
) -> JitStep:
    """Compile ``make_step`` as one program that donates optimizer state.

    XLA sees the reverse passes, accumulation, normalization, and AdamW
    together, so gradient trees stay inside one executable between phases.
    """
    return JitStep(
        jax.jit(
            make_step(
                loss_terms,
                inventory,
                config,
                mesh=mesh,
                transaction=transaction,
            ),
            donate_argnums=(0,),
        ),
        jax.jit(_physical_gradient(loss_terms, inventory, mesh)),
        mesh,
    )


type AdapterLoss = Callable[
    [types.Parameters, types.Parameters, types.DeviceBatch],
    tuple[jax.Array, jax.Array],
]


def make_adapter_step(
    base: types.Parameters,
    loss_terms: AdapterLoss,
    inventory: core_parameters.FullParameterInventory,
    config: adamw.AdamWConfig,
    *,
    mesh: jax.sharding.Mesh | None = None,
    transaction: Transaction = adamw.make_transaction,
) -> JitStep:
    """Pass frozen weights as dynamic inputs outside the adapter state.

    Bind after JIT so XLA doesn't embed a multi-GB constant in the program.
    Only adapter parameters appear in the inventory, gradients and checkpoints.
    """

    def update(
        frozen: types.Parameters,
        current: state.State,
        batches: types.DeviceBatch,
        active: jax.Array,
    ) -> adamw.CommitResult:
        logical = make_step(
            functools.partial(loss_terms, frozen),
            inventory,
            config,
            mesh=mesh,
            transaction=transaction,
        )
        return logical(current, batches, active)

    return JitStep(
        functools.partial(jax.jit(update, donate_argnums=(1,)), base),
        _adapter_gradient(base, loss_terms, inventory, mesh),
        mesh,
    )


def _adapter_gradient(
    base: types.Parameters,
    loss_terms: AdapterLoss,
    inventory: core_parameters.FullParameterInventory,
    mesh: jax.sharding.Mesh | None,
) -> PhysicalGradient:
    """Bind the frozen arguments after tracing the gradient signature."""

    def gradient(
        frozen: types.Parameters,
        adapters: types.Parameters,
        batch: types.DeviceBatch,
    ) -> tuple[jax.Array, jax.Array, types.Parameters]:
        physical = _physical_gradient(
            functools.partial(loss_terms, frozen), inventory, mesh
        )
        return physical(adapters, batch)

    return functools.partial(jax.jit(gradient), base)


def make_streaming_adapter_step(
    base: types.Parameters,
    loss_terms: AdapterLoss,
    inventory: core_parameters.FullParameterInventory,
    config: adamw.AdamWConfig,
    *,
    mesh: jax.sharding.Mesh | None = None,
    transaction: Transaction = adamw.make_transaction,
) -> StreamingStep:
    """Compile the adapter backward pass separately from donated AdamW."""
    return _streaming(
        _adapter_gradient(base, loss_terms, inventory, mesh),
        inventory,
        jax.jit(transaction(inventory, config), donate_argnums=(0,)),
        mesh,
    )
