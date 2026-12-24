"""Storage and differentiation contracts for grouped turn weights."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from minifield_training.kernels import weight_codes


def test_e4m3fn_bits() -> None:
    """Compare all finite bytes, ties and subnormals with native E4M3FN."""
    finite = np.arange(256, dtype=np.uint8)
    finite = finite[(finite & 127) != 127]
    values = finite.view(jnp.float8_e4m3fn).astype(np.float32)
    x = np.concatenate((values, [0.0009765625, 1.0625])).astype(np.float32)
    matrix = np.stack([x, -x])
    matrix[:, 127] = 448
    matrix[:, -1] = -448
    code, scale = weight_codes.encode(jnp.asarray(matrix), "fp8")
    expected = matrix.astype(jnp.float8_e4m3fn)
    np.testing.assert_array_equal(code, expected.view(np.uint8))
    np.testing.assert_array_equal(scale, np.ones((2, 2)))
    y = weight_codes.decode(code, scale, "fp8")
    np.testing.assert_array_equal(
        y.astype(jnp.float32), expected.astype(np.float32)
    )


@pytest.mark.parametrize("precision", ["int4", "int8"])
def test_signed_row_codes(precision: str) -> None:
    """Verify two's complement nibbles, group order and a zero group."""
    peak = 7 if precision == "int4" else 127
    row = np.array([-peak, peak, -1, 1] * 32, np.float32)
    x = np.concatenate((row, row * 2, row * 0))[None]
    code, scale = weight_codes.encode(jnp.asarray(x), precision)
    np.testing.assert_array_equal(scale, [[1, 2, 0]])
    if precision == "int4":
        np.testing.assert_array_equal(code[0, :2], [0x79, 0x1F])
        assert code.shape == (1, 192)
    else:
        np.testing.assert_array_equal(code[0, :4], [129, 127, 255, 1])
        assert code.shape == (1, 384)
    np.testing.assert_array_equal(
        weight_codes.decode(code, scale, precision).astype(float), x
    )


@pytest.mark.parametrize("precision", ["int4", "int8", "fp8"])
def test_stacked_ste(precision: str) -> None:
    """The forward is a byte round trip, the incoming derivative is exact."""
    x = jnp.linspace(-0.6, 1.4, 3 * 16 * 128).reshape(3, 16, 128)

    def effective(value: jax.Array) -> jax.Array:
        return weight_codes.effective(value, precision, ste=True)

    output, backward = jax.vjp(jax.jit(effective), x)
    decoded = weight_codes.decode(*weight_codes.encode(x, precision), precision)
    np.testing.assert_array_equal(output, decoded)
    upstream = jnp.arange(x.size).reshape(x.shape).astype(jnp.bfloat16)
    np.testing.assert_array_equal(
        backward(upstream)[0], upstream.astype(jnp.float32)
    )
