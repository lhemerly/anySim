"""Exercise the optional indexed-add rule in compiled ROCm code, including fallback."""

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from mjx_ordered import install


def check(shape, axis, indices, expected_rewrite):
    dims = lax.ScatterDimensionNumbers(
        update_window_dims=tuple(i for i in range(len(shape)) if i != axis),
        inserted_window_dims=(axis,),
        scatter_dims_to_operand_dims=(axis,),
    )

    @jax.jit
    def apply(x, ids, v):
        return lax.scatter_add(x, ids[:, None], v, dims, mode="drop")

    update_shape = shape[:axis] + (len(indices),) + shape[axis + 1 :]
    rng = np.random.default_rng(123)
    # Exact binary fractions keep this independent of the reduction tree.
    x = rng.integers(-1024, 1024, size=shape).astype(np.float32) / 128
    u = rng.integers(-1024, 1024, size=update_shape).astype(np.float32) / 128
    expected = x.copy()
    for src, dst in enumerate(indices):
        if 0 <= dst < shape[axis]:
            selection = (slice(None),) * axis
            expected[selection + (dst,)] += u[selection + (src,)]
    args = jnp.asarray(x), jnp.asarray(indices, jnp.int32), jnp.asarray(u)
    hlo = apply.lower(*args).as_text()
    if ("stablehlo.scatter" not in hlo) != expected_rewrite:
        raise RuntimeError(f"Incorrect lowering selected for {shape}")
    actual = np.asarray(apply(*args))
    np.testing.assert_array_equal(actual, expected)
    print(f"passed {shape} axis {axis} ordered={expected_rewrite}")


if __name__ == "__main__":
    install()
    if "rocm" not in str(jax.devices()[0]):
        raise RuntimeError("This check needs the actual ROCm backend")
    check((3,), 0, [0, 2, 1, 0], True)
    check((4, 6), 0, [3, 3, 0, 1], True)
    check((20, 1), 1, [0, 0, -1, 1], True)
    check((1024, 1, 10), 1, [0] * 4, True)
    check((4096, 68), 1, list(range(8, 68, 3)), True)
    check((4096, 68, 3), 1, list(np.repeat(np.arange(8, 68, 3), 2)), True)
    check((8, 69, 3), 1, [1, 7, 4, 5], False)
    check((8, 64), 1, list(range(41)), False)
