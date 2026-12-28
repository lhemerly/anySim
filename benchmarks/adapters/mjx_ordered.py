"""Optional ROCm lowering for small JAX scatter additions.

MJX and its equations are unchanged. For indexed additions along one axis,
sum the contributions to each destination with a reduction tree instead of
parallel atomic additions. Every other scatter uses the pinned JAX rule.
Registration affects only this external measurement process.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax._src.lax.slicing import _scatter_lower
from jax.interpreters import mlir

NAME = "masked-sum-v1"


def reduce_updates(x, indices, updates, axis):
    """Scatter-add a single index vector, dropping out-of-bounds updates."""
    matches = jnp.arange(x.shape[axis])[:, None] == indices[:, 0]
    mask = matches.reshape((1,) * axis + matches.shape + (1,) * (x.ndim - axis - 1))
    values = jnp.where(mask, jnp.expand_dims(updates, axis), 0)
    return x + jnp.sum(values, axis=axis + 1)


def lower(ctx, operand, indices, updates, **kw):
    x, idx, u = ctx.avals_in
    d = kw["dimension_numbers"]
    axes = d.scatter_dims_to_operand_dims
    if (
        x.dtype == np.float32
        and not kw["unique_indices"]
        and idx.ndim == 2
        and idx.shape[1] == 1
        and kw["mode"] == lax.GatherScatterMode.FILL_OR_DROP
        and len(axes) == 1
        and not d.operand_batching_dims
        and not d.scatter_indices_batching_dims
        and d.inserted_window_dims == axes
        and d.update_window_dims == tuple(i for i in range(x.ndim) if i != axes[0])
        and u.shape == x.shape[: axes[0]] + (idx.shape[0],) + x.shape[axes[0] + 1 :]
        and idx.shape[0] <= 40
        and x.shape[axes[0]] <= 68
    ):
        axis = int(axes[0])

        def reduce(x, i, w):
            return reduce_updates(x, i, w, axis)

        return mlir.lower_fun(reduce, multiple_results=False)(ctx, operand, indices, updates)
    return _scatter_lower(ctx, operand, indices, updates, **kw)


def install():
    if jax.__version__ != "0.11.2":
        raise RuntimeError("This optional lowering requires the pinned JAX 0.11.2")
    mlir.register_lowering(lax.scatter_add_p, lower, platform="rocm")
