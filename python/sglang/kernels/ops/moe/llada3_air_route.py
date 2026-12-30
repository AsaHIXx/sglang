# SPDX-License-Identifier: Apache-2.0
"""SM90 Air B8/B16 BF16 gate, routing and projection layout."""

import logging
from functools import lru_cache

import torch

from sglang.kernels.jit.utils import load_jit

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def prepare_air_router():
    """Compile once before graph capture. Leave other heads on the normal router."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        return None
    try:
        route = load_jit(
            "llada3_air_route",
            cuda_files=["moe/llada3_air_route.cuh"],
            cuda_wrappers=[("route", "llada3_air::run")],
        ).route
    except (RuntimeError, OSError) as exc:
        logger.warning("LLaDA3 Air router unavailable, using standard MoE: %s", exc)
        return None
    logger.info("Loaded LLaDA3 Air TVCE BF16 gate and grouped router")
    return route


def air_layout_size(rows, *, batched):
    """Count order slots and expert groups for both the producer and consumer."""
    pairs = rows * 8
    if batched:
        capacity = min(pairs * 16, pairs + 512 * 15)
        return capacity, capacity // 16
    return (pairs * 16 if rows == 16 else pairs), pairs


def air_route(run, x, gate, bias, *, preview, batched=False):
    """Return top-8 routes and a compact W4/W8 or aligned B16/B8 projection table."""
    n = x.shape[0]
    if not (
        run is not None
        and (
            n in range(16, 257, 8)
            if batched
            else (n == 16 or (not preview and n in (4, 8)))
        )
        and x.shape == (n, 2560)
        and gate.shape == (512, 2560)
        and bias is not None
        and bias.shape == (512,)
        and x.dtype == gate.dtype == torch.bfloat16
        and bias.dtype == torch.float32
        and x.is_cuda
        and x.device == gate.device == bias.device
        and x.is_contiguous()
        and gate.is_contiguous()
        and bias.is_contiguous()
        and not ((x.data_ptr() | gate.data_ptr()) & 15)
        and torch.cuda.get_device_capability(x.device) == (9, 0)
    ):
        return None
    scratch = x.new_empty((2, n, 512), dtype=torch.float32)
    weights = scratch.new_empty((n, 8))
    ids = x.new_empty((n, 8), dtype=torch.int32)
    capacity, groups = air_layout_size(n, batched=batched)
    table = ids.new_empty(capacity + groups + 1)
    if table.data_ptr() % 16:
        return None
    run(x, gate, bias, scratch, weights, ids, table, preview, batched)
    return weights, ids, table
