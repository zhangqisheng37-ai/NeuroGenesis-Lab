"""Rust 核心桥接层：统一导入并提供降级能力。"""

from __future__ import annotations

import importlib
import logging
import types
from typing import Any

from neurogenesis_lab.config import SCHEMA_VERSION

_logger = logging.getLogger(__name__)

core: types.ModuleType | None
try:
    core = importlib.import_module("neurogenesis_lab._neurogenesis_core")

    HAS_RUST_CORE = True
except Exception:  # pragma: no cover - 依赖本地构建环境  # noqa: BLE001
    core = None
    HAS_RUST_CORE = False


def _core_has(symbol: str) -> bool:
    return bool(HAS_RUST_CORE and hasattr(core, symbol))


def rust_core_status() -> dict[str, Any]:
    components = {
        "TickSnapshot": _core_has("TickSnapshot"),
        "EngineSummary": _core_has("EngineSummary"),
        "LIFCore": _core_has("LIFCore"),
        "IzhikevichCore": _core_has("IzhikevichCore"),
        "SparseAdjacency": _core_has("SparseAdjacency"),
        "EventQueue": _core_has("EventQueue"),
        "parallel_lif_tick": _core_has("parallel_lif_tick"),
        "mine_pattern_counts": _core_has("mine_pattern_counts"),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "available": HAS_RUST_CORE,
        "module": "neurogenesis_lab._neurogenesis_core" if HAS_RUST_CORE else None,
        "components": components,
    }


def parallel_lif_tick_safe(
    voltages: list[float],
    *,
    v_rest: float,
    v_reset: float,
    v_th: float,
    tau_m: float,
    r_m: float,
    inputs: list[float],
    dt: float,
) -> tuple[list[float], list[bool], str]:
    """并行 LIF 更新包装。

    返回: (更新后电位, 放电脉冲掩码, backend)
    backend 为 "rust" 或 "python-fallback"。
    """
    if len(voltages) != len(inputs):
        raise ValueError("voltages and inputs length mismatch")
    if dt <= 0.0 or tau_m <= 0.0:
        raise ValueError("dt and tau_m must be positive")

    core_mod = core
    if core_mod is not None and HAS_RUST_CORE and hasattr(core_mod, "parallel_lif_tick"):
        try:
            out_v, spikes = core_mod.parallel_lif_tick(
                voltages,
                v_rest,
                v_reset,
                v_th,
                tau_m,
                r_m,
                inputs,
                dt,
            )
            return list(out_v), list(spikes), "rust"
        except Exception as exc:  # noqa: BLE001 - Rust 运行期错误必须降级而非崩溃
            _logger.warning("Rust parallel_lif_tick 调用失败，回退 Python 实现: %s", exc)

    out_v = list(voltages)
    spikes = [False] * len(out_v)
    for idx in range(len(out_v)):
        dv = (-(out_v[idx] - v_rest) + r_m * inputs[idx]) / tau_m * dt
        out_v[idx] += dv
        if out_v[idx] >= v_th:
            out_v[idx] = v_reset
            spikes[idx] = True
    return out_v, spikes, "python-fallback"


def mine_pattern_counts_safe(
    samples: list[list[int]],
    min_support: int,
    *,
    support_mode: str = "document",
) -> tuple[dict[tuple[int, int, int], int], dict[tuple[int, int], int], str]:
    """N-gram 模式挖掘包装。

    Args:
        samples: 样本 token 序列列表。
        min_support: 最小支持度阈值（>= 1）。
        support_mode: ``"document"`` 每条序列内按 set 去重（按神经元数人头）；
            ``"frequency"`` 按序列内实际出现次数累计支持度。

    返回: (trigram_support, bigram_support, backend)
    backend 为 "rust" 或 "python-fallback"。
    """
    if min_support < 1:
        raise ValueError("min_support must be >= 1")
    if support_mode not in ("document", "frequency"):
        raise ValueError(f"support_mode must be 'document' or 'frequency', got {support_mode}")

    core_mod = core
    if core_mod is not None and HAS_RUST_CORE and hasattr(core_mod, "mine_pattern_counts"):
        try:
            if support_mode == "document":
                tri_rows, bi_rows = core_mod.mine_pattern_counts(samples, min_support)
            else:
                tri_rows, bi_rows = core_mod.mine_pattern_counts(samples, min_support, support_mode)
            rust_trigram_support = {
                (int(a), int(b), int(c)): int(support) for a, b, c, support in tri_rows
            }
            rust_bigram_support = {(int(a), int(b)): int(support) for a, b, support in bi_rows}
            return rust_trigram_support, rust_bigram_support, "rust"
        except Exception as exc:  # noqa: BLE001 - Rust 运行期错误必须降级而非崩溃
            _logger.warning("Rust mine_pattern_counts 调用失败，回退 Python 实现: %s", exc)

    from collections import Counter

    trigram_support: dict[tuple[int, int, int], int] = {}
    bigram_support: dict[tuple[int, int], int] = {}
    for sequence in samples:
        if support_mode == "document":
            trigram_iter = {
                (sequence[index], sequence[index + 1], sequence[index + 2])
                for index in range(max(0, len(sequence) - 2))
            }
            bigram_iter = {
                (sequence[index], sequence[index + 1]) for index in range(max(0, len(sequence) - 1))
            }
            for trigram in trigram_iter:
                trigram_support[trigram] = trigram_support.get(trigram, 0) + 1
            for bigram in bigram_iter:
                bigram_support[bigram] = bigram_support.get(bigram, 0) + 1
        else:
            tri_counts = Counter(
                (sequence[index], sequence[index + 1], sequence[index + 2])
                for index in range(max(0, len(sequence) - 2))
            )
            bi_counts = Counter(
                (sequence[index], sequence[index + 1]) for index in range(max(0, len(sequence) - 1))
            )
            for trigram, cnt in tri_counts.items():
                trigram_support[trigram] = trigram_support.get(trigram, 0) + cnt
            for bigram, cnt in bi_counts.items():
                bigram_support[bigram] = bigram_support.get(bigram, 0) + cnt

    trigram_support = {
        trigram: support for trigram, support in trigram_support.items() if support >= min_support
    }
    bigram_support = {
        bigram: support for bigram, support in bigram_support.items() if support >= min_support
    }
    return trigram_support, bigram_support, "python-fallback"
