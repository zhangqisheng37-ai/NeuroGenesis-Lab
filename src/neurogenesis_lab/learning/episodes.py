"""按刺激片段（episode）组织的序列记忆与回声治理工具。

与 ``Neuron.mem`` 的定长事件环形缓冲区不同，episode 记忆按外部刺激的
``(episode_id, ep_pos)`` 记录每个神经元首次收到的位置 token：
同一位置经多条路径重复到达只记一次（收敛去重），不跨缺失位置拼接序列。
"""

from __future__ import annotations

import math
from typing import Any

MAX_TRACKED_EPISODES = 64
MAX_TRACKED_TOKENS = 256


def ensure_neuron_episode_state(neuron: Any) -> tuple[dict[int, dict[int, int]], dict[int, int]]:
    """惰性初始化并返回神经元的 ``(episode_mem, token_last_seen)`` 字典。"""
    episode_mem = getattr(neuron, "episode_mem", None)
    if not isinstance(episode_mem, dict):
        episode_mem = {}
        neuron.episode_mem = episode_mem
    token_last_seen = getattr(neuron, "token_last_seen", None)
    if not isinstance(token_last_seen, dict):
        token_last_seen = {}
        neuron.token_last_seen = token_last_seen
    return episode_mem, token_last_seen


def record_episode_token(
    episode_mem: dict[int, dict[int, int]],
    episode_id: int,
    pos: int,
    token_id: int,
    max_episodes: int = MAX_TRACKED_EPISODES,
) -> bool:
    """记录 ``(episode_id, pos)`` 的首次到达 token，重复到达返回 False。"""
    episode_id = int(episode_id)
    pos = int(pos)
    if pos < 0:
        return False
    slots = episode_mem.get(episode_id)
    if slots is None:
        while len(episode_mem) >= max_episodes and episode_mem:
            oldest = min(episode_mem)
            episode_mem.pop(oldest, None)
        slots = {}
        episode_mem[episode_id] = slots
    if pos in slots:
        return False
    slots[pos] = int(token_id)
    return True


def touch_token_refractory(
    token_last_seen: dict[int, int],
    token_id: int,
    tick: int,
    refractory_ticks: int,
) -> bool:
    """非 episode token 的不应期去重：窗口内再次出现返回 False 且不刷新时间。"""
    token_id = int(token_id)
    tick = int(tick)
    last_tick = token_last_seen.get(token_id)
    if refractory_ticks > 0 and last_tick is not None and tick - last_tick < refractory_ticks:
        return False
    token_last_seen[token_id] = tick
    if len(token_last_seen) > MAX_TRACKED_TOKENS:
        cutoff = tick - max(refractory_ticks, 1) * 4
        stale = [k for k, t in token_last_seen.items() if t < cutoff]
        for k in stale:
            token_last_seen.pop(k, None)
    return True


def extract_episode_sequences(
    episode_mem: dict[int, dict[int, int]],
    min_len: int = 2,
    exclude_ids: set[int] | None = None,
) -> list[tuple[int, list[int]]]:
    """按 ``pos=0,1,2...`` 连续前缀提取各 episode 序列（遇空洞即停，不跳位拼接）。"""
    out: list[tuple[int, list[int]]] = []
    excluded = exclude_ids or set()
    for ep_id in sorted(episode_mem):
        if ep_id in excluded:
            continue
        slots = episode_mem[ep_id]
        seq: list[int] = []
        pos = 0
        while pos in slots:
            seq.append(int(slots[pos]))
            pos += 1
        if len(seq) >= min_len:
            out.append((ep_id, seq))
    return out


def normalized_sequence_entropy(sequence: list[int]) -> float:
    """序列 token 分布熵，与 ``Neuron.finalize_tick`` 的归一化口径一致。"""
    if not sequence:
        return 0.0
    counts: dict[int, int] = {}
    for tok in sequence:
        counts[tok] = counts.get(tok, 0) + 1
    total = len(sequence)
    entropy = 0.0
    for count in counts.values():
        ratio = count / total
        entropy -= ratio * math.log(ratio)
    max_entropy = math.log(len(counts)) if len(counts) > 1 else 1.0
    return entropy / max_entropy if max_entropy > 0 else 0.0


def compute_diversity_metrics(sequences: list[list[int]]) -> tuple[float, float]:
    """返回 ``(top_token_share, mean_memory_entropy)``。

    ``top_token_share`` 为所有序列合并后最高频单一 token 的占比；
    全 ``'3'`` 序列会得到 ``1.0``，均匀多字符序列明显更低。
    """
    flat = [tok for seq in sequences for tok in seq]
    entropies = [normalized_sequence_entropy(seq) for seq in sequences if seq]
    mean_entropy = sum(entropies) / len(entropies) if entropies else 0.0
    if not flat:
        return 0.0, 0.0
    counts: dict[int, int] = {}
    for tok in flat:
        counts[tok] = counts.get(tok, 0) + 1
    top_share = max(counts.values()) / len(flat)
    return top_share, mean_entropy


def parse_expr_list(raw: str) -> list[str]:
    """解析逗号分隔的表达式列表，去除空白与空项。"""
    if not raw:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


def canonical_query_tokens(expr: str) -> tuple[list[int], int] | None:
    """把 ``"1+2=3"`` 形式的完整表达式转成 ``(查询前缀含 -1 占位, 目标 token)``。"""
    cleaned = expr.replace(" ", "")
    if len(cleaned) < 5 or "=" not in cleaned[:-1]:
        return None
    tokens = [ord(ch) for ch in cleaned]
    return tokens[:-1] + [-1], tokens[-1]
