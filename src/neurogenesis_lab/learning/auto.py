"""自动学习包装器 — learning 子包的仿真集成部分。

``AutoLearner`` 将规则发现/组合推理与仿真流自动集成，支持标量引擎
（``Network``）与向量化引擎（``VectorizedNetwork``）两条路径。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from neurogenesis_lab.config import ASCII_PRINTABLE_MAX, ASCII_PRINTABLE_MIN
from neurogenesis_lab.learning.episodes import (
    canonical_query_tokens,
    compute_diversity_metrics,
    extract_episode_sequences,
    parse_expr_list,
)
from neurogenesis_lab.learning.expression import PatternMiner, _parse_expression
from neurogenesis_lab.learning.rules import RuleComposer, RuleDiscovery, RuleStore
from neurogenesis_lab.protocols import TickSnapshot

if TYPE_CHECKING:
    from neurogenesis_lab.network import Network

MAX_EPISODES_PER_NEURON_PER_TICK = 16


@dataclass
class AutoLearner:
    """自动学习包装器 — 将学习引擎与仿真流自动集成

    每 N ticks 自动从神经元记忆采样，更新规则库，并给予预测奖励。

    用法:
        auto = AutoLearner(network, discovery)
        for t in range(1, ticks + 1):
            snapshot = network.tick(t, dt=dt)
            auto.on_tick(t, snapshot)  # 自动采样 + 学习 + 奖励
    """

    discovery: RuleDiscovery
    store: RuleStore = field(default_factory=RuleStore)
    miner: PatternMiner = field(default_factory=PatternMiner)

    # 配置
    learn_interval: int = 10  # 每 N ticks 执行一次学习
    min_samples: int = 3  # 最低采样数量
    prediction_reward: float = 0.1  # 预测正确能量奖励
    prediction_penalty: float = 0.02  # 预测错误能量惩罚
    max_rules: int = 500  # 规则库容量上限（LRU 淘汰）
    use_arithmetic_prior: bool = False  # 奖励/主准确率是否启用内置算术先验（默认 False 纯学习规则）
    suppress_echo: bool = False  # 同步到网络：无新 token 放电不转发旧 token，并启用记忆去重
    token_refractory_ticks: int = 8
    support_mode: str = "document"  # "document" 按序列去重数人头；"frequency" 按出现频次
    context_predictor: bool = False  # 末尾续写用左侧上下文后缀（trigram/bigram）而非只查左邻
    episode_readout: bool = False  # 学习与后缀评估按 episode 连续前缀读取，而非 128 槽环形缓冲

    # 干净探针数据集（纯文本计算，heldout_exprs 绝不注入网络或参与学习）
    train_exprs: str = ""
    heldout_exprs: str = ""

    # 统计
    rule_count: int = 0
    total_predictions: int = 0  # 参与评估的样本位数（各口径统一分母）
    correct_predictions: int = 0  # 当前策略（由 use_arithmetic_prior 决定）命中数
    total_rule_correct: int = 0  # 纯学习规则命中数（不含算术先验）
    total_rule_emitted: int = 0  # 纯学习规则给出非占位预测的样本位数
    total_prior_correct: int = 0  # 仅内置算术先验的命中数
    total_combined_correct: int = 0  # 旧口径（先验优先 + 规则回退）命中数
    _tick_correct: int = 0
    _tick_total: int = 0
    _tick_rule_correct: int = 0

    # 干净训练/留出探针累计统计（纯规则、先验、查表三路分开记）
    train_probe_total: int = 0
    train_rule_correct: int = 0
    train_rule_emitted: int = 0
    train_prior_correct: int = 0
    train_miner_correct: int = 0
    heldout_probe_total: int = 0
    heldout_rule_correct: int = 0
    heldout_rule_emitted: int = 0
    heldout_prior_correct: int = 0
    heldout_miner_correct: int = 0

    last_top_token_share: float = 0.0
    last_mean_memory_entropy: float = 0.0

    def __post_init__(self) -> None:
        self.discovery.support_mode = self.support_mode

    @staticmethod
    def _ratio(numerator: int, denominator: int) -> float:
        """安全计算比率，分母为 0 时返回 0.0。"""
        return numerator / denominator if denominator > 0 else 0.0

    def prediction_accuracy(self) -> float:
        """返回当前策略（默认纯学习规则）的累计命中率。

        分母为所有参与评估的样本位数（含规则未给出预测的样本）。

        Returns:
            准确率，范围 [0, 1]，无评估样本时返回 0.0。
        """
        return self._ratio(self.correct_predictions, self.total_predictions)

    def rule_accuracy(self) -> float:
        """纯学习规则（不含内置算术先验）的累计命中率（分母同 ``total_predictions``）。"""
        return self._ratio(self.total_rule_correct, self.total_predictions)

    def rule_coverage(self) -> float:
        """纯学习规则给出非占位（非 -1）预测的样本占比。"""
        return self._ratio(self.total_rule_emitted, self.total_predictions)

    def prior_accuracy(self) -> float:
        """仅内置硬编码算术先验的累计命中率（同分母对照口径）。"""
        return self._ratio(self.total_prior_correct, self.total_predictions)

    def combined_accuracy(self) -> float:
        """旧混合口径（先验优先、规则回退）的累计命中率，仅作对照展示。"""
        return self._ratio(self.total_combined_correct, self.total_predictions)

    def _predict_policies(
        self, composer: RuleComposer, query_seq: list[int]
    ) -> tuple[int, int, int, int]:
        """计算同一查询下的四种预测结果。

        Returns:
            ``(当前策略预测, 纯规则预测, 算术先验预测, 混合预测)``，未给出预测时为 -1。
        """
        rule_pred = int(composer.apply_rule_based(query_seq, missing_token=-1)[-1])
        prior_pred = int(composer.apply_arithmetic_prior(query_seq, missing_token=-1)[-1])
        combined_pred = prior_pred if prior_pred != -1 else rule_pred
        policy_pred = combined_pred if self.use_arithmetic_prior else rule_pred
        return policy_pred, rule_pred, prior_pred, combined_pred

    def _record_policy_counts(
        self, rule_pred: int, prior_pred: int, combined_pred: int, actual: int
    ) -> None:
        """累计各口径命中/覆盖统计（在 ``total_predictions`` 自增后调用）。"""
        if rule_pred != -1:
            self.total_rule_emitted += 1
            if rule_pred == actual:
                self.total_rule_correct += 1
                self._tick_rule_correct += 1
        if prior_pred != -1 and prior_pred == actual:
            self.total_prior_correct += 1
        if combined_pred != -1 and combined_pred == actual:
            self.total_combined_correct += 1

    def _learning_report(self) -> dict[str, float | int]:
        """生成各口径统一的指标字典（供 on_tick 与 get_summary 复用）。"""
        return {
            "prediction_accuracy": self.prediction_accuracy(),
            "rule_accuracy": self.rule_accuracy(),
            "rule_coverage": self.rule_coverage(),
            "prior_accuracy": self.prior_accuracy(),
            "combined_accuracy": self.combined_accuracy(),
            "heldout_accuracy": self._ratio(self.heldout_rule_correct, self.heldout_probe_total),
            "heldout_coverage": self._ratio(self.heldout_rule_emitted, self.heldout_probe_total),
            "heldout_prior_accuracy": self._ratio(
                self.heldout_prior_correct, self.heldout_probe_total
            ),
            "train_probe_accuracy": self._ratio(self.train_rule_correct, self.train_probe_total),
            "top_token_share": self.last_top_token_share,
            "mean_memory_entropy": self.last_mean_memory_entropy,
        }

    def on_tick(self, tick: int, snapshot: TickSnapshot, network: Network) -> dict:
        """每 tick 调用 — 采样、学习、预测奖励

        Args:
            tick: 当前 tick
            snapshot: Network.tick() 返回的 TickSnapshot
            network: 仿真网络实例

        Returns:
            学习报告字典，包含 rule_count、prediction_accuracy、heldout_accuracy、
            top_token_share、mean_memory_entropy 等
        """
        self._tick_correct = 0
        self._tick_total = 0
        self._tick_rule_correct = 0

        if hasattr(network, "suppress_echo"):
            network.suppress_echo = self.suppress_echo
        if hasattr(network, "token_refractory_ticks"):
            network.token_refractory_ticks = self.token_refractory_ticks
        self.discovery.support_mode = self.support_mode

        is_vectorized = all(
            hasattr(network, attr)
            for attr in ("token_memory", "token_mem_len", "token_mem_ptr", "energy")
        )

        self._update_diversity_metrics(network, is_vectorized)

        if is_vectorized:
            self._evaluate_predictions_vectorized(network)
            if tick % self.learn_interval == 0:
                self._learn_from_vectorized(network)
        else:
            self._evaluate_predictions(network)
            if tick % self.learn_interval == 0:
                self._learn_from_neurons(network)

        self._accumulate_clean_probes()

        report: dict[str, float | int] = {
            "rule_count": self.rule_count,
            "tick_predictions": self._tick_total,
            "tick_correct": self._tick_correct,
            "tick_rule_correct": self._tick_rule_correct,
            **self._learning_report(),
        }
        return report

    def _tokens_to_expression(self, tokens: list[int]) -> str:
        return "".join(chr(t) for t in tokens if ASCII_PRINTABLE_MIN <= t < ASCII_PRINTABLE_MAX)

    @staticmethod
    def _vectorized_token_rows(network: Any) -> dict[int, list[int]]:
        """提取向量化引擎各存活神经元按时间顺序排列的记忆 token 行。"""
        alive = np.asarray(network.alive, dtype=np.bool_)
        token_memory = np.asarray(network.token_memory, dtype=np.int32)
        token_mem_len = np.asarray(network.token_mem_len, dtype=np.int32)
        token_mem_ptr = np.asarray(network.token_mem_ptr, dtype=np.int32)

        if token_memory.ndim != 2 or token_memory.shape[0] == 0:
            return {}
        mem_size = token_memory.shape[1]
        if mem_size <= 0:
            return {}

        rows: dict[int, list[int]] = {}
        for idx in np.where(alive)[0]:
            length = int(token_mem_len[idx])
            if length <= 0:
                continue
            length = min(length, mem_size)
            ptr = int(token_mem_ptr[idx] % mem_size)
            start = (ptr - length) % mem_size
            row = token_memory[idx]
            if start + length <= mem_size:
                seq = row[start : start + length]
            else:
                split = mem_size - start
                seq = np.concatenate((row[start:], row[: length - split]))
            rows[int(idx)] = [int(x) for x in seq.tolist()]
        return rows

    def _episode_sequences_for_ep_mem(
        self, ep_mem: dict[int, dict[int, int]], min_len: int, max_ep_id: int | None
    ) -> list[list[int]]:
        excluded = {max_ep_id} if max_ep_id is not None else set()
        seqs = [seq for _ep_id, seq in extract_episode_sequences(ep_mem, min_len, excluded)]
        return seqs[-MAX_EPISODES_PER_NEURON_PER_TICK:]

    def _max_episode_id(self, ep_mems: list[dict[int, dict[int, int]]]) -> int | None:
        keys = [max(m) for m in ep_mems if m]
        return max(keys) if keys else None

    def _update_diversity_metrics(self, network: Any, is_vectorized: bool) -> None:
        sequences: list[list[int]] = []
        if is_vectorized:
            if self.episode_readout:
                ep_mems = getattr(network, "episode_mems", []) or []
                alive = np.asarray(network.alive, dtype=np.bool_)
                alive_mems = [ep_mems[int(i)] for i in np.where(alive)[0] if int(i) < len(ep_mems)]
                max_ep = self._max_episode_id(alive_mems)
                for ep_mem in alive_mems:
                    sequences.extend(self._episode_sequences_for_ep_mem(ep_mem, 2, max_ep))
            else:
                sequences = list(self._vectorized_token_rows(network).values())
        elif self.episode_readout:
            alive_ep_mems = [
                getattr(n, "episode_mem", {}) or {} for n in network.neurons.values() if n.alive
            ]
            max_ep = self._max_episode_id(alive_ep_mems)
            for ep_mem in alive_ep_mems:
                sequences.extend(self._episode_sequences_for_ep_mem(ep_mem, 2, max_ep))
        else:
            for neuron in network.neurons.values():
                if neuron.alive and len(neuron.mem) > 0:
                    sequences.append([event.token_id for event in list(neuron.mem)])

        self.last_top_token_share, self.last_mean_memory_entropy = compute_diversity_metrics(
            sequences
        )

    def _learn_from_neurons(self, network: Network) -> None:
        """从神经元记忆中提取样本并更新规则库"""
        samples: list[list[int]] = []
        expressions: list[str] = []

        if self.episode_readout:
            alive_ep_mems = [
                getattr(n, "episode_mem", {}) or {} for n in network.neurons.values() if n.alive
            ]
            max_ep = self._max_episode_id(alive_ep_mems)
            for neuron in network.neurons.values():
                if not neuron.alive:
                    continue
                ep_seqs = self._episode_sequences_for_ep_mem(
                    getattr(neuron, "episode_mem", {}) or {}, 3, max_ep
                )
                for seq in ep_seqs:
                    samples.append(seq)
                    raw_expr = self._tokens_to_expression(seq)
                    if "=" in raw_expr:
                        expressions.append(raw_expr)
        else:
            for neuron in network.neurons.values():
                if not neuron.alive:
                    continue
                tokens = [event.token_id for event in list(neuron.mem)]
                if len(tokens) >= 3:
                    samples.append(tokens)
                raw_expr = self._tokens_to_expression(tokens)
                if "=" in raw_expr:
                    expressions.append(raw_expr)

        self._apply_learning(samples, expressions)

    def _learn_from_vectorized(self, network: Any) -> None:
        """从向量化引擎 token_memory / episode_mems 中提取样本并更新规则库。"""
        samples: list[list[int]] = []
        expressions: list[str] = []

        if self.episode_readout:
            ep_mems = getattr(network, "episode_mems", []) or []
            alive = np.asarray(network.alive, dtype=np.bool_)
            alive_ep_mems = [ep_mems[int(i)] for i in np.where(alive)[0] if int(i) < len(ep_mems)]
            max_ep = self._max_episode_id(alive_ep_mems)
            for ep_mem in alive_ep_mems:
                for seq in self._episode_sequences_for_ep_mem(ep_mem, 3, max_ep):
                    samples.append(seq)
                    raw_expr = self._tokens_to_expression(seq)
                    if "=" in raw_expr:
                        expressions.append(raw_expr)
        else:
            for tokens in self._vectorized_token_rows(network).values():
                if len(tokens) >= 3:
                    samples.append(tokens)
                raw_expr = self._tokens_to_expression(tokens)
                if "=" in raw_expr:
                    expressions.append(raw_expr)

        self._apply_learning(samples, expressions)

    def _apply_learning(self, samples: list[list[int]], expressions: list[str]) -> None:
        if len(samples) >= self.min_samples:
            self.discovery.accumulate(self.store, samples)
            if self._ngram_rule_count() > self.max_rules:
                self._prune_rules()

        if expressions:
            self.miner.fit(expressions)

        self._sync_rule_count()

    def _evaluate_episode_sequences(
        self,
        composer: RuleComposer,
        per_owner_seqs: list[tuple[Any, list[list[int]]]],
    ) -> list[tuple[int, int]]:
        """按 episode 序列评估预测并返回每个所有者的 (hits, misses) 用于有界奖励。"""
        outcomes: list[tuple[int, int]] = []
        for owner, seqs in per_owner_seqs:
            hits = 0
            misses = 0
            for tokens in seqs:
                query_seq = list(tokens[:-1]) + [-1]
                actual = tokens[-1]
                policy_pred, rule_pred, prior_pred, combined_pred = self._predict_policies(
                    composer, query_seq
                )
                self._tick_total += 1
                self.total_predictions += 1
                self._record_policy_counts(rule_pred, prior_pred, combined_pred, actual)
                if policy_pred == actual and policy_pred != -1:
                    self._tick_correct += 1
                    self.correct_predictions += 1
                    hits += 1
                elif policy_pred != -1:
                    misses += 1
            outcomes.append((hits, misses))
        return outcomes

    def _evaluate_predictions(self, network: Network) -> None:
        """对每个活跃神经元评估预测并给予奖励/惩罚"""
        if self.episode_readout:
            if self.rule_count == 0:
                return
            composer = RuleComposer(store=self.store, context_predictor=self.context_predictor)
            alive = [n for n in network.neurons.values() if n.alive]
            max_ep = self._max_episode_id([getattr(n, "episode_mem", {}) or {} for n in alive])
            per_owner: list[tuple[Any, list[list[int]]]] = []
            for neuron in alive:
                seqs = self._episode_sequences_for_ep_mem(
                    getattr(neuron, "episode_mem", {}) or {}, 4, max_ep
                )
                if seqs:
                    per_owner.append((neuron, seqs))
            outcomes = self._evaluate_episode_sequences(composer, per_owner)
            for (neuron, _seqs), (hits, misses) in zip(per_owner, outcomes):
                if hits > misses:
                    neuron.energy += self.prediction_reward
                    neuron.prediction_hits += 1
                elif misses > hits:
                    neuron.energy = max(0.0, neuron.energy - self.prediction_penalty)
            return

        if self.rule_count == 0:
            return

        composer = RuleComposer(store=self.store, context_predictor=self.context_predictor)

        for neuron in network.neurons.values():
            if not neuron.alive:
                continue
            tokens = [event.token_id for event in list(neuron.mem)]
            if len(tokens) < 4:
                continue

            query_seq = list(tokens[:-1]) + [-1]
            actual = tokens[-1]
            policy_pred, rule_pred, prior_pred, combined_pred = self._predict_policies(
                composer, query_seq
            )

            self._tick_total += 1
            self.total_predictions += 1
            self._record_policy_counts(rule_pred, prior_pred, combined_pred, actual)

            if policy_pred == actual and policy_pred != -1:
                self._tick_correct += 1
                self.correct_predictions += 1
                neuron.energy += self.prediction_reward
                neuron.prediction_hits += 1
            elif policy_pred != -1:
                neuron.energy = max(0.0, neuron.energy - self.prediction_penalty)

    def _evaluate_predictions_vectorized(self, network: Any) -> None:
        """对向量化网络评估预测并批量执行奖励/惩罚。"""
        if self.episode_readout:
            if self.rule_count == 0:
                return
            ep_mems = getattr(network, "episode_mems", []) or []
            alive = np.asarray(network.alive, dtype=np.bool_)
            alive_indices = [int(i) for i in np.where(alive)[0] if int(i) < len(ep_mems)]
            max_ep = self._max_episode_id([ep_mems[i] for i in alive_indices])
            composer = RuleComposer(store=self.store, context_predictor=self.context_predictor)
            per_owner: list[tuple[int, list[list[int]]]] = []
            for idx in alive_indices:
                seqs = self._episode_sequences_for_ep_mem(ep_mems[idx], 4, max_ep)
                if seqs:
                    per_owner.append((idx, seqs))
            outcomes = self._evaluate_episode_sequences(composer, per_owner)
            hit_indices: list[int] = []
            miss_indices: list[int] = []
            for (idx, _seqs), (hits, misses) in zip(per_owner, outcomes):
                if hits > misses:
                    hit_indices.append(idx)
                elif misses > hits:
                    miss_indices.append(idx)
            if hit_indices:
                hit_arr = np.asarray(hit_indices, dtype=np.int64)
                network.energy[hit_arr] = network.energy[hit_arr] + self.prediction_reward
                network.prediction_hits[hit_arr] = network.prediction_hits[hit_arr] + 1
            if miss_indices:
                miss_arr = np.asarray(miss_indices, dtype=np.int64)
                network.energy[miss_arr] = np.maximum(
                    0.0, network.energy[miss_arr] - self.prediction_penalty
                )
            return

        if self.rule_count == 0:
            return

        rows = self._vectorized_token_rows(network)
        if not rows:
            return

        composer = RuleComposer(store=self.store, context_predictor=self.context_predictor)
        hit_indices = []
        miss_indices = []

        for idx, tokens in rows.items():
            if len(tokens) < 4:
                continue
            query_seq = list(tokens[:-1]) + [-1]
            actual = int(tokens[-1])
            policy_pred, rule_pred, prior_pred, combined_pred = self._predict_policies(
                composer, query_seq
            )

            self._tick_total += 1
            self.total_predictions += 1
            self._record_policy_counts(rule_pred, prior_pred, combined_pred, actual)

            if policy_pred == actual and policy_pred != -1:
                self._tick_correct += 1
                self.correct_predictions += 1
                hit_indices.append(idx)
            elif policy_pred != -1:
                miss_indices.append(idx)

        if hit_indices:
            hit_arr = np.asarray(hit_indices, dtype=np.int64)
            network.energy[hit_arr] = network.energy[hit_arr] + self.prediction_reward
            network.prediction_hits[hit_arr] = network.prediction_hits[hit_arr] + 1

        if miss_indices:
            miss_arr = np.asarray(miss_indices, dtype=np.int64)
            network.energy[miss_arr] = np.maximum(
                0.0, network.energy[miss_arr] - self.prediction_penalty
            )

    def _evaluate_clean_lists(self, exprs: list[str], composer: RuleComposer) -> dict[str, int]:
        counts = {
            "total": 0,
            "rule_correct": 0,
            "rule_emitted": 0,
            "prior_correct": 0,
            "miner_correct": 0,
        }
        for expr in exprs:
            q = canonical_query_tokens(expr)
            if q is None:
                continue
            query_seq, target_tok = q
            counts["total"] += 1
            _policy, rule_pred, prior_pred, _combined = self._predict_policies(composer, query_seq)
            if rule_pred != -1:
                counts["rule_emitted"] += 1
                if rule_pred == target_tok:
                    counts["rule_correct"] += 1
            if prior_pred == target_tok:
                counts["prior_correct"] += 1
            parsed = _parse_expression(expr)
            if parsed is not None:
                a, op, b, right = parsed
                if self.miner.lookup(a, op, b) == right:
                    counts["miner_correct"] += 1
        return counts

    def _accumulate_clean_probes(self) -> None:
        train_list = parse_expr_list(self.train_exprs)
        heldout_list = parse_expr_list(self.heldout_exprs)
        if not train_list and not heldout_list:
            return
        composer = RuleComposer(store=self.store, context_predictor=self.context_predictor)
        if train_list:
            c = self._evaluate_clean_lists(train_list, composer)
            self.train_probe_total += c["total"]
            self.train_rule_correct += c["rule_correct"]
            self.train_rule_emitted += c["rule_emitted"]
            self.train_prior_correct += c["prior_correct"]
            self.train_miner_correct += c["miner_correct"]
        if heldout_list:
            c = self._evaluate_clean_lists(heldout_list, composer)
            self.heldout_probe_total += c["total"]
            self.heldout_rule_correct += c["rule_correct"]
            self.heldout_rule_emitted += c["rule_emitted"]
            self.heldout_prior_correct += c["prior_correct"]
            self.heldout_miner_correct += c["miner_correct"]

    def evaluate_probes(self) -> dict[str, Any]:
        """返回当前（非累计）规则库/查表/先验在干净训练集与留出集上的瞬时表现。"""
        composer = RuleComposer(store=self.store, context_predictor=self.context_predictor)
        train_list = parse_expr_list(self.train_exprs)
        heldout_list = parse_expr_list(self.heldout_exprs)

        def _detail_list(exprs: list[str]) -> list[dict[str, Any]]:
            details: list[dict[str, Any]] = []
            for expr in exprs:
                q = canonical_query_tokens(expr)
                if q is None:
                    continue
                query_seq, target_tok = q
                _p, rule_pred, prior_pred, _c = self._predict_policies(composer, query_seq)
                parsed = _parse_expression(expr)
                miner_pred = self.miner.lookup(parsed[0], parsed[1], parsed[2]) if parsed else None
                details.append(
                    {
                        "expr": expr,
                        "expected": chr(target_tok),
                        "rule_pred": chr(rule_pred) if rule_pred != -1 else None,
                        "prior_pred": chr(prior_pred) if prior_pred != -1 else None,
                        "miner_pred": miner_pred,
                    }
                )
            return details

        tc = self._evaluate_clean_lists(train_list, composer)
        hc = self._evaluate_clean_lists(heldout_list, composer)
        return {
            "train_rule_accuracy": self._ratio(tc["rule_correct"], tc["total"]),
            "train_rule_coverage": self._ratio(tc["rule_emitted"], tc["total"]),
            "heldout_rule_accuracy": self._ratio(hc["rule_correct"], hc["total"]),
            "heldout_rule_coverage": self._ratio(hc["rule_emitted"], hc["total"]),
            "train_prior_accuracy": self._ratio(tc["prior_correct"], tc["total"]),
            "heldout_prior_accuracy": self._ratio(hc["prior_correct"], hc["total"]),
            "train_miner_accuracy": self._ratio(tc["miner_correct"], tc["total"]),
            "heldout_miner_accuracy": self._ratio(hc["miner_correct"], hc["total"]),
            "train_details": _detail_list(train_list),
            "heldout_details": _detail_list(heldout_list),
        }

    def _ngram_rule_count(self) -> int:
        """返回当前 trigram 与 bigram 规则条目总数。"""
        return len(self.store.trigram_support) + len(self.store.bigram_support)

    def _sync_rule_count(self) -> None:
        """按当前各存储真实长度重算 rule_count，避免跨周期累加漂移。"""
        self.rule_count = self._ngram_rule_count() + len(self.miner.table)

    def _prune_rules(self) -> None:
        """按真 LRU 顺序将规则库淘汰至 max_rules 容量以内。"""
        tri_cap = max(0, self.max_rules) // 2
        bi_cap = max(0, self.max_rules) - tri_cap
        self.store.evict_lru(tri_cap, bi_cap)
        self._sync_rule_count()

    def get_summary(self) -> dict[str, Any]:
        """返回学习引擎摘要统计（含瞬时探针表现与留出集逐题预测明细）。"""
        return {
            "rule_count": self.rule_count,
            "trigram_rules": len(self.store.trigram_support),
            "bigram_rules": len(self.store.bigram_support),
            "pattern_rules": len(self.miner.table),
            "total_predictions": self.total_predictions,
            "correct_predictions": self.correct_predictions,
            "use_arithmetic_prior": self.use_arithmetic_prior,
            "support_mode": self.support_mode,
            "context_predictor": self.context_predictor,
            "episode_readout": self.episode_readout,
            "suppress_echo": self.suppress_echo,
            "top_ngram_rules": self._top_ngram_snapshot(),
            **self._learning_report(),
            **self.evaluate_probes(),
        }

    def _top_ngram_snapshot(self, k: int = 10) -> list[dict[str, Any]]:
        tri_items = sorted(self.store.trigram_support.items(), key=lambda kv: kv[1], reverse=True)[
            :k
        ]
        return [
            {
                "tokens": list(key),
                "symbols": [chr(t) if 32 <= t < 127 else str(t) for t in key],
                "support": int(support),
            }
            for key, support in tri_items
        ]
