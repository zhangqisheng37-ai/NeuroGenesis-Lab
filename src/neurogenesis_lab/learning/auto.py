"""自动学习包装器 — learning 子包的仿真集成部分。

``AutoLearner`` 将规则发现/组合推理与仿真流自动集成，支持标量引擎
（``Network``）与向量化引擎（``VectorizedNetwork``）两条路径。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from neurogenesis_lab.config import ASCII_PRINTABLE_MIN, ASCII_PRINTABLE_MAX
from neurogenesis_lab.learning.expression import PatternMiner
from neurogenesis_lab.learning.rules import RuleComposer, RuleDiscovery, RuleStore
from neurogenesis_lab.protocols import TickSnapshot

if TYPE_CHECKING:
    from neurogenesis_lab.network import Network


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

    # 统计
    rule_count: int = 0
    total_predictions: int = 0  # 参与评估的样本位数（各口径统一分母）
    correct_predictions: int = 0  # 当前策略（由 use_arithmetic_prior 决定）命中数
    total_rule_correct: int = 0  # 纯学习规则命中数（不含算术先验）
    total_rule_emitted: int = 0  # 纯学习规则给出非占位预测的样本位数
    total_prior_correct: int = 0  # 仅内置算术先验的命中数
    total_combined_correct: int = 0  # 旧口径（先验优先 + 规则回退）命中数
    _tick_correct: int = 0  # 当前 tick 的正确预测数
    _tick_total: int = 0  # 当前 tick 的总预测数
    _tick_rule_correct: int = 0  # 当前 tick 纯学习规则命中数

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
        }

    def on_tick(self, tick: int, snapshot: TickSnapshot, network: "Network") -> dict:
        """每 tick 调用 — 采样、学习、预测奖励

        Args:
            tick: 当前 tick
            snapshot: Network.tick() 返回的 TickSnapshot
            network: 仿真网络实例

        Returns:
            学习报告字典，包含 rule_count、prediction_accuracy（纯规则/当前策略口径）、
            rule_accuracy、rule_coverage、prior_accuracy、combined_accuracy 等
        """
        self._tick_correct = 0
        self._tick_total = 0
        self._tick_rule_correct = 0

        is_vectorized = all(
            hasattr(network, attr)
            for attr in ("token_memory", "token_mem_len", "token_mem_ptr", "energy")
        )

        if is_vectorized:
            self._evaluate_predictions_vectorized(network)
            if tick % self.learn_interval == 0:
                self._learn_from_vectorized(network)
        else:
            # 对活跃神经元进行预测验证
            self._evaluate_predictions(network)

            # 按间隔执行学习
            if tick % self.learn_interval == 0:
                self._learn_from_neurons(network)

        report: dict[str, float | int] = {
            "rule_count": self.rule_count,
            "tick_predictions": self._tick_total,
            "tick_correct": self._tick_correct,
            "tick_rule_correct": self._tick_rule_correct,
            **self._learning_report(),
        }
        return report

    def _learn_from_neurons(self, network: "Network") -> None:
        """从神经元记忆中提取样本并更新规则库"""
        samples: list[list[int]] = []
        expressions: list[str] = []

        for neuron in network.neurons.values():
            if not neuron.alive:
                continue
            # 从记忆中提取 token 序列
            tokens = [event.token_id for event in list(neuron.mem)]
            if len(tokens) >= 3:
                samples.append(tokens)
            # 提取表达式字符串
            raw_expr = "".join(
                chr(t) for t in tokens if ASCII_PRINTABLE_MIN <= t < ASCII_PRINTABLE_MAX
            )
            if "=" in raw_expr:
                expressions.append(raw_expr)

        if len(samples) >= self.min_samples:
            # 增量累积 N-gram 支持度并刷新访问顺序（保留跨窗口学习成果）
            self.discovery.accumulate(self.store, samples)
            if self._ngram_rule_count() > self.max_rules:
                self._prune_rules()

        if expressions:
            # 更新符号模式表
            self.miner.fit(expressions)

        self._sync_rule_count()

    def _learn_from_vectorized(self, network: Any) -> None:
        """从向量化引擎 token_memory 中提取样本并更新规则库。"""
        samples: list[list[int]] = []
        expressions: list[str] = []

        alive = np.asarray(network.alive, dtype=np.bool_)
        token_memory = np.asarray(network.token_memory, dtype=np.int32)
        token_mem_len = np.asarray(network.token_mem_len, dtype=np.int32)
        token_mem_ptr = np.asarray(network.token_mem_ptr, dtype=np.int32)

        if token_memory.ndim != 2 or token_memory.shape[0] == 0:
            return

        mem_size = token_memory.shape[1]
        if mem_size <= 0:
            return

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
            tokens = [int(x) for x in seq.tolist()]
            if len(tokens) >= 3:
                samples.append(tokens)
            raw_expr = "".join(
                chr(t) for t in tokens if ASCII_PRINTABLE_MIN <= t < ASCII_PRINTABLE_MAX
            )
            if "=" in raw_expr:
                expressions.append(raw_expr)

        if len(samples) >= self.min_samples:
            self.discovery.accumulate(self.store, samples)
            if self._ngram_rule_count() > self.max_rules:
                self._prune_rules()

        if expressions:
            self.miner.fit(expressions)

        self._sync_rule_count()

    def _evaluate_predictions(self, network: "Network") -> None:
        """对每个活跃神经元评估预测并给予奖励/惩罚"""
        if self.rule_count == 0:
            return  # 规则库为空时跳过

        composer = RuleComposer(store=self.store)

        for neuron in network.neurons.values():
            if not neuron.alive:
                continue
            tokens = [event.token_id for event in list(neuron.mem)]
            if len(tokens) < 4:
                continue

            # 用前 N-1 个 token 预测最后一个
            query_seq = list(tokens[:-1]) + [-1]  # -1 为占位符
            actual = tokens[-1]
            policy_pred, rule_pred, prior_pred, combined_pred = self._predict_policies(
                composer, query_seq
            )

            self._tick_total += 1
            self.total_predictions += 1
            self._record_policy_counts(rule_pred, prior_pred, combined_pred, actual)

            if policy_pred == actual and policy_pred != -1:
                # 预测正确 — 奖励
                self._tick_correct += 1
                self.correct_predictions += 1
                neuron.energy += self.prediction_reward
                neuron.prediction_hits += 1
            elif policy_pred != -1:
                # 预测错误 — 轻微惩罚
                neuron.energy = max(0.0, neuron.energy - self.prediction_penalty)

    def _evaluate_predictions_vectorized(self, network: Any) -> None:
        """对向量化网络评估预测并批量执行奖励/惩罚。"""
        if self.rule_count == 0:
            return

        alive = np.asarray(network.alive, dtype=np.bool_)
        token_memory = np.asarray(network.token_memory, dtype=np.int32)
        token_mem_len = np.asarray(network.token_mem_len, dtype=np.int32)
        token_mem_ptr = np.asarray(network.token_mem_ptr, dtype=np.int32)

        if token_memory.ndim != 2 or token_memory.shape[0] == 0:
            return

        mem_size = token_memory.shape[1]
        if mem_size <= 0:
            return

        composer = RuleComposer(store=self.store)
        hit_indices: list[int] = []
        miss_indices: list[int] = []

        for idx in np.where(alive)[0]:
            length = int(token_mem_len[idx])
            if length < 4:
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
            tokens = [int(x) for x in seq.tolist()]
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
                hit_indices.append(int(idx))
            elif policy_pred != -1:
                miss_indices.append(int(idx))

        if hit_indices:
            hit_arr = np.asarray(hit_indices, dtype=np.int64)
            network.energy[hit_arr] = network.energy[hit_arr] + self.prediction_reward
            network.prediction_hits[hit_arr] = network.prediction_hits[hit_arr] + 1

        if miss_indices:
            miss_arr = np.asarray(miss_indices, dtype=np.int64)
            network.energy[miss_arr] = np.maximum(
                0.0,
                network.energy[miss_arr] - self.prediction_penalty,
            )

    def _ngram_rule_count(self) -> int:
        """返回当前 trigram 与 bigram 规则条目总数。"""
        return len(self.store.trigram_support) + len(self.store.bigram_support)

    def _sync_rule_count(self) -> None:
        """按当前各存储真实长度重算 rule_count，避免跨周期累加漂移。"""
        self.rule_count = self._ngram_rule_count() + len(self.miner.table)

    def _prune_rules(self) -> None:
        """按真 LRU 顺序将规则库淘汰至 max_rules 容量以内。

        OrderedDict 头部为最久未访问（本窗口未再出现且未被查询命中）的规则，
        从头部弹出；查询命中与增量累积会调用 ``move_to_end`` 刷新位置。
        """
        tri_cap = max(0, self.max_rules) // 2
        bi_cap = max(0, self.max_rules) - tri_cap
        self.store.evict_lru(tri_cap, bi_cap)
        self._sync_rule_count()

    def get_summary(self) -> dict[str, float | int | bool]:
        """返回学习引擎摘要统计。

        Returns:
            包含 rule_count、各口径准确率与 rule_coverage 的字典。
        """
        return {
            "rule_count": self.rule_count,
            "trigram_rules": len(self.store.trigram_support),
            "bigram_rules": len(self.store.bigram_support),
            "pattern_rules": len(self.miner.table),
            "total_predictions": self.total_predictions,
            "correct_predictions": self.correct_predictions,
            "use_arithmetic_prior": self.use_arithmetic_prior,
            **self._learning_report(),
        }
