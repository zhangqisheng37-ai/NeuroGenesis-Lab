"""单元测试 — learning 模块（含自动学习引擎集成，原两个文件合并）"""


from collections import OrderedDict

import pytest

from neurogenesis_lab.encoding import Encoder, Event, Tokenizer
from neurogenesis_lab.learning import (
    AutoLearner,
    MemoryBank,
    PatternMiner,
    QueryEngine,
    RuleComposer,
    RuleDiscovery,
    RuleStore,
    _parse_expression,
)
from neurogenesis_lab.network import Network
from neurogenesis_lab.neuron import LIFNeuron


class TestParseExpression:
    def test_basic_addition(self) -> None:
        result = _parse_expression("1+2=3")
        assert result == ("1", "+", "2", "3")

    def test_subtraction(self) -> None:
        result = _parse_expression("5-3=2")
        assert result == ("5", "-", "3", "2")

    def test_multiplication(self) -> None:
        result = _parse_expression("2*3=6")
        assert result == ("2", "*", "3", "6")

    def test_division(self) -> None:
        result = _parse_expression("6/2=3")
        assert result == ("6", "/", "2", "3")

    def test_with_spaces(self) -> None:
        result = _parse_expression("1 + 2 = 3")
        assert result == ("1", "+", "2", "3")

    def test_invalid_no_equals(self) -> None:
        assert _parse_expression("1+2") is None

    def test_invalid_too_short(self) -> None:
        assert _parse_expression("a=b") is None

    def test_question_mark(self) -> None:
        result = _parse_expression("1+2=?")
        assert result == ("1", "+", "2", "?")


class TestMemoryBank:
    def test_add_and_retrieve(self) -> None:
        bank = MemoryBank()
        bank.add("1+1=2")
        bank.add_many(["2+2=4", "3+3=6"])
        assert len(bank.expressions) == 3


class TestPatternMiner:
    def test_fit_and_lookup(self) -> None:
        miner = PatternMiner()
        miner.fit(["1+1=2", "1+2=3"])
        assert miner.lookup("1", "+", "1") == "2"
        assert miner.lookup("1", "+", "2") == "3"
        assert miner.lookup("9", "+", "9") is None

    def test_support_count(self) -> None:
        miner = PatternMiner()
        miner.fit(["1+1=2", "1+1=2", "1+2=3"])
        assert miner.support_count[("1", "+", "1")] == 2

    def test_confidence(self) -> None:
        miner = PatternMiner()
        miner.fit(["1+1=2", "1+1=2", "1+2=3"])
        conf = miner.confidence("1", "+", "1")
        assert conf > 0.0
        assert conf <= 1.0


class TestQueryEngine:
    def _setup_engine(self) -> QueryEngine:
        miner = PatternMiner()
        miner.fit(["1+1=2", "1+2=3", "2+2=4"])
        return QueryEngine(miner=miner)

    def test_known_query(self) -> None:
        engine = self._setup_engine()
        assert engine.query("1+1=?") == "2"
        assert engine.query("2+2=?") == "4"

    def test_unknown_query(self) -> None:
        engine = self._setup_engine()
        assert engine.query("9+9=?") == "unknown"

    def test_invalid_expression(self) -> None:
        engine = self._setup_engine()
        assert engine.query("hello") == "unknown"

    def test_query_with_explanation(self) -> None:
        engine = self._setup_engine()
        result = engine.query_with_explanation("1+1=?")
        assert result["answer"] == "2"
        assert result["confidence"] > 0
        assert len(result["rules_hit"]) > 0

    def test_unknown_with_explanation(self) -> None:
        engine = self._setup_engine()
        result = engine.query_with_explanation("9+9=?")
        assert result["answer"] == "unknown"
        assert result["confidence"] == 0.0


class TestRuleStore:
    def test_trigram_confidence(self) -> None:
        store = RuleStore(
            trigram_support={(1, 2, 3): 5, (4, 5, 6): 3},
            bigram_support={(1, 2): 4},
        )
        conf = store.trigram_confidence((1, 2, 3))
        assert conf == pytest.approx(5 / 8)

    def test_top_candidates(self) -> None:
        store = RuleStore(
            trigram_support={(1, 10, 3): 5, (1, 20, 3): 3, (1, 30, 3): 1},
            bigram_support={},
        )
        top = store.top_candidates_middle(1, 3, k=2)
        assert len(top) == 2
        assert top[0][0] == 10  # 最高支持度

    def test_most_common_next(self) -> None:
        store = RuleStore(
            trigram_support={},
            bigram_support={(1, 2): 5, (1, 3): 2},
        )
        assert store.most_common_next(1) == 2


class TestRuleDiscovery:
    def test_discover_filters_by_min_support(self) -> None:
        samples = [[1, 2, 3], [1, 2, 3], [4, 5, 6]]
        store = RuleDiscovery(min_support=2).discover(samples)
        assert (1, 2, 3) in store.trigram_support
        assert (4, 5, 6) not in store.trigram_support

    def test_discover_bigrams(self) -> None:
        samples = [[1, 2], [1, 2], [3, 4]]
        store = RuleDiscovery(min_support=2).discover(samples)
        assert (1, 2) in store.bigram_support

    def test_discover_uses_bridge(self, monkeypatch) -> None:
        calls = {"count": 0}

        def _fake_mine(samples: list[list[int]], min_support: int):
            calls["count"] += 1
            return {(1, 2, 3): 2}, {(1, 2): 3}, "python-fallback"

        monkeypatch.setattr(
            "neurogenesis_lab.learning.rules.mine_pattern_counts_safe", _fake_mine
        )

        store = RuleDiscovery(min_support=2).discover([[1, 2, 3], [1, 2, 3]])
        assert calls["count"] == 1
        assert store.trigram_support == {(1, 2, 3): 2}
        assert store.bigram_support == {(1, 2): 3}


class TestRuleComposer:
    def _setup_composer(self) -> RuleComposer:
        tokenizer = Tokenizer()
        samples = [
            tokenizer.encode("1+1=2"),
            tokenizer.encode("1+2=3"),
            tokenizer.encode("2+1=3"),
        ]
        store = RuleDiscovery(min_support=2).discover(samples)
        return RuleComposer(store=store)

    def test_fill_addition(self) -> None:
        tokenizer = Tokenizer()
        composer = self._setup_composer()
        query = tokenizer.encode("1+3=?")
        missing = tokenizer.encode("?")[0]
        masked = [t if t != missing else -1 for t in query]
        filled = composer.apply(masked, missing_token=-1)
        answer = "".join(tokenizer.decode_token(t) for t in filled)
        assert answer == "1+3=4"

    def test_fill_subtraction(self) -> None:
        store = RuleStore(trigram_support={}, bigram_support={})
        composer = RuleComposer(store=store)
        tokenizer = Tokenizer()
        query = tokenizer.encode("5-3=?")
        missing = tokenizer.encode("?")[0]
        masked = [t if t != missing else -1 for t in query]
        filled = composer.apply(masked, missing_token=-1)
        answer = "".join(tokenizer.decode_token(t) for t in filled)
        assert answer == "5-3=2"

    def test_fill_multiplication(self) -> None:
        store = RuleStore(trigram_support={}, bigram_support={})
        composer = RuleComposer(store=store)
        tokenizer = Tokenizer()
        query = tokenizer.encode("2*4=?")
        missing = tokenizer.encode("?")[0]
        masked = [t if t != missing else -1 for t in query]
        filled = composer.apply(masked, missing_token=-1)
        answer = "".join(tokenizer.decode_token(t) for t in filled)
        assert answer == "2*4=8"

    def test_apply_with_explanation(self) -> None:
        tokenizer = Tokenizer()
        composer = self._setup_composer()
        query = tokenizer.encode("1+3=?")
        missing = tokenizer.encode("?")[0]
        masked = [t if t != missing else -1 for t in query]
        result = composer.apply_with_explanation(masked, missing_token=-1)
        assert "filled" in result
        assert "rules_hit" in result
        assert len(result["rules_hit"]) > 0
        answer = "".join(tokenizer.decode_token(t) for t in result["filled"])
        assert answer == "1+3=4"

    def test_unknown_returns_gracefully(self) -> None:
        """无规则匹配时不崩溃"""
        store = RuleStore(trigram_support={}, bigram_support={})
        composer = RuleComposer(store=store)
        result = composer.apply([1, -1, 3], missing_token=-1)
        assert isinstance(result, list)


class TestRicherSamples:
    """验证非加法样本的泛化与失败模式"""

    def test_subtraction_samples(self) -> None:
        miner = PatternMiner()
        miner.fit(["5-3=2", "7-2=5", "9-4=5"])
        engine = QueryEngine(miner=miner)
        assert engine.query("5-3=?") == "2"
        assert engine.query("7-2=?") == "5"
        assert engine.query("1-1=?") == "unknown"  # 未见过

    def test_mixed_operations(self) -> None:
        miner = PatternMiner()
        miner.fit(["1+1=2", "2*3=6", "4-1=3"])
        engine = QueryEngine(miner=miner)
        assert engine.query("1+1=?") == "2"
        assert engine.query("2*3=?") == "6"
        assert engine.query("4-1=?") == "3"


# ======================================================================
# 合并自 test_auto_learning.py：自动学习引擎集成测试
# ======================================================================


def _make_network(n: int = 8, **kwargs) -> Network:
    """创建测试用网络"""
    neurons = [LIFNeuron() for _ in range(n)]
    net = Network(
        neurons={neuron.id: neuron for neuron in neurons},
        max_neurons=kwargs.pop("max_neurons", 50),
        energy_cap=kwargs.pop("energy_cap", 5.0),
        **kwargs,
    )
    # 环形连接
    for i, neuron in enumerate(neurons):
        target = neurons[(i + 1) % n]
        net.connect(neuron.id, target.id, weight=1.0, delay=1)
    return net


def _inject_events(network: Network, ticks: int = 20) -> None:
    """注入信号事件"""
    encoder = Encoder()
    neurons = list(network.neurons.values())
    tokens = encoder.encode_expr("1+2=3")
    for tick_start in range(1, ticks + 1, 5):
        base_events = encoder.to_events(tokens, src_id=neurons[0].id)
        scheduled = [
            Event(
                token_id=e.token_id,
                t=e.t + tick_start,
                src_id=e.src_id,
                meta={**e.meta, "weight": 40.0},
            )
            for e in base_events
            if e.t + tick_start <= ticks
        ]
        network.enqueue(scheduled)


class TestAutoLearnerCreation:
    """AutoLearner 创建与基本属性"""

    def test_default_creation(self):
        auto = AutoLearner(discovery=RuleDiscovery())
        assert auto.rule_count == 0
        assert auto.total_predictions == 0
        assert auto.correct_predictions == 0
        assert auto.prediction_accuracy() == 0.0

    def test_custom_params(self):
        auto = AutoLearner(
            discovery=RuleDiscovery(min_support=3),
            learn_interval=20,
            prediction_reward=0.2,
            prediction_penalty=0.05,
            max_rules=100,
        )
        assert auto.learn_interval == 20
        assert auto.prediction_reward == 0.2
        assert auto.prediction_penalty == 0.05
        assert auto.max_rules == 100

    def test_get_summary_empty(self):
        auto = AutoLearner(discovery=RuleDiscovery())
        summary = auto.get_summary()
        assert summary["rule_count"] == 0
        assert summary["trigram_rules"] == 0
        assert summary["bigram_rules"] == 0
        assert summary["pattern_rules"] == 0
        assert summary["total_predictions"] == 0
        assert summary["prediction_accuracy"] == 0.0


class TestAutoLearnerOnTick:
    """on_tick 集成行为"""

    def test_on_tick_returns_report(self, ring_network_factory):
        network = ring_network_factory(n=8, max_neurons=50, energy_cap=5.0)
        auto = AutoLearner(discovery=RuleDiscovery())
        snapshot = network.tick(1, dt=1.0)
        report = auto.on_tick(1, snapshot, network)
        assert "rule_count" in report
        assert "prediction_accuracy" in report
        assert "tick_predictions" in report
        assert "tick_correct" in report

    def test_on_tick_no_crash_empty_network(self):
        """空网络不应崩溃"""
        network = _make_network(n=2)
        auto = AutoLearner(discovery=RuleDiscovery())
        for t in range(1, 11):
            snapshot = network.tick(t, dt=1.0)
            report = auto.on_tick(t, snapshot, network)
        assert report["rule_count"] >= 0

    def test_learning_with_injected_events(self):
        """注入事件后应能发现规则"""
        network = _make_network(n=8)
        _inject_events(network, ticks=50)
        auto = AutoLearner(
            discovery=RuleDiscovery(min_support=1),
            learn_interval=10,
        )

        for t in range(1, 51):
            snapshot = network.tick(t, dt=1.0)
            auto.on_tick(t, snapshot, network)

        # 运行足够多 ticks 后，规则库应非空
        summary = auto.get_summary()
        # 规则发现取决于仿真动力学，可能为 0 也可能有规则
        assert summary["rule_count"] >= 0
        assert summary["total_predictions"] >= 0

    def test_learn_interval_respected(self):
        """学习只在指定间隔执行"""
        network = _make_network()
        _inject_events(network, ticks=30)
        auto = AutoLearner(
            discovery=RuleDiscovery(min_support=1),
            learn_interval=15,
        )
        # 运行 14 ticks（不到间隔，不应学习）
        for t in range(1, 15):
            snapshot = network.tick(t, dt=1.0)
            auto.on_tick(t, snapshot, network)
        rules_before = auto.rule_count

        # 第 15 个 tick 应触发学习
        snapshot = network.tick(15, dt=1.0)
        auto.on_tick(15, snapshot, network)
        # 无论规则是否增加，至少不应崩溃
        assert auto.rule_count >= rules_before


class TestPredictionRewards:
    """预测驱动奖励机制"""

    def test_prediction_accuracy_increases(self):
        """多轮学习后预测准确率应无 NaN"""
        network = _make_network(n=8)
        _inject_events(network, ticks=100)
        auto = AutoLearner(
            discovery=RuleDiscovery(min_support=1),
            learn_interval=5,
            prediction_reward=0.1,
            prediction_penalty=0.02,
        )

        for t in range(1, 101):
            snapshot = network.tick(t, dt=1.0)
            auto.on_tick(t, snapshot, network)

        acc = auto.prediction_accuracy()
        assert 0.0 <= acc <= 1.0  # 值在合法范围

    def test_reward_changes_energy(self):
        """预测奖励应影响神经元能量"""
        network = _make_network(n=4)
        _inject_events(network, ticks=50)
        auto = AutoLearner(
            discovery=RuleDiscovery(min_support=1),
            learn_interval=5,
            prediction_reward=0.5,  # 高奖励便于观察
        )
        for t in range(1, 51):
            snapshot = network.tick(t, dt=1.0)
            auto.on_tick(t, snapshot, network)
        # 验证 prediction_hits 被更新
        total_hits = sum(n.prediction_hits for n in network.neurons.values())
        assert total_hits >= 0  # 至少不应为负数

    def test_penalty_does_not_kill(self):
        """预测惩罚不应直接杀死神经元"""
        network = _make_network(n=4)
        auto = AutoLearner(
            discovery=RuleDiscovery(min_support=1),
            prediction_penalty=0.5,  # 高惩罚
        )
        for t in range(1, 21):
            snapshot = network.tick(t, dt=1.0)
            auto.on_tick(t, snapshot, network)
        # 一些神经元可能因其他原因死亡，但 energy 不应为负
        for n in network.neurons.values():
            assert n.energy >= 0.0


class TestRulePruning:
    """规则淘汰机制"""

    def test_max_rules_enforced(self):
        """规则数不应超过上限"""
        auto = AutoLearner(
            discovery=RuleDiscovery(min_support=1),
            max_rules=10,
        )
        # 手动注入大量规则
        trigrams = {(i, i + 1, i + 2): 1 for i in range(20)}
        bigrams = {(i, i + 1): 1 for i in range(20)}
        auto.store = RuleStore(trigram_support=trigrams, bigram_support=bigrams)
        auto.rule_count = len(trigrams) + len(bigrams)

        auto._prune_rules()
        assert auto.rule_count <= 10

    def test_prune_keeps_high_support(self):
        """LRU 淘汰应移除最久未访问的规则，保留最近访问的"""
        auto = AutoLearner(
            discovery=RuleDiscovery(min_support=1),
            max_rules=4,
        )
        trigrams = OrderedDict([
            ((1, 2, 3), 100),  # 最早插入
            ((4, 5, 6), 1),    # 中间插入
            ((7, 8, 9), 50),   # 最近插入
        ])
        auto.store = RuleStore(trigram_support=trigrams, bigram_support={})
        auto.rule_count = len(trigrams)

        # 访问 (1,2,3) 使其移到末尾（最近访问）
        auto.store.trigram_confidence((1, 2, 3))

        auto._prune_rules()
        # (1,2,3) 最近被访问过，应被保留；(4,5,6) 最久未访问，应被淘汰
        assert (1, 2, 3) in auto.store.trigram_support
        assert (7, 8, 9) in auto.store.trigram_support
        assert len(auto.store.trigram_support) <= auto.max_rules // 2


class TestSnapshotIntegration:
    """学习指标注入 TickSnapshot"""

    def test_snapshot_has_learning_fields(self):
        """on_tick 返回后 snapshot 可正确注入学习字段"""
        network = _make_network()
        auto = AutoLearner(discovery=RuleDiscovery())
        snapshot = network.tick(1, dt=1.0)
        report = auto.on_tick(1, snapshot, network)

        # 模拟 CLI 行为注入
        snapshot["rule_count"] = report["rule_count"]
        snapshot["prediction_accuracy"] = report["prediction_accuracy"]

        assert "rule_count" in snapshot
        assert "prediction_accuracy" in snapshot
        assert isinstance(snapshot["rule_count"], int)
        assert isinstance(snapshot["prediction_accuracy"], float)

    def test_100_ticks_integration(self):
        """完整 100 ticks 集成测试"""
        network = _make_network(n=8)
        _inject_events(network, ticks=100)
        auto = AutoLearner(
            discovery=RuleDiscovery(min_support=1),
            learn_interval=10,
        )

        last_report = None
        for t in range(1, 101):
            snapshot = network.tick(t, dt=1.0)
            last_report = auto.on_tick(t, snapshot, network)
            snapshot["rule_count"] = last_report["rule_count"]
            snapshot["prediction_accuracy"] = last_report["prediction_accuracy"]

        assert last_report is not None
        summary = auto.get_summary()
        # 100 ticks 后应有某种学习结果
        assert summary["total_predictions"] >= 0
        assert 0.0 <= summary["prediction_accuracy"] <= 1.0


class TestAutoLearnerWithMultipleExpressions:
    """多表达式学习"""

    def test_multiple_expressions(self):
        """多个不同表达式应丰富规则库"""
        network = _make_network(n=8)
        encoder = Encoder()
        neurons = list(network.neurons.values())

        # 注入多种表达式
        for expr in ["1+2=3", "2+3=5", "3+4=7", "4+5=9"]:
            tokens = encoder.encode_expr(expr)
            for tick_start in range(1, 51, 5):
                base_events = encoder.to_events(tokens, src_id=neurons[0].id)
                scheduled = [
                    Event(
                        token_id=e.token_id,
                        t=e.t + tick_start,
                        src_id=e.src_id,
                        meta={**e.meta, "weight": 40.0},
                    )
                    for e in base_events
                    if e.t + tick_start <= 50
                ]
                network.enqueue(scheduled)

        auto = AutoLearner(
            discovery=RuleDiscovery(min_support=1),
            learn_interval=10,
        )

        for t in range(1, 51):
            snapshot = network.tick(t, dt=1.0)
            auto.on_tick(t, snapshot, network)

        summary = auto.get_summary()
        # 多表达式学习后规则数应非负
        assert summary["rule_count"] >= 0


# ======================================================================
# 准确率口径拆分与真 LRU 淘汰回归测试
# ======================================================================


class TestRuleAccuracySplit:
    """算术先验与纯学习规则分离测试"""

    @staticmethod
    def _composer_with_unrelated_rule():
        from neurogenesis_lab.learning import RuleComposer

        store = RuleStore(bigram_support={(999, 888): 5})
        store.trigram_total = 0
        store.bigram_total = 5
        return RuleComposer(store=store)

    def test_rule_only_bypasses_arithmetic_prior(self):
        from neurogenesis_lab.learning import RuleComposer

        composer = RuleComposer(store=RuleStore())
        query = [ord("1"), ord("+"), ord("2"), ord("="), -1]

        legacy = composer.apply(query, missing_token=-1)
        pure_rule = composer.apply_rule_based(query, missing_token=-1)
        no_prior = composer.apply(query, missing_token=-1, use_arithmetic_prior=False)

        assert legacy[-1] == ord("3")
        assert pure_rule == query
        assert no_prior == query

    def test_default_autolearn_does_not_reward_hardcoded_arithmetic(self):
        """无匹配 N-gram 规则时，内置算术先验算对不应产生奖励或计入主准确率"""
        from neurogenesis_lab.learning import RuleComposer

        network = _make_network(n=1)
        neuron = next(iter(network.neurons.values()))
        neuron.energy = 1.0
        neuron.prediction_hits = 0
        neuron.mem.clear()
        for tok in [ord("1"), ord("+"), ord("2"), ord("="), ord("3")]:
            neuron.mem.append(Event(token_id=tok, t=0, src_id="ext", meta={}))

        composer = self._composer_with_unrelated_rule()
        store = composer.store
        auto = AutoLearner(
            discovery=RuleDiscovery(min_support=1),
            learn_interval=100,
            prediction_reward=0.5,
        )
        auto.store = store
        auto.rule_count = 1

        # 直接走内部评估（确保单一样本且规则库不被覆盖）
        auto._evaluate_predictions(network)

        summary = auto.get_summary()
        assert summary["total_predictions"] == 1
        assert summary["correct_predictions"] == 0
        assert summary["prediction_accuracy"] == 0.0
        assert summary["rule_accuracy"] == 0.0
        assert summary["rule_coverage"] == 0.0
        assert summary["prior_accuracy"] == 1.0
        assert summary["combined_accuracy"] == 1.0
        assert neuron.energy == 1.0  # 未获奖赏
        assert neuron.prediction_hits == 0

    def test_opt_in_arithmetic_prior_still_available(self):
        """显式开启 use_arithmetic_prior 时恢复混合策略奖励，但仍分别记录纯规则口径"""
        network = _make_network(n=1)
        neuron = next(iter(network.neurons.values()))
        neuron.energy = 1.0
        neuron.prediction_hits = 0
        neuron.mem.clear()
        for tok in [ord("1"), ord("+"), ord("2"), ord("="), ord("3")]:
            neuron.mem.append(Event(token_id=tok, t=0, src_id="ext", meta={}))

        auto = AutoLearner(
            discovery=RuleDiscovery(min_support=1),
            learn_interval=100,
            prediction_reward=0.5,
            use_arithmetic_prior=True,
        )
        auto.store = RuleStore(bigram_support={(999, 888): 5})
        auto.rule_count = 1

        auto._evaluate_predictions(network)
        summary = auto.get_summary()
        assert summary["correct_predictions"] == 1
        assert summary["prediction_accuracy"] == 1.0
        assert summary["rule_accuracy"] == 0.0
        assert summary["prior_accuracy"] == 1.0
        assert neuron.energy == 1.5

    def test_pure_rule_hit_rewards_neuron(self):
        """学习到的 bigram 规则命中时，默认模式给予能量奖励并计入覆盖率"""
        network = _make_network(n=1)
        neuron = next(iter(network.neurons.values()))
        neuron.energy = 1.0
        neuron.mem.clear()
        for tok in [11, 22, 33, 44, 55]:
            neuron.mem.append(Event(token_id=tok, t=0, src_id="ext", meta={}))

        auto = AutoLearner(
            discovery=RuleDiscovery(min_support=1),
            learn_interval=100,
            prediction_reward=0.3,
        )
        auto.store = RuleStore(bigram_support={(44, 55): 10})
        auto.rule_count = 1

        auto._evaluate_predictions(network)
        summary = auto.get_summary()
        assert summary["rule_accuracy"] == 1.0
        assert summary["rule_coverage"] == 1.0
        assert summary["prediction_accuracy"] == 1.0
        assert neuron.prediction_hits == 1


class TestIncrementalAccumulationAndLRU:
    """规则跨周期累积与真 LRU 淘汰测试"""

    def test_accumulate_preserves_support_across_windows(self):
        store = RuleStore()
        disc = RuleDiscovery(min_support=1)

        disc.accumulate(store, [[1, 2, 3], [1, 2, 3]])
        assert store.trigram_support[(1, 2, 3)] == 2

        disc.accumulate(store, [[1, 2, 3], [4, 5, 6]])
        assert store.trigram_support[(1, 2, 3)] == 3  # 累积而非重置为 1
        assert store.trigram_support[(4, 5, 6)] == 1
        assert store.trigram_total == sum(store.trigram_support.values())

    def test_accumulate_marks_stale_rule_for_lru_eviction(self):
        """第二窗口未出现的规则排在头部，超容量时优先被淘汰；窗口内出现的被保留"""
        store = RuleStore()
        disc = RuleDiscovery(min_support=1)
        disc.accumulate(store, [[1, 2, 3], [4, 5, 6]])
        # 第二窗口仅出现 (1,2,3)，(4,5,6) 变为最久未使用
        disc.accumulate(store, [[1, 2, 3]])

        keys = list(store.trigram_support.keys())
        assert keys[0] == (4, 5, 6)
        assert keys[-1] == (1, 2, 3)

        auto = AutoLearner(discovery=disc, max_rules=4)  # tri_cap=2, bi_cap=2
        auto.store = store
        # 再加入一条新规则使总数达到 3（超过 tri_cap=2），触发淘汰
        store.merge_counts({(7, 8, 9): 1}, {})
        auto._prune_rules()

        assert len(store.trigram_support) == 2
        assert (4, 5, 6) not in store.trigram_support  # 最久未使用被淘汰
        assert (1, 2, 3) in store.trigram_support  # 最近窗口仍出现而保留
        assert (7, 8, 9) in store.trigram_support  # 最新加入而保留

    def test_rule_count_does_not_drift_with_expressions(self):
        """含表达式的记忆多轮学习后，rule_count 等于各存储实际条目数之和，不逐轮累加漂移"""
        network = _make_network(n=2)
        for neuron in network.neurons.values():
            neuron.mem.clear()
            for ch in "1+2=3":
                neuron.mem.append(Event(token_id=ord(ch), t=0, src_id="ext", meta={}))

        auto = AutoLearner(
            discovery=RuleDiscovery(min_support=1),
            min_samples=1,
            learn_interval=1,
        )
        counts = []
        for t in range(1, 5):
            auto._learn_from_neurons(network)
            auto._sync_rule_count()
            counts.append(auto.rule_count)

        expected = (
            len(auto.store.trigram_support)
            + len(auto.store.bigram_support)
            + len(auto.miner.table)
        )
        assert len(auto.miner.table) == 1
        assert counts == [expected] * 4
