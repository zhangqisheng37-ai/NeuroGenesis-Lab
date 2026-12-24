"""诚实评测与防回声（Option B）新分支测试。

覆盖：
- learning/episodes.py 的 episode 记录、不应期、序列重建、多样性指标与探针工具；
- core_bridge.mine_pattern_counts_safe 的 support_mode 与 Rust 桥接回退；
- RuleComposer 上下文后缀预测；
- Network / VectorizedNetwork 的 suppress_echo 传播语义；
- AutoLearner 的 episode 学习、干净探针、防刷分指标与 CLI 端到端落盘。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from neurogenesis_lab import core_bridge
from neurogenesis_lab.cli import run as cli_run
from neurogenesis_lab.cli.config_builder import build_sim_config
from neurogenesis_lab.config import LearningParams, seed_all
from neurogenesis_lab.encoding import Event
from neurogenesis_lab.learning import (
    AutoLearner,
    RuleComposer,
    RuleDiscovery,
    RuleStore,
)
from neurogenesis_lab.learning.episodes import (
    MAX_TRACKED_EPISODES,
    MAX_TRACKED_TOKENS,
    canonical_query_tokens,
    compute_diversity_metrics,
    ensure_neuron_episode_state,
    extract_episode_sequences,
    normalized_sequence_entropy,
    parse_expr_list,
    record_episode_token,
    touch_token_refractory,
)
from neurogenesis_lab.network import Network
from neurogenesis_lab.neuron import Neuron
from neurogenesis_lab.vectorized import VectorizedNetwork


def _chain_network(n: int = 5) -> Network:
    neurons = [Neuron(id=f"n{i}", pos=(float(i), 0.0), energy=2.0) for i in range(n)]
    net = Network(neurons={n.id: n for n in neurons}, max_neurons=50, energy_cap=5.0)
    for i in range(n - 1):
        net.connect(f"n{i}", f"n{i + 1}", weight=1.0, delay=1)
    return net


def _vec_chain(n: int = 4) -> VectorizedNetwork:
    vnet = VectorizedNetwork(suppress_echo=True)
    vnet.init_neurons(n)
    rows = list(range(n - 1))
    cols = list(range(1, n))
    vnet.weight_matrix = csr_matrix(([1.0] * (n - 1), (rows, cols)), shape=(n, n))
    vnet.delay_matrix = csr_matrix(([1] * (n - 1), (rows, cols)), shape=(n, n), dtype=np.int32)
    return vnet


class TestEpisodeHelpers:
    def test_ensure_state_initializes_and_reuses(self) -> None:
        obj = SimpleNamespace()
        ep, ts = ensure_neuron_episode_state(obj)
        assert ep is obj.episode_mem and ts is obj.token_last_seen
        ep[1] = {0: 49}
        ep2, _ = ensure_neuron_episode_state(obj)
        assert ep2 == {1: {0: 49}}

    def test_record_episode_token_first_arrival_and_prune(self) -> None:
        ep: dict[int, dict[int, int]] = {}
        assert record_episode_token(ep, 1, 0, 49) is True
        assert record_episode_token(ep, 1, 0, 50) is False
        assert record_episode_token(ep, 1, -1, 50) is False
        assert ep[1][0] == 49
        for eid in range(2, MAX_TRACKED_EPISODES + 3):
            record_episode_token(ep, eid, 0, eid)
        assert len(ep) == MAX_TRACKED_EPISODES
        assert 1 not in ep and (MAX_TRACKED_EPISODES + 2) in ep

    def test_touch_token_refractory_and_cleanup(self) -> None:
        ts: dict[int, int] = {}
        assert touch_token_refractory(ts, 51, 1, 8) is True
        assert touch_token_refractory(ts, 51, 5, 8) is False
        assert touch_token_refractory(ts, 51, 9, 8) is True
        assert touch_token_refractory(ts, 51, 12, 0) is True  # 0 不应期不拦截
        ts2 = {i: 0 for i in range(MAX_TRACKED_TOKENS + 5)}
        assert touch_token_refractory(ts2, 999, 100, 10) is True
        assert len(ts2) < MAX_TRACKED_TOKENS + 5

    def test_extract_episode_sequences_contiguous_and_filter(self) -> None:
        ep = {3: {0: 10, 1: 11, 3: 13}, 1: {0: 1, 1: 2, 2: 3}, 2: {1: 20, 2: 21}}
        seqs = extract_episode_sequences(ep, min_len=2, exclude_ids={1})
        assert seqs == [(3, [10, 11])]
        # episode 2 缺少 pos=0，连续前缀为空
        assert extract_episode_sequences({2: {1: 20, 2: 21}}, min_len=1) == []

    def test_diversity_metrics(self) -> None:
        assert normalized_sequence_entropy([]) == 0.0
        assert normalized_sequence_entropy([51, 51]) == 0.0
        assert normalized_sequence_entropy([1, 2]) > 0.99
        top_share, mean_h = compute_diversity_metrics([[51, 51, 51], [51, 51]])
        assert top_share == 1.0 and mean_h == 0.0
        top_share2, _ = compute_diversity_metrics([[49, 50], [61, 51]])
        assert top_share2 < 0.3
        assert compute_diversity_metrics([]) == (0.0, 0.0)

    def test_parse_and_canonical_query(self) -> None:
        assert parse_expr_list("") == []
        assert parse_expr_list(" 1+2=3, ,2+3=5 ") == ["1+2=3", "2+3=5"]
        q = canonical_query_tokens("1 + 2 = 3")
        assert q == ([ord("1"), ord("+"), ord("2"), ord("="), -1], ord("3"))
        assert canonical_query_tokens("1+2") is None
        assert canonical_query_tokens("abc") is None


class TestSupportModeAndBridge:
    def test_frequency_vs_document_counts(self) -> None:
        samples = [[51, 51, 51], [61, 51, 51]]
        _d_tri, d_bi, _ = core_bridge.mine_pattern_counts_safe(samples, 1, support_mode="document")
        f_tri, f_bi, _ = core_bridge.mine_pattern_counts_safe(samples, 1, support_mode="frequency")
        assert d_bi[(51, 51)] == 2 and f_bi[(51, 51)] == 3
        assert f_tri[(51, 51, 51)] == 1
        _, filtered_bi, _ = core_bridge.mine_pattern_counts_safe(
            samples, 2, support_mode="frequency"
        )
        assert filtered_bi.get((51, 51)) == 3
        with pytest.raises(ValueError):
            core_bridge.mine_pattern_counts_safe(samples, 1, support_mode="bogus")
        with pytest.raises(ValueError):
            core_bridge.mine_pattern_counts_safe(samples, 0)

    def test_rust_three_arg_path_and_typeerror_fallback(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[Any] = []

        def fake_three(samples: list[list[int]], min_support: int, mode: str = "document"):
            calls.append((samples, min_support, mode))
            return [(1, 2, 3, 4)], [(1, 2, 9)]

        fake_core = SimpleNamespace(mine_pattern_counts=fake_three)
        monkeypatch.setattr(core_bridge, "core", fake_core)
        monkeypatch.setattr(core_bridge, "HAS_RUST_CORE", True)
        tri, bi, backend = core_bridge.mine_pattern_counts_safe(
            [[1, 2, 3]], 1, support_mode="frequency"
        )
        assert backend == "rust" and tri == {(1, 2, 3): 4} and bi == {(1, 2): 9}
        assert calls == [([[1, 2, 3]], 1, "frequency")]

        # 旧版 Rust 二进制不支持第三参数时，frequency 不能退回 document，要走 Python 频次实现
        def old_two_args(samples: list[list[int]], min_support: int):
            raise TypeError("too many positional arguments")

        monkeypatch.setattr(core_bridge, "core", SimpleNamespace(mine_pattern_counts=old_two_args))
        _, f_bi, backend2 = core_bridge.mine_pattern_counts_safe(
            [[51, 51, 51]], 1, support_mode="frequency"
        )
        assert backend2 == "python-fallback" and f_bi[(51, 51)] == 2

    def test_rule_discovery_frequency_accumulate(self) -> None:
        disc = RuleDiscovery(min_support=2, support_mode="frequency")
        store = RuleStore()
        disc.accumulate(store, [[51, 51, 51]])
        assert store.bigram_support[(51, 51)] == 2  # 单条序列内部重复计 2 次，不被滤掉
        assert (51, 51, 51) not in store.trigram_support  # 三元组只出现 1 次仍被滤


class TestContextPredictor:
    def test_context_overrides_marginal_bigram(self) -> None:
        store = RuleStore(
            trigram_support={(ord("2"), ord("="), ord("3")): 5},
            bigram_support={(ord("="), ord("6")): 50},
        )
        query = [ord("1"), ord("+"), ord("2"), ord("="), -1]
        legacy = RuleComposer(store=store).apply_rule_based(query)
        contextual = RuleComposer(store=store, context_predictor=True).apply_rule_based(query)
        assert legacy[-1] == ord("6")  # 旧逻辑只看 '=' 后最常见的字符
        assert contextual[-1] == ord("3")  # 2-token 上下文 ('2','=') 命中 ('2','=','3')

    def test_context_fallback_and_empty(self) -> None:
        store = RuleStore(bigram_support={(ord("="), ord("7")): 3})
        c = RuleComposer(store=store, context_predictor=True)
        assert c.predict_next_from_context([]) is None
        assert c.predict_next_from_context([ord("+"), ord("=")]) == ord("7")
        q = [ord("1"), ord("+"), ord("2"), ord("="), -1, -1]
        filled = c.apply_rule_based(q)
        assert filled[4] == ord("7")


class TestNetworkSuppressEcho:
    def test_no_new_input_spike_does_not_rebroadcast_old_token(self) -> None:
        net = _chain_network(n=3)
        net.suppress_echo = True
        n0, n1, _n2 = [net.neurons[f"n{i}"] for i in range(3)]
        # 预置历史 token 51，本 tick 无新输入但给予强背景电流迫使放电
        old = Event(token_id=51, t=0, src_id="n0", meta={})
        n0.mem.append(old)
        n0.last_event = old
        net.background_current = 500.0

        snapshot = net.tick(1, dt=1.0, run_evolution=False)
        assert snapshot["tick_spikes"] >= 1
        # n1 可收到纯电流脉冲（propagate_token=False），但不应把 51 写进 mem 或 episode_mem
        assert all(ev.token_id != 51 for ev in n1.mem)
        assert n1.episode_mem == {}

    def test_packet_propagation_preserves_pre_spike_tokens(self) -> None:
        """跨拍累积 token 后一次放电整包发送，前 4 个只充电字符不再被 last_event 丢弃。"""
        a = Neuron(
            id="a",
            v_rest=-65.0,
            v_reset=-65.0,
            v_th=-50.0,
            tau_m=20.0,
            r_m=1.0,
            input_gain=0.08,
            mem_size=128,
        )
        b = Neuron(
            id="b",
            v_rest=-65.0,
            v_reset=-65.0,
            v_th=-50.0,
            tau_m=20.0,
            r_m=1.0,
            input_gain=0.08,
            mem_size=128,
        )
        net = Network(
            neurons={"a": a, "b": b},
            input_current_scale=2.0,
            suppress_echo=True,
            adaptive_decay=False,
            adaptive_reproduction=False,
        )
        net.connect("a", "b", weight=1.0, delay=1)
        tokens = [ord(c) for c in "1+2=3"]
        for i, tok in enumerate(tokens):
            net.enqueue(
                [
                    Event(
                        token_id=tok,
                        t=1 + i,
                        src_id="a",
                        meta={"weight": 40.0, "episode_id": 1, "ep_pos": i},
                    )
                ]
            )
        for t in range(1, 10):
            net.tick(t, dt=1.0, run_evolution=False)
        assert [ev.token_id for ev in list(b.mem)[:5]] == tokens
        assert b.episode_mem[1] == {i: ord(c) for i, c in enumerate("1+2=3")}

    def test_episode_dedup_across_multiple_paths_and_refractory(self) -> None:
        net = _chain_network(n=4)
        net.connect("n0", "n2", weight=1.0, delay=1)  # n1 与 n2 都连向 n3 或多路径到 n2
        net.connect("n0", "n1", weight=1.0, delay=1)
        net.suppress_echo = True
        net.token_refractory_ticks = 10

        events = [
            Event(
                token_id=ord("1"),
                t=1,
                src_id="n1",
                meta={"episode_id": 1, "ep_pos": 0, "weight": 5.0},
            ),
            Event(
                token_id=ord("1"),
                t=1,
                src_id="n2",
                meta={"episode_id": 1, "ep_pos": 0, "weight": 5.0},
            ),
            Event(
                token_id=ord("+"), t=2, src_id="n2", meta={"propagate_token": False, "weight": 5.0}
            ),
            Event(token_id=ord("+"), t=2, src_id="n2", meta={"weight": 5.0}),
            Event(token_id=ord("+"), t=3, src_id="n2", meta={"weight": 5.0}),
        ]
        net.enqueue(events)
        for t in range(1, 6):
            net.tick(t, dt=1.0, run_evolution=False)
        n2 = net.neurons["n2"]
        # pos=0 双路径到达只记一次；propagate_token=False 脉冲不入 mem；不应期内 '+' 只记一次
        assert [ev.token_id for ev in n2.mem].count(ord("1")) == 1
        assert [ev.token_id for ev in n2.mem].count(ord("+")) == 1
        assert n2.episode_mem[1][0] == ord("1")

    def test_legacy_mode_records_episode_sidecar_without_changing_mem(self) -> None:
        net = _chain_network(n=2)
        net.suppress_echo = False
        net.enqueue(
            [
                Event(
                    token_id=49,
                    t=1,
                    src_id="n0",
                    meta={"episode_id": 9, "ep_pos": 0, "weight": 40.0},
                ),
            ]
        )
        net.tick(1, dt=1.0, run_evolution=False)
        assert net.neurons["n0"].episode_mem[9][0] == 49


class TestVectorizedSuppressEcho:
    def test_deferred_token_delivery_and_episode_propagation(self) -> None:
        vnet = _vec_chain(4)
        vnet.v_th[:] = -64.0
        vnet.input_current_scale = 50.0
        auto = AutoLearner(
            discovery=RuleDiscovery(min_support=1, support_mode="frequency"),
            learn_interval=5,
            suppress_echo=True,
            episode_readout=True,
            context_predictor=True,
            support_mode="frequency",
            train_exprs="1+2=3",
            heldout_exprs="4+5=9",
        )
        vnet.enqueue(
            [
                Event(
                    token_id=ord(ch),
                    t=1 + i,
                    src_id=0,
                    meta={"episode_id": 1, "ep_pos": i, "weight": 5.0},
                )
                for i, ch in enumerate("1+2=3")
            ]
        )
        # suppress_echo=True 下 enqueue 只排程电流与 token，不立刻写 token_memory
        assert int(vnet.token_mem_len[0]) == 0
        for t in range(1, 40):
            snap = vnet.tick(t, dt=1.0)
            auto.on_tick(t, snap, vnet)
        # 输入源 n0 应完整收到 1+2=3（episode 按位置归档）
        assert vnet.episode_mems[0][1] == {i: ord(c) for i, c in enumerate("1+2=3")}
        # 下游神经元也应通过放电传播收到 episode 1 的部分或全部位置
        assert any(1 in m for m in vnet.episode_mems[1:])
        summary = auto.get_summary()
        assert summary["heldout_prior_accuracy"] == 1.0
        assert summary["heldout_miner_accuracy"] == 0.0
        assert summary["train_miner_accuracy"] >= 0.0

    def test_vectorized_deliver_edge_cases_and_diversity(self) -> None:
        vnet = _vec_chain(3)
        vnet.suppress_echo = True
        vnet.token_refractory_ticks = 5
        vnet.scheduled_token_events.setdefault(1, []).extend(
            [
                Event(token_id=51, t=1, src_id="invalid", meta={}),
                Event(token_id=51, t=1, src_id=99, meta={}),  # 越界索引
                Event(token_id=51, t=1, src_id=0, meta={"propagate_token": False}),
                Event(token_id=51, t=1, src_id=0, meta={}),
                Event(token_id=51, t=1, src_id=0, meta={}),  # 同 tick 重复 token 被不应期滤掉
            ]
        )
        delivered = vnet._deliver_scheduled_tokens(1)
        assert list(delivered.keys()) == [0] and len(delivered[0]) == 1
        # 非 episode 模式下走 _vectorized_token_rows 与向量后缀评估
        vnet.tick(1, dt=1.0)
        auto = AutoLearner(discovery=RuleDiscovery(min_support=1), suppress_echo=True)
        for t in range(2, 15):
            snap = vnet.tick(t, dt=1.0)
            report = auto.on_tick(t, snap, vnet)
        assert "top_token_share" in report and report["top_token_share"] <= 1.0

    def test_vectorized_episode_reward_and_penalty_branches(self) -> None:
        vnet = _vec_chain(4)
        ep_mem = {
            1: {i: ord(c) for i, c in enumerate("1+2=3")},
            2: {i: ord(c) for i, c in enumerate("3+4=7")},
        }
        vnet.episode_mems = [{k: dict(v) for k, v in ep_mem.items()} for _ in range(4)]
        vnet.token_mem_len[:] = 5
        auto = AutoLearner(
            discovery=RuleDiscovery(min_support=1),
            episode_readout=True,
            suppress_echo=True,
            prediction_reward=0.2,
            prediction_penalty=0.05,
        )
        # 空规则库直接跳过
        auto._evaluate_predictions_vectorized(vnet)
        auto._evaluate_predictions(vnet)
        # 人为放入一条与记忆相反的错误规则制造 miss
        auto.store = RuleStore(bigram_support={(ord("="), ord("9")): 10})
        auto.rule_count = 1
        auto._evaluate_predictions_vectorized(vnet)
        assert auto.total_predictions > 0


class TestAutoLearnerHonestAndCLI:
    def test_clean_probes_separate_memorization_prior_and_rules(self) -> None:
        auto = AutoLearner(
            discovery=RuleDiscovery(min_support=1, support_mode="frequency"),
            learn_interval=1,
            support_mode="frequency",
            context_predictor=True,
            train_exprs="1+2=3",
            heldout_exprs="4+5=9,2+5=7",
        )
        # 直接让 miner 记住训练式，规则库放入训练 trigram
        auto.miner.fit(["1+2=3"])
        auto.store.trigram_support[(ord("2"), ord("="), ord("3"))] = 3
        auto.store.bigram_support[(ord("="), ord("3"))] = 3
        auto.rule_count = auto._ngram_rule_count() + len(auto.miner.table)
        probes = auto.evaluate_probes()
        assert probes["train_rule_accuracy"] == 1.0
        assert (
            probes["heldout_rule_accuracy"] == 0.0
        )  # 未见 '5=' 或 '4+' 组合，查表/上下文猜不对或猜偏
        assert probes["train_miner_accuracy"] == 1.0
        assert probes["heldout_miner_accuracy"] == 0.0
        assert probes["heldout_prior_accuracy"] == 1.0  # 干净 5-token 窗口下内置先验全会算
        assert len(probes["heldout_details"]) == 2
        assert probes["heldout_details"][0]["prior_pred"] == "9"
        auto._accumulate_clean_probes()
        report = auto._learning_report()
        assert report["heldout_prior_accuracy"] == 1.0

    def test_episode_learner_on_scalar_network_end_to_end(self) -> None:
        seed_all(42)
        net = _chain_network(n=10)
        net.suppress_echo = True
        # 为所有神经元连一些额外环边制造多路径收敛
        for i in range(10):
            net.connect(f"n{i}", f"n{(i + 3) % 10}", weight=1.0, delay=1)

        train = "1+2=3,2+3=5"
        heldout = "4+5=9"
        auto = AutoLearner(
            discovery=RuleDiscovery(min_support=1, support_mode="frequency"),
            learn_interval=5,
            suppress_echo=True,
            support_mode="frequency",
            context_predictor=True,
            episode_readout=True,
            train_exprs=train,
            heldout_exprs=heldout,
        )
        tick_start_list = list(range(1, 150, 10))
        for k, tick_start in enumerate(tick_start_list):
            cur = train.split(",")[k % 2]
            for idx, ch in enumerate(cur):
                net.enqueue(
                    [
                        Event(
                            token_id=ord(ch),
                            t=tick_start + idx,
                            src_id="n0",
                            meta={"episode_id": k + 1, "ep_pos": idx, "weight": 40.0},
                        )
                    ]
                )
        for t in range(1, 160):
            snap = net.tick(t, dt=1.0)
            report = auto.on_tick(t, snap, net)
        assert "heldout_accuracy" in report
        summary = auto.get_summary()
        assert summary["train_miner_accuracy"] == 1.0  # 训练集已被干净 episode 教会
        assert summary["heldout_prior_accuracy"] == 1.0
        assert summary["top_token_share"] < 0.95  # 回声被治理后不再被单一字符垄断
        assert summary["support_mode"] == "frequency"

    def test_learning_params_validation_and_toml_build(self, tmp_path: Path) -> None:
        assert LearningParams(support_mode="x").validate()
        assert LearningParams(stim_mode="x").validate()
        assert LearningParams(token_refractory_ticks=-1).validate()
        assert LearningParams().validate() == []

        toml_path = tmp_path / "learn.toml"
        toml_path.write_text(
            """
[simulation]
ticks = 50
seed = 7

[learning]
auto_learn_interval = 5
min_support = 1
suppress_echo = true
token_refractory_ticks = 6
support_mode = "frequency"
context_predictor = true
episode_readout = true
stim_mode = "multi_episode"
train_exprs = "1+2=3,2+3=5"
heldout_exprs = "4+5=9"
""",
            encoding="utf-8",
        )
        args = argparse.Namespace(config=str(toml_path), ticks=None, seed=None, dt=None)
        cfg = build_sim_config(args)
        assert cfg.learning.suppress_echo is True
        assert cfg.learning.support_mode == "frequency"
        assert cfg.learning.context_predictor is True
        assert cfg.learning.episode_readout is True
        assert cfg.learning.stim_mode == "multi_episode"
        assert cfg.learning.token_refractory_ticks == 6
        assert cfg.learning.train_exprs == "1+2=3,2+3=5"
        assert cfg.learning.heldout_exprs == "4+5=9"
        assert cfg.validate() == []
        # sim_config_from_dict round-trip 支持新字段
        from neurogenesis_lab.config import sim_config_from_dict

        restored = sim_config_from_dict(cfg.to_dict())
        assert restored.learning.heldout_exprs == "4+5=9"

        # _as_str 类型错误检查
        bad_toml = tmp_path / "bad.toml"
        bad_toml.write_text("[learning]\ntrain_exprs = 123\n", encoding="utf-8")
        bad_args = argparse.Namespace(config=str(bad_toml))
        with pytest.raises(TypeError):
            build_sim_config(bad_args)

    def test_cli_cmd_run_honest_toml_writes_metrics(self, tmp_path: Path, capsys: Any) -> None:
        toml_path = tmp_path / "honest_run.toml"
        toml_path.write_text(
            """
[simulation]
ticks = 80
seed = 42

[network]
max_neurons = 40

[learning]
auto_learn_interval = 5
min_support = 1
max_rules = 200
suppress_echo = true
support_mode = "frequency"
context_predictor = true
episode_readout = true
stim_mode = "multi_episode"
train_exprs = "1+2=3,2+3=5"
heldout_exprs = "4+5=9,3+4=7"
""",
            encoding="utf-8",
        )
        args = argparse.Namespace(
            ticks=None,
            seed=42,
            dt=1.0,
            neurons=12,
            expr="1+2=3",
            input_weight=40.0,
            stim_interval=8,
            output=str(tmp_path),
            config=str(toml_path),
            debug=False,
            log_interval=1,
            gzip_output=False,
            max_file_size=0,
            async_log=False,
            log_buffer_size=256,
            visualize=False,
            plot_interval=5,
            checkpoint_interval=0,
            checkpoint_dir=str(tmp_path),
            resume_from=None,
            background_current=None,
            spontaneous_spike_rate=None,
            low_activation_threshold=0,
        )
        cli_run.cmd_run(args)
        out = capsys.readouterr().out
        assert "留出集纯规则" in out and "防刷分指标" in out
        run_files = list(tmp_path.glob("run_*/run.jsonl"))
        assert run_files
        lines = [json.loads(line) for line in run_files[0].read_text().splitlines() if line.strip()]
        summaries = [row for row in lines if row.get("type") == "summary"]
        assert summaries and "learning_summary" in summaries[-1]
        ls = summaries[-1]["learning_summary"]
        assert "heldout_details" in ls and "heldout_rule_accuracy" in ls
        tick_rows = [row for row in lines if "auto_learning" in row]
        assert tick_rows and "top_token_share" in tick_rows[-1]["auto_learning"]

        # 同时覆盖 legacy single_expr 刺激分支在传 episode 元数据时正常工作
        args_legacy = argparse.Namespace(
            **{**vars(args), "config": None, "ticks": 20, "output": str(tmp_path / "legacy")}
        )
        cli_run.cmd_run(args_legacy)
        assert list((tmp_path / "legacy").glob("run_*/run.jsonl"))
