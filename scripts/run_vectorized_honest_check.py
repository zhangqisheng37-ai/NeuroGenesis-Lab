#!/usr/bin/env python3
"""向量化引擎上的第一层诚实模式交叉验证（补充验证，不进标量主矩阵表）。

在 VectorizedNetwork（固定槽位 n=30，KNN 连接）上运行与 M3_honest_full 相同的
学习口径参数（防回声包传播、episode 读取、frequency 支持度、上下文预测、留出探针），
验证双引擎下指标口径与学习闭环一致可用。

用法:
    python scripts/run_vectorized_honest_check.py --seeds 42-46
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from neurogenesis_lab.cli.config_builder import build_sim_config
from neurogenesis_lab.config import seed_all
from neurogenesis_lab.encoding import Event
from neurogenesis_lab.learning import AutoLearner, RuleDiscovery
from neurogenesis_lab.learning.episodes import parse_expr_list
from neurogenesis_lab.vectorized import VectorizedNetwork

ROOT = Path(__file__).resolve().parents[1]
BASE_TOML = ROOT / "experiments" / "experiment_learning.toml"


def run_seed(seed: int) -> dict:
    seed_all(seed)
    cfg = build_sim_config(
        argparse.Namespace(config=str(BASE_TOML), ticks=None, seed=None, dt=None)
    )
    net = VectorizedNetwork(
        suppress_echo=cfg.learning.suppress_echo,
        token_refractory_ticks=cfg.learning.token_refractory_ticks,
        input_current_scale=cfg.network.input_current_scale,
        energy_decay=cfg.network.energy_decay,
        energy_cap=cfg.network.energy_cap,
        max_neurons=30,
    )
    net.init_neurons(30)
    net.connect_knn(k=4, weight=1.0, delay=1)

    auto = AutoLearner(
        discovery=RuleDiscovery(
            min_support=cfg.learning.min_support, support_mode=cfg.learning.support_mode
        ),
        learn_interval=cfg.learning.auto_learn_interval,
        prediction_reward=cfg.learning.prediction_reward,
        prediction_penalty=cfg.learning.prediction_penalty,
        max_rules=cfg.learning.max_rules,
        use_arithmetic_prior=cfg.learning.use_arithmetic_prior,
        suppress_echo=cfg.learning.suppress_echo,
        token_refractory_ticks=cfg.learning.token_refractory_ticks,
        support_mode=cfg.learning.support_mode,
        context_predictor=cfg.learning.context_predictor,
        episode_readout=cfg.learning.episode_readout,
        train_exprs=cfg.learning.train_exprs,
        heldout_exprs=cfg.learning.heldout_exprs,
    )

    train_list = parse_expr_list(cfg.learning.train_exprs)
    max_len = max(len(expr) for expr in train_list)
    interval = max(8, max_len)
    for tick_start in range(1, cfg.ticks + 1, interval):
        ep_idx = (tick_start - 1) // interval
        cur_expr = train_list[ep_idx % len(train_list)]
        events = []
        for pos_idx, ch in enumerate(cur_expr):
            t = tick_start + pos_idx
            if t <= cfg.ticks:
                events.append(
                    Event(
                        token_id=ord(ch),
                        t=t,
                        src_id="0",  # 向量化 src_id 传数字字符串索引（引擎解析到 index 0）
                        meta={"weight": 40.0, "episode_id": ep_idx + 1, "ep_pos": pos_idx},
                    )
                )
        net.enqueue(events)

    for t in range(1, cfg.ticks + 1):
        snap = net.tick(t, dt=cfg.dt)
        auto.on_tick(t, snap, net)
    s = auto.get_summary()
    return {
        "seed": seed,
        "rule_accuracy": s["rule_accuracy"],
        "heldout_rule_accuracy": s["heldout_rule_accuracy"],
        "train_rule_accuracy": s["train_rule_accuracy"],
        "heldout_miner_accuracy": s["heldout_miner_accuracy"],
        "heldout_prior_accuracy": s["heldout_prior_accuracy"],
        "top_token_share": s["top_token_share"],
        "mean_memory_entropy": s["mean_memory_entropy"],
        "rule_count": s["rule_count"],
        "alive_final": int(net.alive.sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="42-46")
    parser.add_argument(
        "--out",
        default=str(
            ROOT / "experiments" / "results_2026-12-24_honest" / "vectorized_cross_check.json"
        ),
    )
    args = parser.parse_args()
    lo, hi = (int(x) for x in args.seeds.split("-"))
    runs = [run_seed(s) for s in range(lo, hi + 1)]
    keys = [
        "rule_accuracy",
        "heldout_rule_accuracy",
        "train_rule_accuracy",
        "heldout_miner_accuracy",
        "heldout_prior_accuracy",
        "top_token_share",
        "mean_memory_entropy",
    ]
    summary = {k: round(statistics.mean(r[k] for r in runs), 4) for k in keys}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"summary_mean": summary, "runs": runs}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("向量化引擎诚实模式均值：", summary)
    print("写入：", out_path)


if __name__ == "__main__":
    main()
