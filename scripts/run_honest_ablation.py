#!/usr/bin/env python3
"""第一层诚实修复消融矩阵（2026-12-24）。

条件：
- M0_legacy           旧口径全量复现（单式 "1+2=3"、document 去重、旧预测器、环形缓冲、无防回声）
- M1_echo_fix_only    仅开 suppress_echo，其余学习/统计/读取口径与 M0 相同
- M2_no_echo_multi    开 suppress_echo + 多表达式训练刺激，但仍用环形缓冲 + document + 旧预测器
- M3_honest_full      完整第一层修复（防回声 + episode 读取 + frequency 支持度 + 上下文预测 + 留出集）
- M4_honest_min_sup1  同 M3 但 min_support=1（放宽支持度门槛对照）
对照（不经过网络，干净文本直连同一学习器，隔离模型容量上限）：
- O1_text_ms2 / O2_text_ms1（min_support 分别为 2 与 1）

用法:
    python scripts/run_honest_ablation.py --pilot
    python scripts/run_honest_ablation.py --seeds 42-51 --workers 6
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path
from typing import Any

from neurogenesis_lab.cli.config_builder import build_sim_config
from neurogenesis_lab.cli.run import _init_network
from neurogenesis_lab.config import seed_all
from neurogenesis_lab.learning import AutoLearner, RuleDiscovery

ROOT = Path(__file__).resolve().parents[1]
BASE_TOML = ROOT / "experiments" / "experiment_learning.toml"
TRAIN_EXPRS = "1+2=3,2+3=5,3+4=7,2+4=6,5-2=3,7-3=4,3*2=6,4+1=5"
HELDOUT_EXPRS = "1+3=4,2+2=4,4+5=9,6-2=4,6-1=5,3*3=9,2+5=7,4-1=3"

CONDITIONS: dict[str, dict[str, Any]] = {
    "M0_legacy": {
        "ticks": 300,
        "stim_interval": 5,
        "expr": "1+2=3",
        "learning": {
            "suppress_echo": False,
            "support_mode": "document",
            "context_predictor": False,
            "episode_readout": False,
            "stim_mode": "single",
            "min_support": 2,
            "train_exprs": TRAIN_EXPRS,
            "heldout_exprs": HELDOUT_EXPRS,
        },
    },
    "M1_echo_fix_only": {
        "ticks": 300,
        "stim_interval": 5,
        "expr": "1+2=3",
        "learning": {
            "suppress_echo": True,
            "token_refractory_ticks": 8,
            "support_mode": "document",
            "context_predictor": False,
            "episode_readout": False,
            "stim_mode": "single",
            "min_support": 2,
            "train_exprs": TRAIN_EXPRS,
            "heldout_exprs": HELDOUT_EXPRS,
        },
    },
    "M2_no_echo_multi": {
        "ticks": 600,
        "stim_interval": 8,
        "expr": "1+2=3",
        "learning": {
            "suppress_echo": True,
            "token_refractory_ticks": 8,
            "support_mode": "document",
            "context_predictor": False,
            "episode_readout": False,
            "stim_mode": "multi_episode",
            "min_support": 2,
            "train_exprs": TRAIN_EXPRS,
            "heldout_exprs": HELDOUT_EXPRS,
        },
    },
    "M3_honest_full": {
        "ticks": 600,
        "stim_interval": 8,
        "expr": "1+2=3",
        "learning": {
            "suppress_echo": True,
            "token_refractory_ticks": 8,
            "support_mode": "frequency",
            "context_predictor": True,
            "episode_readout": True,
            "stim_mode": "multi_episode",
            "min_support": 2,
            "train_exprs": TRAIN_EXPRS,
            "heldout_exprs": HELDOUT_EXPRS,
        },
    },
    "M4_honest_min_sup1": {
        "ticks": 600,
        "stim_interval": 8,
        "expr": "1+2=3",
        "learning": {
            "suppress_echo": True,
            "token_refractory_ticks": 8,
            "support_mode": "frequency",
            "context_predictor": True,
            "episode_readout": True,
            "stim_mode": "multi_episode",
            "min_support": 1,
            "train_exprs": TRAIN_EXPRS,
            "heldout_exprs": HELDOUT_EXPRS,
        },
    },
}


def _build_cfg_and_args(cond_name: str, seed: int) -> tuple[Any, argparse.Namespace]:
    import argparse as _ap

    cfg = build_sim_config(_ap.Namespace(config=str(BASE_TOML), ticks=None, seed=None, dt=None))
    spec = CONDITIONS[cond_name]
    cfg.ticks = int(spec["ticks"])
    cfg.seed = int(seed)
    for k, v in spec["learning"].items():
        setattr(cfg.learning, k, v)
    args = _ap.Namespace(
        resume_from=None,
        neurons=8,
        expr=spec["expr"],
        input_weight=40.0,
        stim_interval=spec["stim_interval"],
    )
    return cfg, args


def _run_one(task: dict[str, Any]) -> dict[str, Any]:
    cond_name: str = task["cond"]
    seed: int = task["seed"]
    curve_every: int = task.get("curve_every", 25)

    seed_all(seed)
    cfg, args = _build_cfg_and_args(cond_name, seed)
    network, run_start, run_end = _init_network(cfg, args)

    auto = AutoLearner(
        discovery=RuleDiscovery(
            min_support=cfg.learning.min_support,
            support_mode=cfg.learning.support_mode,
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

    t0 = time.time()
    curve: list[dict[str, Any]] = []
    for t in range(run_start, run_end + 1):
        snap = network.tick(t, dt=cfg.dt)
        auto.on_tick(t, snap, network)
        if t % curve_every == 0 or t == run_end:
            curve.append(
                {
                    "tick": t,
                    "rule_accuracy": auto.rule_accuracy(),
                    "rule_coverage": auto.rule_coverage(),
                    "top_token_share": auto.last_top_token_share,
                    "mean_memory_entropy": auto.last_mean_memory_entropy,
                    "rule_count": auto.rule_count,
                    "alive_neurons": int(snap["alive_neurons"]),
                }
            )
    elapsed = time.time() - t0

    summary = auto.get_summary()
    net_summary = network.get_summary()
    return {
        "condition": cond_name,
        "seed": seed,
        "ticks": cfg.ticks,
        "elapsed_seconds": round(elapsed, 3),
        "rule_accuracy": summary["rule_accuracy"],
        "rule_coverage": summary["rule_coverage"],
        "prior_accuracy_mem": summary["prior_accuracy"],
        "combined_accuracy": summary["combined_accuracy"],
        "prediction_accuracy_policy": summary["prediction_accuracy"],
        "train_rule_accuracy_cum": summary["train_probe_accuracy"],
        "heldout_rule_accuracy_cum": summary["heldout_accuracy"],
        "heldout_coverage_cum": summary["heldout_coverage"],
        "top_token_share": summary["top_token_share"],
        "mean_memory_entropy": summary["mean_memory_entropy"],
        "final": {
            k: summary[k]
            for k in (
                "train_rule_accuracy",
                "train_rule_coverage",
                "heldout_rule_accuracy",
                "heldout_rule_coverage",
                "train_prior_accuracy",
                "heldout_prior_accuracy",
                "train_miner_accuracy",
                "heldout_miner_accuracy",
                "rule_count",
                "trigram_rules",
                "bigram_rules",
                "pattern_rules",
            )
        },
        "heldout_details": summary["heldout_details"],
        "train_details": summary["train_details"],
        "top_ngram_rules": summary["top_ngram_rules"],
        "alive_final": net_summary["alive_neurons"],
        "births": net_summary["birth_count"],
        "deaths": net_summary["death_count"],
        "total_spikes": net_summary["total_spikes"],
        "curve": curve,
    }


def _text_oracle(reps: int = 10) -> dict[str, Any]:
    train_list = [s.strip() for s in TRAIN_EXPRS.split(",") if s.strip()]
    out: dict[str, Any] = {}
    for label, ms in (("O1_text_min_support2", 2), ("O2_text_min_support1", 1)):
        disc = RuleDiscovery(min_support=ms, support_mode="frequency")
        auto = AutoLearner(
            discovery=disc,
            support_mode="frequency",
            context_predictor=True,
            train_exprs=TRAIN_EXPRS,
            heldout_exprs=HELDOUT_EXPRS,
        )
        samples: list[list[int]] = []
        exprs: list[str] = []
        for _ in range(reps):
            for expr in train_list:
                samples.append([ord(ch) for ch in expr])
                exprs.append(expr)
        auto.store = disc.discover(samples)
        auto.miner.fit(exprs)
        auto.rule_count = auto._ngram_rule_count() + len(auto.miner.table)
        p = auto.evaluate_probes()
        out[label] = {
            "reps_per_train_expr": reps,
            **{k: v for k, v in p.items() if not k.endswith("_details")},
            "heldout_details": p["heldout_details"],
            "top_ngram_rules": auto._top_ngram_snapshot(),
        }
    # 内置先验干净窗口对照
    prior_heldout = sum(
        1 for d in auto.evaluate_probes()["heldout_details"] if d["prior_pred"] == d["expected"]
    ) / len(HELDOUT_EXPRS.split(","))
    out["O3_builtin_arithmetic_prior_clean"] = {
        "train_prior_accuracy": 1.0,
        "heldout_prior_accuracy": prior_heldout,
    }
    return out


def _mean_std(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "std": 0.0}
    m = statistics.mean(values)
    s = statistics.pstdev(values) if len(values) > 1 else 0.0
    return {"mean": round(m, 4), "std": round(s, 4)}


def aggregate(runs: list[dict[str, Any]]) -> dict[str, Any]:
    by_cond: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_cond.setdefault(r["condition"], []).append(r)
    metrics = [
        "rule_accuracy",
        "rule_coverage",
        "prior_accuracy_mem",
        "top_token_share",
        "mean_memory_entropy",
        "train_rule_accuracy_cum",
        "heldout_rule_accuracy_cum",
        "heldout_coverage_cum",
        "alive_final",
        "elapsed_seconds",
    ]
    final_keys = [
        "train_rule_accuracy",
        "heldout_rule_accuracy",
        "heldout_rule_coverage",
        "heldout_prior_accuracy",
        "train_miner_accuracy",
        "heldout_miner_accuracy",
        "rule_count",
    ]
    summary: dict[str, Any] = {}
    for cond, items in sorted(by_cond.items()):
        entry: dict[str, Any] = {"n_seeds": len(items)}
        for m in metrics:
            entry[m] = _mean_std([float(x[m]) for x in items])
        for k in final_keys:
            entry[f"final_{k}"] = _mean_std([float(x["final"][k]) for x in items])
        summary[cond] = entry
    return summary


def _print_summary_table(summary: dict[str, Any]) -> None:
    print(
        "\n| 条件 | 种子数 | 记忆后缀纯规则 acc | top_token_share | 平均记忆熵 | 干净训练集规则 acc(末态) | 留出集规则 acc(末态) | 留出覆盖 | 留出查表 | 留出先验 |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cond, s in summary.items():
        print(
            f"| {cond} | {s['n_seeds']} | "
            f"{s['rule_accuracy']['mean']:.4f}±{s['rule_accuracy']['std']:.4f} | "
            f"{s['top_token_share']['mean']:.3f} | {s['mean_memory_entropy']['mean']:.3f} | "
            f"{s['final_train_rule_accuracy']['mean']:.3f} | "
            f"{s['final_heldout_rule_accuracy']['mean']:.3f} | "
            f"{s['final_heldout_rule_coverage']['mean']:.3f} | "
            f"{s['final_heldout_miner_accuracy']['mean']:.3f} | "
            f"{s['final_heldout_prior_accuracy']['mean']:.3f} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="只跑 seed=42 的快速试跑")
    parser.add_argument("--seeds", default="42-51", help="种子范围，如 42-51")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "experiments" / "results_2026-12-24_honest"),
    )
    args = parser.parse_args()

    if args.pilot:
        seeds = [42]
    elif "-" in args.seeds:
        lo, hi = args.seeds.split("-", 1)
        seeds = list(range(int(lo), int(hi) + 1))
    else:
        seeds = [int(s) for s in args.seeds.split(",")]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [{"cond": cond, "seed": seed} for cond in CONDITIONS for seed in seeds]
    print(
        f"共 {len(tasks)} 次仿真（{len(CONDITIONS)} 条件 × {len(seeds)} 种子），workers={args.workers}"
    )

    runs: list[dict[str, Any]] = []
    if args.workers > 1 and not args.pilot:
        from multiprocessing import Pool

        with Pool(processes=args.workers) as pool:
            for i, res in enumerate(pool.imap_unordered(_run_one, tasks), start=1):
                runs.append(res)
                print(
                    f"[{i}/{len(tasks)}] {res['condition']} seed={res['seed']} "
                    f"mem_rule_acc={res['rule_accuracy']:.3f} "
                    f"heldout_final={res['final']['heldout_rule_accuracy']:.3f} "
                    f"top_tok={res['top_token_share']:.3f} ({res['elapsed_seconds']}s)",
                    flush=True,
                )
    else:
        for i, task in enumerate(tasks, start=1):
            res = _run_one(task)
            runs.append(res)
            print(
                f"[{i}/{len(tasks)}] {res['condition']} seed={res['seed']} "
                f"mem_rule_acc={res['rule_accuracy']:.4f} "
                f"train_final={res['final']['train_rule_accuracy']:.3f} "
                f"heldout_final={res['final']['heldout_rule_accuracy']:.3f} "
                f"heldout_cov={res['final']['heldout_rule_coverage']:.3f} "
                f"top_tok={res['top_token_share']:.3f} H={res['mean_memory_entropy']:.3f} "
                f"({res['elapsed_seconds']}s)",
                flush=True,
            )

    summary = aggregate(runs)
    oracles = _text_oracle(reps=10)

    (out_dir / "matrix_raw_runs.json").write_text(
        json.dumps(runs, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "matrix_summary.json").write_text(
        json.dumps({"matrix": summary, "text_oracles": oracles}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with open(out_dir / "matrix_summary.csv", "w", newline="", encoding="utf-8") as f:
        fields = ["condition", "n_seeds"]
        for k in ("rule_accuracy", "top_token_share", "mean_memory_entropy"):
            fields.extend([f"{k}_mean", f"{k}_std"])
        fields.extend(
            [
                "final_train_rule_accuracy_mean",
                "final_heldout_rule_accuracy_mean",
                "final_heldout_rule_coverage_mean",
                "final_heldout_miner_accuracy_mean",
                "final_heldout_prior_accuracy_mean",
            ]
        )
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for cond, s in summary.items():
            row: dict[str, Any] = {"condition": cond, "n_seeds": s["n_seeds"]}
            for k in ("rule_accuracy", "top_token_share", "mean_memory_entropy"):
                row[f"{k}_mean"] = s[k]["mean"]
                row[f"{k}_std"] = s[k]["std"]
            for k in (
                "final_train_rule_accuracy",
                "final_heldout_rule_accuracy",
                "final_heldout_rule_coverage",
                "final_heldout_miner_accuracy",
                "final_heldout_prior_accuracy",
            ):
                row[f"{k}_mean"] = s[k]["mean"]
            writer.writerow(row)

    _print_summary_table(summary)
    print("\n纯文本直连上界（不经过神经网络）：")
    for k, v in oracles.items():
        print(
            f"  {k}: { {kk: vv for kk, vv in v.items() if kk.endswith('accuracy') or kk.endswith('coverage')} }"
        )
    print(f"\n产物已写入: {out_dir}")


if __name__ == "__main__":
    main()
