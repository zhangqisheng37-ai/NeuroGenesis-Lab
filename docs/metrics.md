# 可观测性指标（Metrics）

本文档基于以下代码事实：

- `src/neurogenesis_lab/protocols.py`
- `src/neurogenesis_lab/network.py`
- `src/neurogenesis_lab/vectorized.py`
- `src/neurogenesis_lab/observability.py`

## 1) TickSnapshot（引擎统一快照）

`tick()` 返回统一快照（`TickSnapshot`）。核心字段：

| 字段 | 说明 |
|------|------|
| `schema_version` | Schema 版本 |
| `tick` | 当前 tick |
| `alive_neurons` | 存活神经元数 |
| `total_neurons` | 总神经元数 |
| `tick_spikes` | 本 tick 放电数 |
| `propagation_count` | 本 tick 传播数 |
| `births` | 本 tick 出生数 |
| `deaths` | 本 tick 死亡数 |
| `prediction_error` | 本 tick 预测误差 |
| `mean_energy` | 存活神经元平均能量 |
| `ready_events` | 就绪事件数（两引擎均可提供） |
| `rule_count` | 可选，`AutoLearner` 注入；实际规则条目数（trigram + bigram + 表达式模式表长度） |
| `prediction_accuracy` | 可选，当前奖励策略的累计命中率；默认 `use_arithmetic_prior=False` 时等于 `rule_accuracy` |
| `rule_accuracy` | 可选，纯学习规则（trigram/bigram 推理，不含算术先验）累计命中率 |
| `rule_coverage` | 可选，纯学习规则给出非 `-1` 预测的样本占比 |
| `prior_accuracy` | 可选，仅内置硬编码单位数加减乘先验的累计命中率（对照用） |
| `combined_accuracy` | 可选，旧混合口径（先验优先 + 规则回退）累计命中率（对照用） |
| `heldout_accuracy` | 可选，`AutoLearner` 注入；干净留出探针上纯学习规则的累计命中率（`heldout_exprs` 未配置时为 0） |
| `heldout_coverage` | 可选，干净留出探针上纯学习规则给出非 `-1` 预测的累计覆盖率 |
| `heldout_prior_accuracy` | 可选，同一批干净留出探针上内置算术先验的累计命中率（同格式对照） |
| `train_probe_accuracy` | 可选，干净训练探针（`train_exprs`）上纯学习规则的累计命中率 |
| `top_token_share` | 可选，参与评估的读出序列合并后最高频单一 token 占比（防单一 token 刷屏监控指标） |
| `mean_memory_entropy` | 可选，各读出序列归一化 Shannon 熵的均值（口径同 `Neuron.finalize_tick`） |

> 上述准确率口径统一分母：均为**所有满足记忆长度 ≥ 4 的参与评估样本位数**（`total_predictions`），
> 包含模型未给出预测（输出 `-1`）的样本，避免只统计有把握样本造成虚高。

**重要边界说明（2026-12-24 补充）**：`rule_accuracy` 等后缀指标默认在神经元定长 `mem` 缓冲上取「前 N-1 个猜最后 1 个」，规则也挖自同一批 `mem`，存在训练/评估同源；即便配置 `episode_readout=true` 消除了跨回合拼接，后缀评估考的仍是「记忆片段末尾字符」而非组合泛化能力（实验中传播包以末尾 `'3'` 收尾时该指标可达 0.9998，而干净留出探针只有 0.125）。`get_summary()` / JSONL `summary.learning_summary` 另提供 `evaluate_probes()` 瞬时指标（`train_rule_accuracy`、`heldout_rule_accuracy`、`heldout_rule_coverage`、`heldout_prior_accuracy`、`train_miner_accuracy`、`heldout_miner_accuracy` 与逐题 `heldout_details`），评估泛化应以 `heldout_rule_accuracy`（并结合 `heldout_rule_coverage`）为准。详见 `docs/postmortem_fake_90_accuracy.md` 与 `docs/case_study_learning.md` 附录 6。

## 2) EngineSummary（引擎统一摘要）

`get_summary()` 返回统一摘要（`EngineSummary`）。

| 字段 | 说明 |
|------|------|
| `schema_version` | Schema 版本 |
| `total_neurons` | 总神经元数 |
| `alive_neurons` | 存活神经元数 |
| `total_spikes` | 累计放电数 |
| `total_propagations` | 累计传播数 |
| `birth_count` | 累计出生数 |
| `death_count` | 累计死亡数 |
| `pe_moving_avg` | PE 滑动均值 |
| `active_ratio` | 活跃占比 |
| `mean_energy` | 平均能量 |
| `corpse_pool_free` | 仅 `Network` |
| `corpse_pool_reused` | 仅 `Network` |

## 3) JSONL 报告结构（observer/logger）

`NetworkObserver.generate_report()` 生成结构：

```json
{
  "schema_version": "2.0.0",
  "metrics": {...},
  "learning": {...},
  "trends": {...},
  "auto_learning": {...},
  "debug": {...}
}
```

- `auto_learning`：仅当传入 `snapshot` 含学习指标时写入，包含 `rule_count` 与上述 5 个准确率/覆盖率字段。
- `summary` 记录：当 `log_summary(..., learn_summary=...)` 提供学习汇总时，包含顶层 `learning_summary` 字段（含 `rule_count`、`trigram_rules`、`bigram_rules`、`pattern_rules`、`total_predictions`、`correct_predictions`、`use_arithmetic_prior` 及各口径准确率）。

### 3.1 `metrics` 字段

来源：`NetworkObserver.get_network_metrics()`

- `total_neurons`
- `alive_neurons`
- `dead_neurons`
- `total_connections`
- `avg_connections`
- `mean_energy`
- `queue_size`
- `avg_novelty`
- `avg_emotion`
- `avg_entropy`
- `active_ratio`
- `corpse_count`

### 3.2 `learning` 字段

来源：`NetworkObserver.get_learning_metrics()`

- `total_spikes`
- `total_propagations`
- `pe_moving_avg`

### 3.3 `trends` 字段

来源：`NetworkObserver.get_trend_metrics()`

- `pe_moving_avg`
- `birth_rate`
- `death_rate`
- `alive_trend`
- `effective_propagation_rate`

## 4) 输出文件约定

`ObservabilityLogger` + `create_experiment_logger()`：

- 默认主文件：`run.jsonl`
- gzip：`run.jsonl.gz`（`--gzip-output`）
- 轮转：`run_0001.jsonl(.gz)`、`run_0002.jsonl(.gz)`（`--max-file-size > 0`）
- 采样：仅每 `N` tick 记录（`--log-interval N`）
- 异步写盘：`--async-log` + `--log-buffer-size`

说明：

- `config` 记录与 `summary` 记录不受 tick 采样跳过影响。
- 输出目录默认由 `run` 命令创建在 `outputs/` 下时间戳实验目录。

## 5) checkpoint 文件约定

`run` 命令按间隔输出：

- `checkpoint_tick_<global_tick>.pkl`

由 `--checkpoint-interval` 与 `--checkpoint-dir` 控制，`--resume-from` 恢复。

## 6) Rust 状态观测（info）

`python -m neurogenesis_lab info` 输出：

- `Rust Core: available|unavailable`
- 可用组件列表（来自 `core_bridge.rust_core_status()`）

用于确认 Rust 路径是否可用（特别是 benchmark 对照时）。
