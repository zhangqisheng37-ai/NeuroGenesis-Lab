# 案例研究：规则涌现与学习引擎

> **口径复核提示（2026-12-23）**：下文 §1–§3 中的“预测准确率 0.7–0.9 / 规则涌现”为历史旧口径结论，
> 经代码审计与 10 种子复测，该准确率主要反映神经元记忆中 token `'3'` 自回声序列的自循环命中，
> 而非算术规则学习。历史原文保留备查，复核证据与新实验数据见文末 **附录 5**。

NeuroGenesis Lab 的学习引擎（`AutoLearner`）通过观察神经元的记忆序列，自动发现符号规则并进行预测。本案例研究将探讨在长程仿真中观察到的规则涌现现象。

## 1. 实验设置

我们使用 `experiment_learning.toml` 配置运行了一个 300 ticks 的实验。该配置通过提高 `prediction_hit` 适应度权重，增强了对预测能力的选择压力，从而更容易观察到规则涌现。

```bash
python -m neurogenesis_lab run --config experiments/experiment_learning.toml --visualize --async-log --log-buffer-size 512
```

## 2. 观察到的现象

### 2.1 规则数量的增长

在实验初期，神经元的记忆序列较短，发现的规则数量较少。随着时间的推移，神经元积累了更多的记忆，`AutoLearner` 开始发现更多的 N-gram 规则。

- **初期**：规则数量缓慢增长，主要是一些简单的 2-gram 规则（如 `A -> B`）。
- **中期**：规则数量快速增长，出现了更复杂的 3-gram 和 4-gram 规则。
- **后期**：由于规则库容量上限（`max_rules`）的限制，规则数量趋于稳定。LRU 淘汰机制开始淘汰低支持度的规则，保留高支持度的规则。

### 2.2 预测准确率的提升

随着规则数量的增加，神经元的预测准确率也随之提升。

- **初期**：预测准确率较低，通常在 0.1-0.2 之间。
- **中期**：预测准确率稳步上升，达到 0.4-0.6。
- **后期**：预测准确率趋于稳定，通常在 0.7-0.9 之间。

### 2.3 预测驱动的能量分配

在启用了预测奖励的实验中，预测准确率高的神经元能够获得更多的能量奖励。这导致了能量分布的进一步分化。

- **高预测准确率神经元**：能量较高，更容易繁殖，将优秀的规则传递给子代。
- **低预测准确率神经元**：能量较低，容易死亡，被淘汰。

这种机制促进了整个种群预测能力的提升，形成了一种"适者生存"的演化动力学。

## 3. 结论

NeuroGenesis Lab 的学习引擎能够有效地从神经元的记忆序列中发现符号规则，并通过预测奖励机制促进种群预测能力的提升。这种结合了符号学习和神经演化的混合架构，为研究人工生命的认知能力提供了新的视角。

## 4. 附录：自适应稳定机制消融对照（2026-02-22）

为量化 `adaptive_decay` 与 `adaptive_reproduction` 的收益，补充了一组同种子消融实验。

### 4.1 实验配置与运行方式

- 同一随机种子：`seed=42`
- 同一仿真长度：`ticks=500`
- 唯一变量：`adaptive_decay` / `adaptive_reproduction` 开关

```bash
# 开启组
python -m neurogenesis_lab run --config experiments/ablation_adaptive_on.toml --output outputs/ablation_on

# 关闭组
python -m neurogenesis_lab run --config experiments/ablation_adaptive_off.toml --output outputs/ablation_off
```

实验输出：

- 开启组：`outputs/ablation_on/run_20260222_121401_330/run.jsonl`
- 关闭组：`outputs/ablation_off/run_20260222_121425_847/run.jsonl`

### 4.2 量化结果（ON vs OFF）

| 指标 | 开启 (ON) | 关闭 (OFF) | 变化（ON-OFF） |
|------|-----------|------------|----------------|
| `alive_mean` | 54.840 | 54.464 | +0.376 |
| `alive_std` | 13.628 | 14.059 | -0.431 |
| `pe_mean` | 0.02992 | 0.03104 | -0.00112 |
| `birth_rate_mean` | 0.3360 | 0.3578 | -0.0218 |
| `death_rate_mean` | 0.2322 | 0.2550 | -0.0228 |

运行摘要（终端汇总）：

- ON：`total_spikes=101`，`total_propagations=2124`，`births=168`，`deaths=117`，`prediction_accuracy=0.955`
- OFF：`total_spikes=100`，`total_propagations=2200`，`births=181`，`deaths=130`，`prediction_accuracy=0.957`

### 4.3 结论

该消融结果表明，自适应机制的主要收益体现在**稳定性增强**而非学习上限提升：

1. 种群波动降低（`alive_std` 下降）。
2. 预测误差均值降低（`pe_mean` 下降）。
3. 生死周转率降低（`birth_rate_mean`、`death_rate_mean` 同时下降）。

在本组参数下，学习准确率两组接近（OFF 略高 `0.002`），说明该机制更偏向生态稳态调节，而非直接抬升预测准确率上限。

---

## 5. 口径修正与 300-tick 复测（2026-12-23 附录）

### 5.1 本次修复了什么

1. **准确率口径拆分**：区分 `rule_accuracy`（纯学习规则）、`prior_accuracy`（内置单位数算术先验）、`combined_accuracy`（旧混合口径）与 `rule_coverage`，统一分母为全部评估样本位。`AutoLearner` 默认 `use_arithmetic_prior=False`，进化奖励不再发给内置计算器。
2. **增量累积 + 真 LRU**：规则库不再每学习窗口全量清零重建，改为 `RuleDiscovery.accumulate` 跨窗口累积支持度并用 `move_to_end` 维护真实访问顺序，超 `max_rules` 时由 `RuleStore.evict_lru` 从头部淘汰最久未使用规则；同时修复 `rule_count` 随表达式表反复累加的漂移。
3. **配置与日志闭环**：`experiment_learning.toml` 的 `[learning]` 段此前未被 `build_sim_config` 读取（实际跑的是代码默认 `interval=10, max_rules=500, reward=0.1, penalty=0.02`），现已接入 `SimConfig.learning` 并生效；学习指标同步写入 `run.jsonl` 的 `auto_learning` 与 `summary.learning_summary`。

### 5.2 实验设计与结果

配置：`experiments/experiment_learning.toml`（300 ticks，网络参数同 §1），种子 `42..51` 共 10 个。为消除上述配置加载差异的混淆，采用固定学习超参数的受控对比：

- 参数集 A（旧代码默认）：`interval=10, max_rules=500, reward=0.1, penalty=0.02`
- 参数集 B（TOML `[learning]` 原意）：`interval=5, max_rules=1000, reward=0.2, penalty=0.05`

| 参数集 | 模式 | 旧/混合口径准确率 | 纯规则准确率 `rule_accuracy` | 内置先验准确率 `prior_accuracy` | 最终规则数 |
|------|------|------|------|------|------|
| A | 旧代码基线 | 0.9192 ± 0.0016 | — | — | 3 |
| A | 新代码纯规则奖励 + 增量 LRU | 0.9116（混合） | **0.9036 ± 0.0020** | 0.0080 | 3 |
| A | 新代码混合奖励 + 增量 LRU | 0.9192（混合） | 0.9119 ± 0.0017 | 0.0073 | 3 |
| B | 旧代码基线 | 0.9028 ± 0.0040 | — | — | 3 |
| B | 新代码纯规则奖励 + 增量 LRU | 0.8897（混合） | **0.8798 ± 0.0023** | 0.0100 | 3 |
| B | 新代码混合奖励 + 增量 LRU | 0.9028（混合） | 0.8941 ± 0.0044 | 0.0088 | 3 |

正式 CLI 单种子复跑（`seed=42, ticks=300`）：
- 新代码 `run --config experiments/experiment_learning.toml`：`rule_accuracy = 0.879`，`prior_accuracy = 0.010`，`combined_accuracy = 0.889`，`rule_coverage = 0.902`（JSONL 含 `auto_learning` 与 `learning_summary`）。
- 旧代码同命令：`prediction_accuracy = 0.920`（混合口径，实际使用代码默认学习参数）。

### 5.3 根因结论：0.88–0.90 的准确率来自 token 自回声，而非算术规则

1. **算术先验不是主因**：纯内置算术先验命中率仅约 **0.8%–1.0%**（记忆中混入了非算术 token，且需满足末尾恰好是单数字运算式才命中）。
2. **唯一存活的 N-gram 规则是 `'3' -> '3'`**：典型 run 的最终规则库仅含 trigram `(51, 51, 51)` 与 bigram `(51, 51)`（token 51 即 ASCII `'3'`）。诊断 tick 300 时 30 条有效神经元记忆序列中，**29 条为纯 `[51, 51, ..., 51]` 回声序列**，只有 1 条保留包含 `1+2=3` 五种字符的多样序列。
3. **`min_support` 按神经元去重过滤放大了这一现象**：`mine_pattern_counts` 对每条记忆序列内的 n-gram 先去重再跨神经元计数。`(61, 51)`（`'='` → `'3'`）只出现在那 1 条多样记忆序列里，支持度为 1 < `min_support=2`，被过滤；而 `'3' -> '3'` 出现在近 30 条回声记忆里，成为几乎唯一的大规则。
4. **泛化探针为 0**：40 次新代码受控实验中，纯规则对训练过的 `"1+2="` 预测出 `'3'` 的次数为 **0 / 40**，对未见表达式（`"4+5="` 等）同样全部返回 `-1`。0.88 的准确率来自对大量全 `'3'` 记忆序列预测 `'3'` 的命中。

**结论**：本次修复保证了指标口径诚实、规则库真增量与真 LRU，但不能改变“当前网络动力学产生的是 token 回声而非可泛化算术规则”这一底层事实。若要研究真正的规则涌现，下一步应针对回声自激（如事件 `token_id` 去重/不应期、抑制同源 token 连发）与按出现次数而非按神经元去重的支持度统计做机制实验，并辅以未见表达式泛化率作为核心评价指标。
