# 评估预注册（EVAL_PLAN）

登记日期：2026-11-29。本文件在任何 test 数据被下载或读取之前写定并 commit。
**看到 test 结果之后，任何人（包括 agent）都不得修改本文件。**
在此之前如需修改，须单独 commit 并在文末“修订记录”写明原因。

文末的 JSON 块是代码实际读取的参数；它与正文不一致时视为错误，须在 test 之前修正。

## 1. 登记时已经知道什么
- 2024-01-01 至 2026-10-31 的全部数据和结果都已看过（见 `docs/results.md`）。因此这段时间只是**开发数据**，
  其中 2026 年 1–10 月不再称为 test，任何基于它的结论都是探索性的。
- 2026-11-01 至 11-07 的数据（含价格）在早期的一周数据集里出现过。11 月整月不用于选择，也不计分，
  只在 test 阶段作为训练历史使用。
- 选择规则是在看过开发数据之后定的。对规则的检验只来自 test 窗口。

## 2. 数据划分
| 用途 | 日期（settlement date） |
|---|---|
| 开发（训练、调参、选择） | 2024-01-01 至 2026-10-31 |
| 不计分的缓冲期 | 2026-11-01 至 2026-11-30 |
| **Test（只评估一次）** | **2026-12-01 至 2027-03-31** |

## 3. 候选与选择规则
- **主方案：rolling（每月重训）。** holdout 和 cv 只作探索性对照，不得用来选模型。选定 rolling 时已经看过三种方案
  在开发数据上的结果，因此它只能由 test 窗口来检验。
- 候选：seasonal naive、LightGBM、SARIMAX、Chronos-2，各自在 price 和 spread（price − 2.0 × 已知气价）
  两个 target 上，参数网格以本次 commit 的 `models.py` 为准。
  2.0 是热耗率（MWh_th/MWh_e），相当于 50% 效率，不含碳成本。
- 评估方式：月度滚动。2025-01 至 2026-10 的每个月，用该月开始前两天为止的全部数据训练，再预测该月。
- **选择指标：这 22 个月里所有有价格的半小时上，10 个分位数的平均 pinball loss（按半小时汇总，不按月平均）。**
- 规则：平均 pinball 最低的（模型, target, 参数）是唯一的主模型。有非有限预测值的候选直接淘汰。
  不因差异不显著而改选。
- 基准：用同一规则在 seasonal naive 内部选出的设置。

## 4. 按规则得到的结果（只用开发数据）
| 角色 | 模型 | target | 参数 | 开发期 pinball |
|---|---|---|---|---:|
| **主模型** | LightGBM | spread | level, num_leaves=15, min_data_in_leaf=500, rounds=500 | 5.653 |
| 基准 | Seasonal naive | spread | window_days=182, block_hours=4 | 10.873 |

数字来自加入需求预测补齐（第 5 节）之后重跑的全部候选；补齐前主模型和基准也是这两个。
第二名 Chronos-2（spread, context_days=170）为 5.693，与主模型只差 0.040，两者实质上打平。
主模型之所以是 LightGBM，只是因为规则取最小值。

## 5. Test 阶段的做法
- 2026-12、2027-01、02、03 每个月：用该月开始前两天为止的全部数据重训，预测该月。参数不变。
- NESO 日前需求预测在截止时未发布的半小时，用 D-7 实际需求加当时的分布式风光估计、减 D 日分布式风光预测补齐
  （`dataset.demand_fallback`）。
- 特征、信息边界（D-1 10:00 UK）、时间戳处理与本次 commit 相同。任何代码改动都要作为“偏离”列出原因。
- 某个数据源停更或格式变化时，记录为偏离，不得借机改模型或参数。
- 没有价格的半小时不计分。
- Test 数据只在 2027-04-01 之后、为最终评估读取；每次读取都写入 `docs/test_access_log.jsonl`。
- 下载时丢弃 2026-10-31 之后日期的行；之后的数据只能放在 `data/locked/`。
- 下载和跑 test 的脚本在登记时**尚未编写**，须在读取 test 数据之前写好并 commit。

## 6. 指标
- **主要指标：** test 窗口的平均 pinball loss，主模型对比基准。
- 次要指标（只做描述，不用于改结论）：MAE、CRPS、80%/90% 覆盖率、电池调度收入（规格见 `battery.py`）。
- 其他模型在 test 上的结果可以报告，但必须标为探索性，不得据此更换主模型。

## 7. Eval gate：任何一项不通过，结果不得写入 results.md
1. **本文件已冻结：** 已 commit、无未提交改动，且最后一次改动早于第一次 test 数据读取。
2. **扰动测试（所有模型、两个 target）：** 改动决策时刻无法知道的任何数据，预测须逐位不变
   （`tests/test_no_lookahead.py`，连同时间戳换算测试）。
3. **时间戳敏感性：** 把所有按发布时间戳挑选的预测输入的截止时刻提前 1 小时（等价于每个发布时间晚 1 小时），
   重建数据并重跑主模型。须同时满足：pinball 相对变化不超过 2%；仍满足第 5 项；
   不做延迟时能复现已保存的数据表和预测。
4. **分位数单调性：** 所有保存的预测都是有限值，且 10 个分位数不交叉（容差 0.0001 £/MWh）。
5. **Block bootstrap：** 主模型减基准的逐日平均 pinball 差，按 7 天为一块循环重抽样 10,000 次，种子 0，
   95% 分位区间的**上界须小于 0**。
- 报告中任何其他“A 优于 B”的说法，区间包含 0 时必须标明不显著。
- **登记时的 gate 状态：第 3 项未通过。** 延迟 1 小时后主模型 pinball 5.653 → 5.810（+2.79%，门槛 2%）。
  原因是 NESO 日前需求预测在截止前 15–27 分钟才发布，延迟后几乎每天都缺，只能用第 5 节的补齐值。
  门槛不变；在 gate 通过之前 `docs/results.md` 不得重写。其余各项（第 2、4、5 项，含延迟后的 bootstrap）通过。

## 机器可读参数
```json
{
  "registered": "2026-11-29",
  "development": {"start": "2024-01-01", "end": "2026-10-31"},
  "selection": {"start": "2025-01-01", "end": "2026-10-31", "metric": "mean_pinball", "scheme": "monthly_rolling"},
  "test": {"start": "2026-12-01", "end": "2027-03-31"},
  "primary": {"model": "lightgbm", "target": "spread",
              "config": "target_mode=level;num_leaves=15;min_data_in_leaf=500;rounds=500"},
  "benchmark": {"model": "seasonal_naive", "target": "spread", "config": "window_days=182;block_hours=4"},
  "gate": {"publication_delay_minutes": 60, "max_relative_pinball_change": 0.02,
           "quantile_tolerance": 0.0001, "block_days": 7, "bootstrap_draws": 10000, "seed": 0, "level": 0.95}
}
```

## 修订记录
（无）
- 2026-11-30：见下方 “Deviations and amendments (2026-11-30)”。正文和 JSON 未改动。

## Deviations and amendments (2026-11-30)

Recorded before any holdout price exists (the holdout starts 2026-12-01). All text above is unchanged. This
section adds to it and does not replace it.

1. **What this plan pre-registers.** The plan was committed in 2732eb0 at 2026-11-29 20:52:05 UTC. That was
   after every development forecast had been made (the stored forecasts are dated 17:27 to 20:46 UTC that
   day) and after the development results had been seen. Section 1's statement that the plan was written
   before test data was read holds for the holdout only.
   - **Development results** (2024-01-01 to 2026-10-31), including the section 3 selection and the section 4
     table, are **exploratory**.
   - **This plan is a pre-registration only for the holdout**, 2026-12-01 to 2027-03-31.
2. **The primary is computed, not entered by hand.** The `primary` and `benchmark` in the JSON block were
   typed in; no code computed them.
   - From this amendment, `src/power_price_forecast_agent/selection.py` computes both with the section 3 rule
     from the stored forecasts.
   - A new gate check, `selection_matches_plan`, fails if either differs from the JSON. It is added to
     section 7.
   - Run on 2026-11-30, the rule gives the JSON's primary (LightGBM, spread,
     `target_mode=level;num_leaves=15;min_data_in_leaf=500;rounds=500`) and benchmark (seasonal naive,
     spread, `window_days=182;block_hours=4`). 102 candidates, none eliminated.
   - **The primary is not amended. The JSON is unchanged.**
3. **The choice is within noise.**
   - The top two candidates are both LightGBM spread: `num_leaves=15, min_data_in_leaf=500, rounds=500`
     (5.6525) and `num_leaves=63, min_data_in_leaf=500, rounds=200` (5.6590). They differ by 0.0064
     pinball (0.11 %).
   - As section 3 says, the minimum is taken and the choice does not switch for an insignificant gap. No
     tie-break is added; `selection.py` stops with an error on an exact tie.
   - Correction to section 4, whose text is left as written: the runner-up is that LightGBM setting, not
     Chronos-2. Chronos-2 (spread, `context_days=170`) is fifth.
4. **The experiment's per-scheme picks are a secondary analysis.**
   - `experiment.evaluate` picks a setting separately for each model, target and scheme on that scheme's 2025
     validation days. For LightGBM spread under rolling it picks `num_leaves=63, rounds=200`.
   - It also drops a half-hour for every model when any forecast there is non-finite, instead of eliminating
     the candidate.
   - These picks, and everything in `docs/results.md` that ranks them, are secondary. They do not choose the
     primary or the benchmark.
