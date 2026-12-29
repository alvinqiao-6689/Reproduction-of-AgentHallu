# 第 6 步链路测试：step_by_step

> Paper values are reference targets, not locally reproduced results. All reproduced metrics below are computed only from the supplied prediction files.

- Samples: **7 / 693**; gold hallucinated: **3 / 443**
- Full official dataset: **False**
- Parse success: **100.00%**
- Mean input tokens: **8048.1**; mean output tokens: **38.0**

| Metric | Paper Qwen3-8B (%) | Reproduced (%) | Delta (pp) |
|---|---:|---:|---:|
| Macro-F1 | 49.5 | 100.00 | +50.50 |
| Macro-recall | 54.2 | 100.00 | +45.80 |
| Judgment accuracy | 49.5 | 100.00 | +50.50 |
| Step localization accuracy | 15.1 | 100.00 | +84.90 |

Step-accuracy Wilson 95% interval: [43.85%, 100.00%].

| Category | Gold n | Paper step Acc (%) | Reproduced (%) | Delta (pp) |
|---|---:|---:|---:|---:|
| Planning | 0 | 4.5 | 0.00 | -4.50 |
| Retrieval | 1 | 28.1 | 100.00 | +71.90 |
| Reasoning | 1 | 17.0 | 100.00 | +83.00 |
| Human | 0 | 23.3 | 0.00 | -23.30 |
| Tool-Use | 1 | 3.9 | 100.00 | +96.10 |

## Metrics by trajectory length

| Level | n | Judgment Acc (%) | Step Acc (%) |
|---|---:|---:|---:|
| Level 2 (6-10) | 5 | 100.00 | 100.00 |
| Level 3 (>=11) | 2 | 100.00 | 100.00 |

## Metrics by domain

| Domain | n | Judgment Acc (%) | Step Acc (%) |
|---|---:|---:|---:|
| General Assistant | 1 | 100.00 | 100.00 |
| Math | 1 | 100.00 | 100.00 |
| Science | 2 | 100.00 | 0.00 |
| Tool Use | 1 | 100.00 | 100.00 |
| World Knowledge | 2 | 100.00 | 0.00 |
