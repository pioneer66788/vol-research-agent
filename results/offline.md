模型：`offline-planner`

| 任务组 | 任务数 | 成功率 | 工具精确率 | 工具召回率 | 平均模型调用 |
|---|---|---|---|---|---|
| standard | 22 | 90.9% | 92.0% | 100.0% | 2.1 |
| paraphrase | 8 | 25.0% | 25.0% | 25.0% | 2.0 |
| all | 30 | 73.3% | 75.8% | 80.6% | 2.1 |

| 检索组 | 查询数 | Hit@1 | Hit@3 | MRR |
|---|---|---|---|---|
| literal | 12 | 100.0% | 100.0% | 1.000 |
| paraphrase | 12 | 58.3% | 66.7% | 0.662 |

| 注入的错误 | 注入数 | 被核查器拦下 |
|---|---|---|
| perturb | 15 | 15 |
| swap | 15 | 0 |

失败任务 8 个：
- `data-2`：未通过 tools
- `kb-2`：未通过 tools
- `para-1`：未通过 tools, values
- `para-2`：未通过 tools, values
- `para-3`：未通过 tools, values
- `para-5`：未通过 tools, values
- `para-6`：未通过 tools, values
- `para-7`：未通过 tools, values
