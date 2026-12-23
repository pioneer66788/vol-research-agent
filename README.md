# Vol Research Agent

[English overview](README.en.md) · [真实市场实验](results/market.json) · [评测报告](results/v2.md)

**一句“哪个模型更准”，可能有两个相反的答案。** 在美国市场数据上，HAR 的 QLIKE 低于随机游走，MSE 却更高。本项目把数据、评价指标、工具返回值和检验结果放在一起，方便追查结论从何而来。

![本地工作台运行记录](docs/demo.gif)

## 三分钟体验

在解压后的仓库根目录运行以下命令。需要 Python 3.11+。

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS 或 Linux 请改用 source .venv/bin/activate
python -m pip install -e ".[dev]"
volagent serve --model offline
```

打开 [本地工作台](http://127.0.0.1:8000/)。Windows 完成安装后也可双击 demo.bat。服务仅供本机使用。

1. 运行默认问题，展开 compare_forecasts 和 dm_test，核对两种损失及其统计检验。
2. 切换到压力情景，运行后勾选继续追问，输入“再拟合 HAR”，检查参数是否保留 sim_stress。
3. 点击审批演示并运行，检查报告正文，再决定是否允许写入 reports/。

离线模式由规则选择工具。真实模式使用 LangChain 的 ChatOpenAI 适配器。复制 .env.example 为 .env 并配置兼容服务后，运行 `volagent serve --model live`。真实模式会向所选服务发送问题和工具结果，可能产生费用。请勿输入敏感数据。

## 真实市场实验

数据来自 [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) 的 Fama/French 3 Factors 日频 CSV 压缩包。使用本地 202608 版本，原始数据未随仓库分发。下载其他修订版可能得到不同结果。

```bash
python scripts/market.py F-F_Research_Data_Factors_daily_CSV.zip
```

1990–2025 年每个交易日将 Mkt-RF 加回 RF，以百分点为单位平方，每 5 个交易日求和，不重叠，尾部不完整区间舍弃。这是低频方差代理，区别于工作台中的日内 RV。HAR 用 1、5、22 个区间的历史信息，每次滚动估计 500 个区间。预测期末从 1999-11-29 到 2025-12-29，共 1,313 个样本外预测。

| 损失 ↓ | 随机游走 | 22 期均值 | HAR | HAR 减随机游走的 DM | 双侧 p |
|---|---:|---:|---:|---:|---:|
| MSE | 256.934 | 291.355 | 345.032 | 0.846 | 0.398 |
| QLIKE | 0.753 | 0.565 | 0.391 | −6.279 | 4.62e−10 |

仅 QLIKE 下的差异达到 5% 显著性水平。两种损失对误差的权重不同，不能据此断言 HAR 在所有场景都占优。该实验独立运行，浏览器默认使用模拟样本。

## 工作流程

```mermaid
flowchart LR
    Q[提问] --> M[model<br/>决定下一步]
    M -->|需要工具| T[tool<br/>每次执行一个]
    T -->|还有调用| T
    T -->|执行完| M
    M -->|给出回答| V[verify<br/>核查数字]
    V -->|找不到来源，重写一次| M
    V -->|通过或标记| E[结束]
    T -.-|每步存档| DB[(SQLite)]
```

| 文件 | 作用 |
|---|---|
| `models.py` | HAR-RV、滚动预测、MSE / QLIKE、DM 检验 |
| `data.py` | 读取 RV、把日内 K 线聚合成 RV |
| `tools.py` | 工具定义、参数校验、错误处理 |
| `rag.py` | 笔记切块与 BM25 检索 |
| `agent.py` | 状态图、断点恢复、审批 |
| `grounding.py` | 数字核查 |
| `llm.py` | 真实模型接口与离线规划器 |
| `evaluate.py` | 自动评测 |

## 评测和复现

| 离线实验 | 结果 | 如何理解 |
|---|---:|---|
| 原始任务 | 22/30 → 30/30 | 用于调试的已知问题 |
| 新增挑战 | 5/12 | 陌生措辞仍会触发错误工具 |
| 参数组合 | 72/72 | 覆盖数据集、模型和窗口传递 |
| 数字错误注入 | 60/60 | 改值、交换、变号各 20 个案例 |
| 检索改写题 | 7/12 | 首条结果命中数 |

例如“sim_stress 的中位数是多少？”在离线模式下会被路由到笔记检索。直接询问“sim_stress 的描述性统计”可得到中位数。这一失败出在规划环节，底层工具具备计算能力。完整失败清单见 [评测报告](results/v2.md)。

```bash
python -m pytest -q
volagent eval --model offline --inject --out results/v2
python scripts/compare.py results/offline.json results/v2.json
# 可选，配置好外部模型后，先用 5 题检查接口与成本
volagent eval --model live --suite smoke --out results/live-smoke
```

[原版记录](results/offline.md) 仅覆盖 30 题。新版 full 包含原来的 22 道标准题和 8 道改写题，另有 12 道挑战题及 72 个参数组合。后者由 2 个数据集、3 种模型和 12 个窗口组合而成。请分组阅读，避免用模板题拉高的总分估计自然语言能力。要只跑原题，使用 `--suite original`。故障注入始终单独使用原题中的数值任务。

规则开发参考过原题，挑战题也是自编的。对照脚本按共同 ID 比较通过情况，核查标准亦有变化，结果仅用于开发回归。检索另测 24 题。真实模型的协议测试使用本地模拟服务，尚无付费模型实测成绩。

## 数字核查边界

核查器对当前轮次的证据做带符号舍入匹配，并对常见字段、模型和损失名称进行局部配对。核查不通过时允许重写一次。复杂转述、同一轮多数据集混写和缺少标签的数字仍可能漏检。未绑定的小整数会跳过。工具重算得到的标准答案可验证调用一致性，不能独立证明统计实现正确。

## 更多命令

```bash
volagent import-bars bars.csv --name my_data
volagent ask "比较 my_data 上各模型的损失" --model offline
volagent ask "比较 sim_calm 的损失并保存报告" --model offline
volagent resume THREAD_ID --approve
volagent resume THREAD_ID
```

导入文件含 datetime、close，可选 open。数据使用同一时区。未指定数据集的离线计算默认沿用上一轮，首次默认 sim_calm。服务不含登录鉴权。项目用于研究教学，不提供投资建议。

## 参考文献

- Corsi, F. (2009). A Simple Approximate Long-Memory Model of Realized Volatility. *Journal of Financial Econometrics*.
- Diebold, F. X., & Mariano, R. S. (1995). Comparing Predictive Accuracy. *Journal of Business & Economic Statistics*.
- Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the Equality of Prediction Mean Squared Errors. *International Journal of Forecasting*.
- Patton, A. J. (2011). Volatility Forecast Comparison Using Imperfect Volatility Proxies. *Journal of Econometrics*.

## 许可证

[MIT](LICENSE)
