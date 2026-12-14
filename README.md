# forecast-bench

**用 LLM agent 预测现实事件，再让现实给它打分。** 框架全开源：本地 Ollama 免费跑；也原生支持 **Claude（Anthropic API）和 OpenAI**，以及任何 OpenAI 兼容接口。

- 时间冻结检索：agent 只能看到 cutoff 之前的新闻，从多个层面防止"未来信息"泄露
- 研究 agent + 预测 agent，用 **LangGraph** 状态机编排（plan → search 循环 → brief → forecast），每个节点的执行步骤都写进 trace
- 评测够严谨：Brier 带 **bootstrap 置信区间**、模型之间做**配对显著性检验**、**Murphy 分解**（校准 vs 分辨力）、**交叉拟合 Platt 校准**、多模型 leaderboard
- 可复现：LLM 调用缓存 + **证据快照**（`--frozen` 纯回放；研究模型不变时，不同预测模型看到完全相同的证据）
- 健壮：按 provider 限制并发，指数退避重试；单题失败只记录不中断；可选多次采样取中位数（`--samples`）
- 每次运行都生成完整 trace：证据、被过滤的文档数、token、延迟、成本
- FastAPI 实时预测接口，每条预测锁定时间戳写入 ledger，结算后打分

## 架构

```
已结算问题 (Polymarket Gamma API / JSONL)
        │  cutoff = 实际结算前 N 天（计划结束和实际关闭，取较早的）
        ▼
┌──────────────── Orchestrator (run_backtest.py, 并行) ────────────────┐
│  ResearchAgent                                                        │
│    plan(JSON 查询列表) ──▶ PointInTimeSearch ──▶ GDELT 新闻 (免费)       │
│        ▲         │            └─ LeakageGuard：丢弃 ≥ cutoff 的文档      │
│        └─ 第二轮 ─┘                                                     │
│    brief(引用证据 [i])                                                  │
│  Forecaster ──▶ JSON + Pydantic 校验，失败则把错误回传给模型重试          │
│  Memorization probe：不给检索，模型声称记得结果 → 标记并剔除             │
└──────────────────────────────────────────────────────────────────────┘
        │  LLMClient (OpenAI 兼容) ── SQLite 缓存 ──▶ 重跑可复现、零成本
        ▼
runs/<id>/trace.jsonl · summary.json · reliability.png
        │
server.py (FastAPI) ──▶ forecasts/ledger.jsonl（公开预测记录）
```

## Agent 图（LangGraph）

```mermaid
graph TD
  START([start]) --> plan
  plan -.需要更多证据.-> search
  plan -.证据足够.-> brief
  search -.还有轮次.-> plan
  search -.轮次用完.-> brief
  brief --> forecast --> END([end])
```

## 快速开始

```bash
pip install -r requirements.txt
pytest -q

# 1) 离线 mock，不需要任何模型
python -m fbench.run_backtest --questions data/sample_questions.jsonl --mock

# 2) 免费本地模型
ollama pull qwen2.5:7b
python -m fbench.run_backtest --polymarket 30 \
  --research-model qwen2.5:7b --forecast-model qwen2.5:7b \
  --model-cutoff 2024-09-01          # 只保留模型训练截止日期之后才结算的问题

# 3) Claude / OpenAI（根据模型名自动识别 provider，--provider 可手动指定）
cp .env.example .env                # 在 .env 里填 ANTHROPIC_API_KEY 或 OPENAI_API_KEY（.env 不会被提交）
python -m fbench.run_backtest --polymarket 30 \
  --research-model claude-sonnet-5-5 --forecast-model claude-haiku-5-5 \
  --research-price 2,10 --forecast-price 0.1,0.5 --model-cutoff <模型训练截止日期>
# OpenAI：--research-model <OpenAI 模型名> --provider openai
# 价格参数只用于在 summary 里统计成本，请按官网当前定价填写

# 4) 其他 OpenAI 兼容服务（OpenRouter 免费模型 / Groq / DeepSeek / vLLM）
# 在 .env 里填 LLM_BASE_URL=https://openrouter.ai/api/v1 和 LLM_API_KEY
python -m fbench.run_backtest --polymarket 30 --research-model <model> --forecast-model <model>

# 5) 多模型对比（置信区间 + 配对检验）
python -m fbench.compare_runs runs/<run_a> runs/<run_b> > leaderboard.md

# 6) 实时预测 API（研究和预测模型分别用 RESEARCH_MODEL、FORECAST_MODEL 指定，默认 qwen2.5:7b）
FORECAST_MODEL=claude-haiku-5-5 RESEARCH_MODEL=claude-sonnet-5-5 uvicorn server:app --port 8000
curl -X POST localhost:8000/forecast -H 'content-type: application/json' -d '{"title":"Will X happen by 2027-01-31?"}'
```

> `data/sample_questions.jsonl` 是**合成数据**，只用来跑通流程；mock 模式的分数没有意义。

设计取舍、防泄露、评测方法和失败模式的详细说明见 **[DESIGN.md](DESIGN.md)**。

## 设计取舍

| 决策 | 原因 |
|---|---|
| LangGraph 编排，节点内用 JSON 规划查询，不用原生 function calling | 图结构把循环和退出条件写清楚（最多几轮、证据够了就停），方便可视化和单测；小参数开源模型的 function calling 不稳定，但"返回 JSON 查询列表"很可靠 |
| 模型层不用 LangChain ChatModel | 只依赖 LangGraph 编排；模型层一个轻量客户端同时支持 Anthropic 原生 API 和 OpenAI 协议，依赖少，换模型只改模型名 |
| 只依赖 OpenAI 兼容协议 | 一行环境变量就能切换 Ollama / vLLM / 云端，方便做多模型对比 |
| 研究和预测可以用不同模型 | 研究需要推理能力，打分可以用小模型，用来对比成本和延迟 |
| 内容寻址缓存（SQLite） | key 包含模型、prompt、temperature、seed，重跑完全可复现，不会拿到过期结果 |
| 记忆探测的问题单独报告 | 检索过滤挡不住已经在权重里的信息，被标记的问题不能计入主分数 |

## 防泄露的三层设计

1. **检索层**：GDELT 只查 `[cutoff-30天, cutoff)` 这个时间窗；LeakageGuard 再按发布时间二次过滤。
2. **模型层**：`--model-cutoff` 只保留模型训练截止日期之后才结算的问题。
3. **审计层**：对每个问题做记忆探测。模型只要声称记得结果就标记（不看它说得对不对，否则等于按结果挑题），被标记的问题从主分数中剔除，原始回答留在 trace 里；trace 记录每一个被过滤的文档数。

题目的 cutoff 按**实际结算时间**算：Polymarket 的 `endDate` 只是计划结束时间，很多市场会提前结算。

## 当前状态

新闻搜索用的 GDELT 免费接口限速很严（官方说明是 5 秒一次，实际连续调用会被长时间拒绝）。代码已经做了全局限速和退避重试，搜索仍然失败的题会记为失败，不会在没有证据的情况下悄悄给出预测。题量大时证据收集会很慢；证据有快照，收集一次之后重跑不再访问接口。

第一轮真实结果只有**无证据对照组**（2026-12-01，run `20261201T004146-3a3a07`）：`claude-haiku-5-5` 不搜索、每题一次采样，40 题全部成功。Brier 0.291（95% CI 0.206 到 0.387），抛硬币是 0.25，按本批题的基准率猜是 0.234；log loss 0.936，ECE 0.304。记忆探针 40 题全部回答 UNKNOWN。总成本 0.011 美元，平均每题 3.1 秒。

怎么读：没有证据时，模型在训练截止之后的题上不比抛硬币好（置信区间包含 0.25）。它偏向「不会发生」（平均概率 0.39，而这批题 62.5% 结算为 YES），错得最重的是几道出乎意料的 YES。这是对照组该有的样子：说明分数不是靠记忆得来的。40 题互相相关、每题只采样一次，这个数字只能当基线，不能当结论。

带证据的回测还没有跑（新闻接口限速），所以还不能回答「证据值多少」。mock 模式只验证流程，分数没有意义。

## Roadmap

- [ ] 用真实模型跑第一轮回测并公布结果（包括跑得不好的题）：无证据对照组已跑，带证据的还没跑
- [x] 对照组：同一个模型、同一批题，去掉证据再跑一次（`--no-evidence`）
- [x] 选题去相关：同一个事件默认只取成交量最大的一个市场（`--max-per-event`）
- [x] 取 cutoff 时刻的 Polymarket 市场价格（`market_prob_at_cutoff`），作为市场基线；`--no-market-price` 可以关掉
- [ ] 给 `data/polymarket_resolved_after_2026-08-01.jsonl` 补上市场价格，重新计算对照组的市场基线
- [ ] 多模型排行榜：Brier、成本、延迟（Claude / OpenAI / Qwen / Llama / DeepSeek）
- [ ] 定时任务每周对未结算问题锁定预测（`score_ledger` 已实现打分）
- [ ] OpenTelemetry 导出到 Langfuse / Phoenix（都是开源可自托管）

## License

MIT
