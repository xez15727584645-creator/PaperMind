# PaperMind Research Agent

[![research checks](https://github.com/xez15727584645-creator/PaperMind/actions/workflows/check.yml/badge.svg)](https://github.com/xez15727584645-creator/PaperMind/actions/workflows/check.yml)

从本地论文查找证据，检查跨来源记录，按预算对比模型实验，生成可追溯的 Markdown 报告。支持中文和英文，在浏览器或命令行运行。

**Local-first research assistant** with a resumable four-role LangGraph workflow, citation checks, a stdio MCP experiment service and replayable trace assertions.

## 多 Worker 与共享推理服务

Windows 启动 `.\start-local.ps1 -Queued -Workers 4 -Slots 4`。四个独立 Worker 从 Redis Streams 消费任务，共享一份 Qwen3 权重。支持分槽心跳、异常重启、缩容接管和同一报告的恢复互斥。

RTX 3060 本地固定问题、8 并发对照：完成吞吐量 0.660 → 1.761 份/秒，排队 P95 10.86 → 2.31 秒，端到端 P95 12.42 → 4.68 秒。[完整对照、限制和复现步骤](docs/PARALLEL.md)

## FastAPI · Redis Streams · Docker

Windows 使用 `.\start-local.ps1 -Queued`，Docker 使用 `docker compose up -d --build --wait`。默认容器栈支持离线检索和报告，Qwen 推理可另启模型服务。工作台会自动轮询任务，保留暂停与恢复流程。

[部署、API 示例与并发压测](docs/DEPLOYMENT.md) · [Compose 集成测试](https://github.com/xez15727584645-creator/PaperMind/actions/workflows/compose.yml)

## LangGraph 动态编排、长期记忆与断点恢复

[使用说明、流程图与故障恢复测试](docs/SESSIONS.md)

运行 start-local.ps1，导入 demo/notes.md，模型填写 local-gguf。输入研究项目名并保存偏好，勾选检索后暂停，生成报告。刷新或重启后，在相同项目和文献范围的任务历史中继续。当前步骤、工具耗时与使用的记忆条数会显示在工作台中。

![LangGraph 真实模型工作台](docs/graph.png)

## Qwen3 与中文科研问答

[本轮完整对照](docs/BILINGUAL.md) · [中文交通论文问答集](docs/traffic-qa-zh.json) · [逐题模型输出](docs/paired-outputs.json)

默认启动 Qwen3-4B-Instruct-2507。中文短答优先保留 BM25 首位证据，英文短答自动核验候选答案。原模型可用 .\start-local.ps1 -SmallModel 启动。网页可手动切换核验策略。

在自建中文论文事实卡 60 题中，固定检索及提示后换模型，严格答对或正确拒答从 37 题升至 48 题；加入中文检索调整后为 56 题，无答案误答 1/20。英文 SQuAD 子集新配置答对或正确拒答 77/125，无答案误答 10/50。中文题由 AI 整理，未独立复标，策略选择参考了评测结果。

## 上一版证据短答与可复核评测

启动本地模型后导入文献，输入一个能用原文短语回答的问题，点击 **证据短答**。系统用 BM25 和向量检索召回候选，综合混合检索和交叉编码器的名次，从前两段中选择来源。无有效编号或原文中找不到答案时会拒答。该模式固定使用 local-gguf；原有四角色研究报告仍可单独使用。

[问答评测与重排对照](docs/QA.md) · [逐题结果](docs/qa-decisions.json) · [复核脚本](qa_replay.py)

从 SQuAD 2.0 开发集按文章划分，有 125 道英文留出题。上一版短答模式严格匹配 62/125，实际作答 56/125，作答中来源段落正确 40/56。50 道无答案题中误答 14/50。这是探索性短答评测，四角色长报告需要单独评估。

## 本地大模型与神经检索

![中文真实模型运行截图](docs/live.png)

**Windows x64 快速启动** · Python 3.12、curl 和 PowerShell。首次需要下载约 2.6 GB 的公开模型和本机推理引擎，下载脚本核验 SHA-256。在仓库目录运行：

    .\start-local.ps1

打开 http://127.0.0.1:8765 ，导入 demo/notes.md，展开「模型与检索来源」，在模型栏输入 **local-gguf**，检索选 **混合检索**，输入“什么是终点误差 FDE？”并点击“生成研究报告”。检查右侧的 planner、reader、writer、reviewer 和实际检索策略。首次检索时自动计算向量，之后读取 SQLite 缓存。删除文献同步清除其向量。“用示例试跑”仍为免模型的独立演示。

- [可选 Qwen2.5-1.5B-Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) 通过 llama.cpp 在 127.0.0.1:18765 提供推理。模型名填其他值则使用本机 Ollama。两个接口都只请求本机，Crossref 仍需显式选中。
- 通用手动路径：安装 requirements-neural.txt，执行 python fetch_models.py --qwen3，使用 [llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b13171) 的 llama-server -m reports/models/q3.gguf --host 127.0.0.1 --port 18765 -c 8192 -np 1，另开终端运行 python app.py。
- 只需要向量及重排时，执行 python fetch_models.py 即可。网页默认保留 BM25，选择 hybrid 或 rerank 后才启用神经检索。向量近邻可能包含无关条目，注意核对原文。英语模型对纯中文问题的适用性有限。
- 在已启动 llama-server 的环境执行 python research.py demo/live-task.json demo reports/live-run，结果应包含四个成功角色和非空 claims。设置 PAPERMIND_LIVE=1 后运行测试会强制检查这条真实链路。

**真实评测** · BEIR SciFact 官方测试集 300 条查询、5,183 篇文档。混合检索相对原版 BM25 的 Recall@10 从 78.76% 提至 83.39%，nDCG@10 从 0.6605 提至 0.6957。旧版交叉编码器重排的 nDCG@10 为 0.6911，新版融合重排为 0.7057。[评测方法、逐题排名与复现步骤](docs/EVALUATION.md)


## 两分钟试跑（纯离线关键词模式）

使用 Python 3.10+，在仓库根目录运行：

    python -m pip install -r requirements.txt
    python app.py

打开 [本地工作台](http://127.0.0.1:8765) → 点击「用示例试跑」。示例使用独立临时库。合成案例中，同一 DOI 对应两个年份；延迟上限 20 ms 时选中 lite，相对 base 的延迟降低 6 ms。点击「导出报告」或「下载轨迹」保存结果。

**使用自己的数据**

1. 导入带文字层的 PDF、UTF-8 Markdown 或 TXT（单文件最多 32 MiB）。输入问题，选择全部或单篇。点击结果可回到 PDF 物理页。扫描件需先 OCR。
2. 可选展开「模型与检索来源」，填写已在本机运行的 Ollama 模型名。模型需要支持 JSON 输出。可先运行 ollama list 查看名称，再用「生成研究报告」。不填写模型时，系统仅输出检索到的证据、元数据及计算结果。「仅检索」跳过模型及外部查询。
3. 可选勾选 Crossref。仅将原问题发送给 Crossref，返回最多五条候选记录。外部标题与 DOI 只用于来源审计，观点必须关联到本地原文。
4. 可选在「实验筛选与来源审计」中导入 [示例指标](demo/runs.json)，以 accuracy 最大、latency_ms ≤ 20 为约束，基线填 base。文献 JSON 对应 [任务示例](demo/task.json) 中的 records 数组。权重输入示例为 {"target":{"x":[2]},"checkpoint":{"module.x":[2]}}，仅传张量形状。
5. 点击生成。对照引文复查结论，检查审计冲突和工具调用记录。SQLite 文件保存在用户目录 .papermind/library.db。删除文献会移除文献库中的原文件副本及索引，既有报告的证据快照可在任务历史中单独删除。

## Agent 协作与边界

```mermaid
flowchart TD
  Q[Question] --> P[Planner]
  P --> S[BM25 + MiniLM + RRF + optional reranking]
  S --> R[Reader]
  S --> A[DOI audit]
  R --> G[Exact quote check]
  G --> W[Writer]
  W --> V[Reviewer]
  V -->|One revision| W
  V -->|Approved claims| M[Report]
  A --> M
  E[RunLedger MCP + WeightLens] --> M
  S -->|Offline fallback| M
```

- Planner 最多补充三条查询，检索保留原问题。各路结果按倒数排名融合，最多提供八段原文。片段按文件、物理页、段落和偏移去重。
- Reader 选择证据。Writer 只能使用通过逐字校验的引文与来源编号。Reviewer 接受或拒绝观点，全部拒绝时允许一次改写。四个角色分别调用同一个本地模型，使用独立指令和上下文。LangGraph 根据证据、引文校验和审查反馈动态路由，工具参数来自用户设置。
- 无命中时不生成观点。持久化报告在模型调用失败时可从检查点重试。引文匹配只能证明原文存在，语义支持仍需复核。Crossref 失败重试一次，随后继续本地流程。
- SQLite 缓存分段词频，每次查询扫描选定语料，适合个人论文库。OCR、跨会话对话记忆和大规模向量索引不在当前版本范围内。

## CLI 与评测

    python research.py demo/task.json demo reports/run-01 --contract demo/contract.json
    python integrations/tracecheck.py demo/contract.json reports/run-01/trace.jsonl

输出目录必须是新路径。CLI 读取指定目录顶层文档，生成 report.md、result.json 和 trace.jsonl。复制任务 JSON，添加 model 字段可开启本机模型。online 默认为 false。示例合同针对离线任务，改变查询、角色或工具后请提供对应的预期步骤。流程偏离合同返回退出码 1。轨迹包含查询与参数，分享前检查内容。

    python -m pip install reportlab
    python -m unittest -v
    python evaluate.py
    python search.py demo 终点误差

自动化测试覆盖 HTTP、PDF 页码、作用域、模型异常、拒绝与重写、引文过滤、远程重试、MCP 子进程和轨迹检查。默认测试使用固定响应，另提供真实模型集成测试。五个检索样例用于回归检查。详见 [集成来源](SOURCES.md)。
