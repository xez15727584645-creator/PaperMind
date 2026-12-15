# FastAPI + Redis Streams · 部署与压测

## 启动

Windows PowerShell 在仓库根目录执行 `.\start-local.ps1 -Queued`。脚本按需下载并校验模型和 Redis Windows 社区移植版，仅监听回环地址。默认 Redis 端口 16380，设置 PAPERMIND_REDIS 可改用独立 Redis 实例。原有不带参数的单机模式继续使用标准库 HTTP 服务。

Docker Compose 基础模式（关键词检索、原文报告、队列和任务历史）：

    docker compose up -d --build --wait
    docker compose ps
    docker compose logs -f worker
    docker compose down

要在容器内运行 Qwen3，先在宿主机安装 Python 与 curl 并下载模型，再启用可选模型服务：

    python fetch_models.py --qwen3
    docker compose -f compose.yaml -f compose.model.yaml up -d --build
    docker compose -f compose.yaml -f compose.model.yaml logs -f model

等模型加载完成后在工作台填写 local-gguf。若切换到外部模型，设置 PAPERMIND_LLAMA_URL 或 PAPERMIND_OLLAMA_URL 为容器能访问的服务地址。本地模型配置默认使用 CPU。模型文件从 reports/models 只读挂载，SQLite 和 Redis AOF 各用独立命名卷。停止模型栈时同样指定两个 Compose 文件。

## 接口与任务语义

访问 http://127.0.0.1:8765 ，接口文档位于 /api/docs，健康检查 /health。API 与 Worker 必须指向同一 SQLite 文件和专用 Redis 数据库。仅用于可信单用户环境，未实现公网认证。

1. POST /add/notes.md，body 为文件原始字节。POST /research 提交 JSON，例如 {"query":"FDE","project":"demo"}。返回 HTTP 202 和 ticket、poll。POST /resume 接收原报告 id、project、scope，使用相同的异步协议。
2. 按 poll 路径 GET /jobs/{ticket}。状态从 queued、running 进入 done、paused 或 failed。最终 result.job 为持久化报告编号，区别于临时 ticket。短答无持久化报告。网页自动轮询。提交同一请求时可复用随机 Idempotency-Key，键相同但输入不同返回 409。
3. Redis Lua 将去重、容量检查及入队原子化。默认最多 256 个未确认任务，满时返回 429。最终响应和幂等键保留 3600 秒，可通过 PAPERMIND_QUEUE_LIMIT 和 PAPERMIND_RESULT_TTL 调整。删除 SQLite 报告不会提前清除 Redis 响应缓存。
4. 每个库运行一个进程池，默认 4 个独立 Worker。[并行配置与复测](PARALLEL.md)。进程中止后重启会先消费未确认消息。报告任务按 dispatch ID 复用已有检查点。处理结果、XACK、XDEL 使用同一 Redis 事务。属于至少一次投递，中断节点或短答可能重放。长任务会产生队头阻塞。/health 中的 busy 标记有过期时间，不能代替进程监控。

## 历史单 Worker 基线

Windows、RTX 3060、单 API 进程、单 Worker、Redis 8.12.2（AOF）、回环 HTTP。预热一次后，闭环客户端每个并发槽等待完成再发送下一次请求，50 ms 轮询。固定输入 demo/notes.md 四段文本及同一 FDE 问题，关闭记忆。两组均包含 SQLite 检查点和 BM25；真实模型组使用 Qwen3-4B Q4_K_M、llama.cpp CUDA 单槽，要求返回经审核的非空观点。相同提示可能受模型前缀缓存影响。此为小样本本地测量，不能外推到长 PDF、不同问题或 Docker 环境。

| 模式 | 并发 | 成功/提交 | 完成数/秒 | 提交 P95 ms | 排队 P95 ms | 端到端 P95 ms |
|---|---:|---:|---:|---:|---:|---:|
| 原文 | 1 |60/60|14.752|4.13|1.00|71.59|
| 原文 | 4 |60/60|17.435|6.52|152.53|532.24|
| 原文 | 16 |60/60|18.138|28.54|1025.95|1118.97|
| 原文 | 32 |60/60|19.856|73.52|1500.28|1601.64|
| Qwen3 | 1 |12/12|0.654|8.09|6.32|1591.71|
| Qwen3 | 4 |12/12|0.674|12.16|4464.74|5968.39|
| Qwen3 | 8 |12/12|0.669|12.07|10479.84|12058.35|

P95 按最近秩计算，12 条样本时即最大值。分位数不能相加。原始汇总含 P50、P95、P99、处理耗时及错误列表：[原文](bench-bm25.json) · [Qwen3](bench-qwen.json)。

在独立测试库中复现（会创建文献和报告）：

    python -m pip install -r requirements-service.txt
    python smoke_service.py
    python check_queue.py
    python loadtest.py --count 60 --concurrency 1 4 16 32 --output bench.json
    python loadtest.py --live --count 12 --concurrency 1 4 8 --output live.json

check_queue.py 需设置 PAPERMIND_REDIS，使用随机测试 Stream。覆盖 12 路重复提交、冲突、队满、检查点落盘后 ACK 前进程退出和恢复。使用 Compose 时可在 api 容器内执行。
