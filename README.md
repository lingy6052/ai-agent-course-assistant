# 资料问答 Agent

一个命令行 ReAct 风格 Agent。模型可以选择调用本地资料检索工具，也可以直接回答。程序记录工具调用和错误。

## 功能

- OpenAI Chat Completions 兼容接口，通过 HTTP 标准库调用模型
- 本地中文 Embedding 模型与 SQLite 文档向量检索
- 工具调用循环、参数校验、有限重试及最大轮数限制
- 每轮运行写入 `logs/agent.log`
- 使用 SQLite 保存向量和原文，便于理解核心链路

## 运行

需要 Python 3.10 或更新版本，以及一个支持工具调用的 OpenAI 兼容模型服务。

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
Copy-Item .env.example .env
```

编辑 `.env`，填写服务地址、模型名和密钥。然后运行：

```powershell
python main.py "ReAct 的两个核心动作是什么？"
```

也可以交互提问：

```powershell
python main.py
```

默认资料位于 `data/`。将 `.md` 或 `.txt` 文件放进去后，先导入 SQLite。

```powershell
python import_docs.py
```

随后建立向量索引。当前电脑已在 `work/embedding_lab/.venv` 安装依赖，并缓存中文模型 `BAAI/bge-small-zh-v1.5`。运行向量检索时使用这个环境。

```powershell
.\work\embedding_lab\.venv\Scripts\python.exe build_embeddings.py
.\work\embedding_lab\.venv\Scripts\python.exe main.py "根据课程资料，投影运算有什么作用？"
```

每次新增、修改或删除资料文件后，先运行 `python import_docs.py`，再用上述环境运行 `build_embeddings.py`。导入会清空旧向量并重建 `documents` 内容，保留订单表。`search_docs` 使用问题向量与资料向量的余弦相似度排序，返回原文和来源。

不调用 DeepSeek 也可以单独查看检索结果。

```powershell
.\work\embedding_lab\.venv\Scripts\python.exe -c "from tools import search_docs; print(search_docs('投影运算'))"
```

`embeddings.py` 使用本地缓存加载模型，首次运行需要已有完整缓存。当前检索按相似度返回前四段，相关性仍需人工核对。向量模型会占用本机内存，首次启动需要加载权重。

```powershell
python main.py "根据课程资料，投影运算有什么作用？"
```

`import_docs.py` 负责导入，`database.py` 负责 SQL 查询，`tools.py` 把查询结果交回 Agent。

## SQLite 订单查询练习

先创建本地示例数据库。重复执行会保留已有订单编号对应的记录。

```powershell
python init_db.py
```

不调用模型即可直接检查工具结果。

```powershell
python -c "from tools import run_tool; print(run_tool('get_paid_sales', {'month': '2026-11'}))"
```

示例结果为 `{"month": "2026-11", "paid_orders": 3, "total_yuan": 1050.0}`。配置好模型后，可以通过 Agent 提问。

```powershell
python main.py "2026年11月已支付订单有多少笔，总金额是多少？"
```

`database.py` 执行统计 SQL，`tools.py` 将查询注册为模型可选择的工具。`demo.db` 是本地生成的文件，已加入 Git 忽略列表。

## 运行流程

```text
用户问题 → 模型决定调用 search_docs 或直接回答
         → Python 校验并执行工具 → 工具结果回到模型
         → 模型给出最终答案和来源
```

搜索工具返回资料片段和文件名。Agent 在每个问题内保存消息、轮数和工具调用次数。模型请求的临时错误按 `AGENT_RETRIES` 重试，余额不足等错误立即结束。工具错误会交给模型处理。`AGENT_MAX_STEPS` 限制模型决策轮数。

## 观察 Agent 循环

使用模拟模型查看直接回答、工具调用、重试和停止条件。此命令使用本地示例订单数据库，不调用 DeepSeek。

```powershell
python init_db.py
python work\agent_lab\demo.py
```

`AgentState` 保存本次任务的消息和进度。模型请求完成后，程序根据返回的工具调用执行已注册函数，再将结果加入消息列表。模型返回答案或达到轮数上限时结束。

## 目录

```text
agent.py       Agent 工具调用循环
llm_client.py  HTTP / JSON 模型接口
tools.py       本地搜索工具
main.py        命令行入口
data/          示例资料
logs/          运行日志（自动创建）
```

## 评估与本地网页

当前电脑的向量环境和项目 `.venv` 分别装有向量依赖和网页依赖。`serve.py` 会复用两处已有的网页包。当前两处 Python 均为 3.13。

```powershell
.\work\embedding_lab\.venv\Scripts\python.exe evaluate.py
.\work\embedding_lab\.venv\Scripts\python.exe serve.py
```

第一条运行本地检索评估，报告保存在 `work/evaluation/report.json`。第二条启动网页，打开 `http://127.0.0.1:8000`，也可在 `/docs` 查看接口。`POST /ask` 接收包含 `question` 的 JSON，返回答案和运行指标。前台运行时按 Ctrl+C 结束服务。

`eval_cases.json` 保存标注的问题、来源和片段。检索报告统计 Top 1 命中和 Recall@3。当前每题标注一个片段。真实模型评估需要使用下面的命令，可能产生 API 费用。

```powershell
.\work\embedding_lab\.venv\Scripts\python.exe evaluate.py --live --limit 3
```

真实评估的关键词匹配和来源提及仅用于初筛，仍需人工核对答案。运行日志位于 `logs/agent.log`。每次任务记录耗时、工具成功率、模型请求次数和服务返回的 Token 用量。没有用量数据时应查看 `responses_with_usage`，不能把零当作实际消耗。

如需估算费用，可在 `.env` 中设置 `PRICE_INPUT_CNY_PER_M`、`PRICE_CACHED_CNY_PER_M`、`PRICE_OUTPUT_CNY_PER_M`，分别填写服务商每百万 Token 的当前人民币单价。未设置完整单价或缺少用量时，费用显示为 `null`。

## 扩展评估

新增独立题库，覆盖 90 个知识点、540 种问法。运行下面的命令进行本地检索评估

~~~powershell
.\work\embedding_lab\.venv\Scripts\python.exe benchmark.py retrieval
~~~

当前向量检索 Top 1 为 368/540，Recall@3 为 461/540。BM25 对应 375/540 和 450/540。题库由自建知识卡和关联问法组成，问法之间存在相关性。检索评估未调用大模型。

逐题结果、可用 Excel 打开的表格、评估说明和真实模型问答命令见 [扩展评估说明](work/benchmark/README.md)。真实模型评估可能产生 API 费用，支持断点续跑。

## 后续可做

1. 从真实课程资料中收集独立问题，人工核对来源和答案要点。
2. 分析检索失败样例，在独立测试集上验证改进。
3. 为网页接口补充真实使用场景下的测试。
4. 人工复核回答正确性，并分析真实模型问答的耗时和成本。

## 简历描述（完成评估后填写真实数字）

基于 Python 实现 ReAct 风格资料问答 Agent，使用 OpenAI 兼容 API 与本地文档搜索工具完成多步检索和来源引用；增加工具参数校验、有限重试、循环上限与运行日志，并在自建问题集上评估检索和回答表现。
