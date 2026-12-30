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
python -m scripts.import_docs
```

随后建立向量索引。请在当前虚拟环境安装 sentence-transformers，并将 BAAI/bge-small-zh-v1.5 模型缓存到 work/embedding_lab/.cache/hub。首次下载需要网络。可运行 `python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='BAAI/bge-small-zh-v1.5', cache_dir='work/embedding_lab/.cache/hub')"` 下载模型。

```powershell
python -m scripts.build_embeddings
python main.py "根据课程资料，投影运算有什么作用？"
```

每次新增、修改或删除资料文件后，先运行 `python -m scripts.import_docs`，再运行 `build_embeddings.py`。导入会清空旧向量并重建 `documents` 内容，保留订单表。`search_docs` 使用问题向量与资料向量的余弦相似度排序，返回原文和来源。

不调用 DeepSeek 也可以单独查看检索结果。

```powershell
python -c "from course_agent.knowledge.tools import search_docs; print(search_docs('投影运算'))"
```

`embeddings.py` 使用本地缓存加载模型，首次运行需要已有完整缓存。当前检索按相似度返回前四段，相关性仍需人工核对。向量模型会占用本机内存，首次启动需要加载权重。

```powershell
python main.py "根据课程资料，投影运算有什么作用？"
```

`import_docs.py` 负责导入，`database.py` 负责 SQL 查询，`tools.py` 把查询结果交回 Agent。

## SQLite 订单查询练习

先创建本地示例数据库。重复执行会保留已有订单编号对应的记录。

```powershell
python -m scripts.init_db
```

不调用模型即可直接检查工具结果。

```powershell
python -c "from course_agent.knowledge.tools import run_tool; print(run_tool('get_paid_sales', {'month': '2026-11'}))"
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
python -m scripts.init_db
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

在当前虚拟环境中安装网页依赖和向量依赖。`serve.py` 启动 FastAPI 服务。

```powershell
python -m scripts.evaluate
python serve.py
```

第一条运行本地检索评估，报告保存在 `work/evaluation/report.json`。第二条启动网页，打开 `http://127.0.0.1:8000`，也可在 `/docs` 查看接口。`POST /ask` 接收包含 `question` 的 JSON，返回答案和运行指标。前台运行时按 Ctrl+C 结束服务。

`eval_cases.json` 保存标注的问题、来源和片段。检索报告统计 Top 1 命中和 Recall@3。当前每题标注一个片段。真实模型评估需要使用下面的命令，可能产生 API 费用。

```powershell
python -m scripts.evaluate --live --limit 3
```

真实评估的关键词匹配和来源提及仅用于初筛，仍需人工核对答案。运行日志位于 `logs/agent.log`。每次任务记录耗时、工具成功率、模型请求次数和服务返回的 Token 用量。没有用量数据时应查看 `responses_with_usage`，不能把零当作实际消耗。

如需估算费用，可在 `.env` 中设置 `PRICE_INPUT_CNY_PER_M`、`PRICE_CACHED_CNY_PER_M`、`PRICE_OUTPUT_CNY_PER_M`，分别填写服务商每百万 Token 的当前人民币单价。未设置完整单价或缺少用量时，费用显示为 `null`。

## 扩展评估

新增独立题库，覆盖 90 个知识点、540 种问法。运行下面的命令进行本地检索评估

~~~powershell
python -m scripts.benchmark retrieval
~~~

当前向量检索 Top 1 为 368/540，Recall@3 为 461/540。BM25 对应 375/540 和 450/540。题库由自建知识卡和关联问法组成，问法之间存在相关性。检索评估未调用大模型。

逐题结果、可用 Excel 打开的表格、评估说明和真实模型问答命令见 [扩展评估说明](work/benchmark/README.md)。真实模型评估可能产生 API 费用，支持断点续跑。

## 代码分工

```text
main.py                    命令行入口
serve.py                   网页服务入口
course_agent/core/         Agent 循环、模型调用、配置和运行指标
course_agent/knowledge/    SQLite、向量检索和工具注册
course_agent/web/          FastAPI 接口和问答页面
scripts/                   数据导入、索引构建和评估命令
tests/                     自动化测试
data/                      示例资料
work/benchmark/            评估题库和结果
```

安装依赖可执行 `python -m pip install -r requirements.txt`。运行测试使用 `python -m unittest discover -s tests`。
