# 540 条问法的评估说明

## 数据与范围

本题库包含 90 张自建知识卡，覆盖 SQL、Python、大模型、RAG、Agent 和工程基础，每类 15 张。每张卡对应 6 种问法，共 540 条。问法共享知识点，不能视为 540 个相互独立的知识点，也不能代表真实用户流量。

知识卡保存在 `cards.txt`，每行依次为问题、另一种问法、参考答案、关键词组。关键词组用分号分隔，组内可用 `~` 表示同义选项。 `paraphrases.txt` 按主题和知识卡顺序保存另外四种问法。每道题对应一个标注来源。

评估使用独立的 `benchmark.db`，不会改写项目的 `demo.db` 或原有资料。题库知识卡本身就是检索文档，适合验证流程和比较检索方法。要衡量真实使用效果，还需要来自实际课程资料的独立问题集和人工标注。

## 本地检索评估

在项目根目录的 PowerShell 运行

```powershell
.\work\embedding_lab\.venv\Scripts\python.exe benchmark.py retrieval
```

脚本会在需要时重建索引，使用本项目的 BGE 模型和余弦相似度，并与字符二元组 BM25 基线比较。离线运行不调用模型 API。向量检索采用批量编码以减少等待，抽样与项目的逐题检索结果核对。

输出文件

- `report.md` 按主题汇总检索指标。
- `retrieval_results.csv` 可用 Excel 打开，包含逐题参考答案、直接提取的答案、检索排名及命中情况。
- `retrieval_results.jsonl` 保存逐题明细。
- `retrieval_report.json` 保存汇总指标。
- `cases.jsonl` 保存问题、参考答案与标注来源。

Top 1 表示正确来源排在第一位。Recall@3 在每题只有一个正确来源时，表示该来源进入前三位的问题比例。关键词匹配只用于初筛，不能代替人工判断。直接提取的答案来自首位检索片段，尚未经过大模型生成。

## 真实 Agent 问答

以下命令会调用你在 `.env` 中配置的模型服务，可能产生费用。一次问答可能包含多次模型请求。建议先试跑少量题目，检查输出和费用，再继续运行全部题目。

```powershell
.\work\embedding_lab\.venv\Scripts\python.exe benchmark.py live --limit 12 --workers 2
.\work\embedding_lab\.venv\Scripts\python.exe benchmark.py live --workers 2
```

第二条命令会跳过已完成的题目，继续处理剩余题目。也可以再次运行同一条命令续跑。遇到不可重试的模型错误或连续失败时会停止安排新题，已写入的结果会保留。 `--workers` 可设为 1 至 4，较高并发可能触发限流。

结果逐条写入 `live_results.jsonl`，汇总写入 `live_summary.json`。也可单独汇总

```powershell
.\work\embedding_lab\.venv\Scripts\python.exe benchmark.py summary
```

汇总包含完成题数、关键词匹配率、来源提及率、工具成功率、模型请求次数、已返回的 Token 用量、平均耗时和 P95 耗时。关键词和来源提及均为自动代理指标，需抽样人工复核。重试产生的请求也会计入用量统计。用量缺失时不能把零当作实际消耗。

运行下面的命令可以根据已保存的回答生成中文复核报告和待检查表格。该命令不调用模型。

~~~powershell
.\work\embedding_lab\.venv\Scripts\python.exe benchmark.py audit
~~~

查看 `live_report.md` 和 `live_review_queue.csv`。表格包含未完成、关键词未匹配、未提及标注来源或未调用工具的题目。其余题目也建议抽样人工检查。

如需估算人民币费用，在 `.env` 中填写服务商当前单价 `PRICE_INPUT_CNY_PER_M`、`PRICE_CACHED_CNY_PER_M`、`PRICE_OUTPUT_CNY_PER_M`，单位为每百万 Token 的人民币价格。未提供完整单价或用量时，估算费用为空，以服务商账单为准。

如果要用其他模型或修改题库，请先备份并移走旧的 `live_results.jsonl`，避免混合不同实验。已保存的模型回答与指标可能含有课程内容，分享前请自行检查。

## 测试

```powershell
.\work\embedding_lab\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

测试覆盖题库数量、关键词匹配、BM25 以及模拟模型响应下的续跑和指标记录。模拟测试不会调用外部模型服务。
