"""HTTP entry point for the course assistant."""
import os

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from course_agent.core.agent import run_agent
from course_agent.core.llm_client import LLMClient, LLMError
from course_agent.core.config import configure_logging, load_dotenv
from course_agent.core.telemetry import measure

load_dotenv()
configure_logging()

api_key = os.getenv("LLM_API_KEY", "")
if not api_key or api_key == "replace-me":
    raise RuntimeError("请先在 .env 中配置 LLM_API_KEY")

client = LLMClient(
    api_key=api_key,
    base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
    model=os.getenv("LLM_MODEL", "deepseek-flash"),
    timeout=int(os.getenv("LLM_TIMEOUT_SECONDS", "45")),
)
max_steps = int(os.getenv("AGENT_MAX_STEPS", "5"))
retries = int(os.getenv("AGENT_RETRIES", "1"))

app = FastAPI(title="课程资料问答 Agent")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
def home():
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <title>课程资料问答</title><body style="max-width:760px;margin:40px auto;font-family:system-ui">
    <h1>课程资料问答</h1><form id="form"><textarea id="question" required rows="4" style="width:100%"
    placeholder="根据课程资料，投影运算有什么作用？"></textarea><button>提问</button></form>
    <pre id="result" style="white-space:pre-wrap"></pre><script>
    document.getElementById('form').onsubmit=async e=>{e.preventDefault();const out=document.getElementById('result');
    out.textContent='处理中…';try{const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({question:document.getElementById('question').value})});const d=await r.json();
    out.textContent=r.ok?d.answer+'\\n\\n运行指标\\n'+JSON.stringify(d.metrics,null,2):JSON.stringify(d);}
    catch(e){out.textContent=String(e)}};</script></body></html>"""


@app.post("/ask")
def ask(request: AskRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="问题不能为空")
    try:
        with measure() as metrics:
            answer = run_agent(question, client, max_steps=max_steps, retries=retries)
    except LLMError as exc:
        raise HTTPException(status_code=502, detail="模型服务调用失败，请检查服务配置或稍后重试") from exc
    return {"answer": answer, "metrics": metrics.report()}
