"""API 계층 (6.4절).

/chat은 응답을 직접 만드는 무거운 함수가 아니다. 스레드와 런을 식별하고
실제 처리를 실행 계층으로 넘기는 **계약 계층**이다. 요청을 받은 자리에서
끝까지 실행하면 장시간 작업이 연결과 서버 자원을 계속 점유하고, 한 실행의
오류가 API 서버의 안정성까지 흔든다.

본문 6.4절은 작업 큐와 실행 워커를 분리하는 구조를 제시한다. 여기서는 같은
프로세스의 백그라운드 작업으로 대신한다. 계약(즉시 수락하고 상태를 따로
조회하게 하는 것)은 같으므로, 나중에 큐로 바꿀 때 API는 바뀌지 않는다.

실행:
    uv sync --extra api
    uv run uvicorn assistant.api.server:app --reload
"""

from fastapi import BackgroundTasks, FastAPI, HTTPException
from pydantic import BaseModel

from ..config import settings
from ..persistence import describe_backend, get_checkpointer
from ..security import User
from ..tools import Role
from ..workflows import GovernedAssistant, build_leave_request_graph
from .runs import RunRegistry

app = FastAPI(title="Company Assistant API")

_runs = RunRegistry()
_assistant = GovernedAssistant()


class ChatRequest(BaseModel):
    """본문 6.4절의 요청 계약.

    tenant_id를 요청에 포함하는 이유는, 스레드 접근 권한을 사용자와 테넌트
    양쪽으로 확인해야 하기 때문이다. 사용자 식별자만 보면 다른 회사의 같은
    아이디가 남의 대화를 열 수 있다.
    """

    user_id: str
    tenant_id: str
    message: str
    thread_id: str | None = None
    stream: bool = True
    role: Role = Role.EMPLOYEE
    department: str = "개발팀"


def _execute(run_id: str, req: ChatRequest, thread_id: str) -> None:
    """실행 계층. 권한·정책·가드레일·감사가 모두 걸린 경로로 처리한다."""
    _runs.update(run_id, status="running")

    user = User(
        user_id=req.user_id,
        name=req.user_id,
        role=req.role,
        department=req.department,
        tenant_id=req.tenant_id,
    )
    try:
        outcome = _assistant.invoke(user, req.message, thread_id=thread_id)
    except Exception as exc:
        # 백그라운드에서 터지면 아무도 모른다. 상태로 남겨야 조회가 가능하다
        _runs.update(
            run_id, status="failed", reason=f"{type(exc).__name__}: {exc}"
        )
        return

    _runs.update(
        run_id,
        status=outcome.status,
        answer=outcome.answer,
        reason=outcome.reason,
        tool_calls=outcome.tool_calls,
        trace_id=outcome.record.trace_id,
        cost_usd=outcome.record.estimated_cost_usd,
        latency_ms=outcome.record.total_latency_ms,
    )


@app.post("/chat")
async def chat(req: ChatRequest, background: BackgroundTasks) -> dict:
    """요청을 수락하고 런을 만든다. 실행은 기다리지 않는다."""
    thread_id = req.thread_id or _runs.next_thread_id()
    run = _runs.create(thread_id, req.user_id, req.tenant_id, req.message)

    background.add_task(_execute, run.run_id, req, thread_id)

    return {
        "thread_id": thread_id,
        "run_id": run.run_id,
        "status": run.status,
        "stream": req.stream,
    }


@app.get("/runs/{run_id}")
async def get_run(run_id: str) -> dict:
    """런의 진행 상태와 결과를 조회한다.

    /chat이 즉시 응답하므로 이 엔드포인트가 없으면 결과를 받을 길이 없다.
    """
    run = _runs.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"런을 찾을 수 없습니다: {run_id}")

    return {
        "run_id": run.run_id,
        "thread_id": run.thread_id,
        "status": run.status,
        "answer": run.answer,
        "reason": run.reason,
        "tool_calls": run.tool_calls,
        "trace_id": run.trace_id,
        "cost_usd": run.cost_usd,
        "latency_ms": run.latency_ms,
        "created_at": run.created_at,
        "finished_at": run.finished_at,
    }


@app.get("/threads/{thread_id}")
async def get_thread(thread_id: str, user_id: str, tenant_id: str) -> dict:
    """대화 이력을 체크포인터에서 읽는다.

    user_id와 tenant_id를 필수로 받는 이유는 스레드 소유자를 확인해야 하기
    때문이다. thread_id만으로 조회를 허용하면 식별자를 아는 누구나 남의
    대화를 열 수 있다.
    """
    runs = _runs.list_for_thread(thread_id)
    if runs and any(r.user_id != user_id or r.tenant_id != tenant_id for r in runs):
        raise HTTPException(status_code=403, detail="스레드 접근 권한이 없습니다")

    state = get_checkpointer().get({"configurable": {"thread_id": thread_id}})
    messages = (state or {}).get("channel_values", {}).get("messages", [])

    return {
        "thread_id": thread_id,
        "message_count": len(messages),
        "runs": [{"run_id": r.run_id, "status": r.status} for r in runs],
    }


@app.get("/healthz")
async def healthz() -> dict:
    """기동 확인. 무엇에 붙어 있는지 함께 보고한다.

    "영속 설정을 했다고 생각했는데 인메모리로 돌고 있었다"는 사고는
    이 한 줄을 확인하지 않아서 생긴다.
    """
    backend = describe_backend()
    return {
        "status": "ok",
        "model": settings.MODEL_NAME,
        "llm_configured": bool(settings.OPENAI_API_KEY),
        "persistence": {
            "checkpointer": backend.checkpointer,
            "store": backend.store,
            "cache": backend.cache,
        },
        "tracing": _assistant.tracing_backend,
    }


@app.get("/audit")
async def audit_log() -> dict:
    """감사 로그와 무결성 검증 결과.

    운영에서는 담당자만 열 수 있게 막아야 한다. 여기서는 12장 감사 로그가
    실제로 쌓이는 것을 보여 주기 위해 열어 둔다.
    """
    intact, position = _assistant.audit.verify_integrity()
    return {
        "entries": [
            {
                "event_type": e.event_type,
                "actor": e.actor,
                "action": e.action,
                "decision": e.decision,
                "decision_basis": e.decision_basis,
            }
            for e in _assistant.audit.entries
        ],
        "integrity_ok": intact,
        "broken_at": position,
    }