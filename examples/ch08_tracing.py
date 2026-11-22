"""
제8장. LangSmith를 통한 추적과 분석
============================================================
이 파일은 책 8장의 샘플 코드를 실행 가능한 형태로 통합한 것입니다.

실행 전 필수:
  uv sync
  examples/.env에 OPENAI API 키 설정
  (선택) LangSmith 계정 만들고 LANGSMITH_API_KEY 설정

LangSmith 환경 변수 (선택):
  LANGSMITH_TRACING=true
  LANGSMITH_API_KEY=lsv2_...
  LANGSMITH_PROJECT=company-assistant-dev

위 세 환경 변수가 설정되어 있지 않아도 이 파일의 모든 섹션이 동작한다.
LangSmith 클라이언트가 필요한 섹션(8.3 feedback, dataset)은 안내 메시지와 함께
스킵된다.

MLflow 대안 (8.1.7): 같은 에이전트를 LangSmith 대신 MLflow로 자동 계측하는
섹션 `8.2-auto-mlflow`를 함께 제공한다. mlflow.langchain.autolog() 한 줄이면
trace가 로컬에 쌓이고, `mlflow ui`로 확인한다. (mlflow는 uv sync로 설치됨)

사용법:
  python ch08_tracing.py <섹션명>
  python ch08_tracing.py all
"""

import os
import sys
import uuid
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Annotated, Optional

warnings.filterwarnings("ignore", message="Core Pydantic V1")

from dotenv import load_dotenv
from typing_extensions import TypedDict

from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain.agents import create_agent

load_dotenv()

model = os.getenv("MODEL_NAME", "gpt-4o-mini")
HAS_LANGSMITH = bool(os.getenv("LANGSMITH_API_KEY"))


# ============================================================
# ch03~ch07 공통 자산 재활용 (복붙 — 8장도 standalone)
# ============================================================
# 8장은 LangSmith 개념을 소개하는 장이지만, 독자가 "앞 장들에서 쌓아온 것 위에
# LangSmith가 덧씌워진다"는 감각을 받도록 ch03~ch07의 핵심 자산을 모두 가져온다.

# --- ch03 데이터 ---
COMPANY_POLICIES = {
    "연차": (
        "연차 규정: 입사 1년 미만은 매월 1일씩 발생(최대 11일), "
        "1년 이상은 15일 부여. 3년 이상 근속 시 2년마다 1일 추가(최대 25일). "
        "연차는 당해 연도 내 사용해야 하며, 미사용 연차는 이월되지 않습니다. "
        "연차 신청은 최소 3일 전에 팀장 승인을 받아야 합니다."
    ),
    "출장": (
        "출장 규정: 국내 출장은 팀장 승인, 해외 출장은 본부장 승인이 필요합니다. "
        "출장비는 실비 정산 원칙이며, 숙박비 상한은 국내 15만원/박, "
        "해외는 지역별 상이합니다. 출장 보고서는 복귀 후 3일 이내 제출해야 합니다."
    ),
    "재택근무": (
        "재택근무 규정: 주 2회까지 재택근무가 가능합니다. "
        "재택근무 시 오전 9시까지 메신저로 업무 시작을 알리고, "
        "오후 6시에 업무 종료 보고를 해야 합니다. "
        "재택근무 신청은 전일 오후 6시까지 시스템에서 완료해야 합니다."
    ),
    "경조사": (
        "경조사 규정: 본인 결혼 5일, 자녀 결혼 1일, "
        "부모/배우자 사망 5일, 형제자매 사망 3일의 경조휴가가 부여됩니다. "
        "경조금은 본인 결혼 10만원, 부모 회갑 5만원, 사망 시 10만원입니다."
    ),
}
LEAVE_BALANCE = {
    "김철수": {"총_연차": 15, "사용": 7, "잔여": 8},
    "이영희": {"총_연차": 17, "사용": 12, "잔여": 5},
    "박민수": {"총_연차": 15, "사용": 3, "잔여": 12},
    "정수진": {"총_연차": 20, "사용": 15, "잔여": 5},
}
MEETING_SCHEDULE = {
    "김철수": [
        {"시간": "10:00-11:00", "제목": "주간 스프린트 회의", "장소": "회의실 A"},
        {"시간": "14:00-15:00", "제목": "신규 프로젝트 킥오프", "장소": "대회의실"},
    ],
    "이영희": [
        {"시간": "09:30-10:00", "제목": "1:1 미팅 (팀장)", "장소": "회의실 B"},
        {"시간": "11:00-12:00", "제목": "디자인 리뷰", "장소": "회의실 C"},
        {"시간": "16:00-17:00", "제목": "고객사 미팅", "장소": "외부 (강남)"},
    ],
    "박민수": [
        {"시간": "13:00-14:00", "제목": "기술 세미나", "장소": "대회의실"},
    ],
    "정수진": [],
}


# --- ch03 도구 3개 (ch04~ch07에서 계속 이어받음) ---
@tool
def check_leave_balance(employee_name: str) -> str:
    """직원의 연차 잔여일을 조회합니다.

    특정 직원의 남은 연차가 며칠인지 확인할 때 사용합니다.
    employee_name에는 직원 이름을 입력합니다.
    예: '김철수', '이영희'
    """
    if employee_name in LEAVE_BALANCE:
        info = LEAVE_BALANCE[employee_name]
        return f"{employee_name}님의 연차 현황: 총 {info['총_연차']}일 중 {info['사용']}일 사용, 잔여 {info['잔여']}일"
    return f"'{employee_name}'님의 연차 정보를 찾을 수 없습니다."


@tool
def search_company_policy(keyword: str) -> str:
    """사내 규정을 키워드로 검색합니다.

    연차, 출장, 재택근무, 경조사 등 사내 규정이 궁금할 때 사용합니다.
    keyword에는 검색하고 싶은 규정의 핵심 키워드를 입력합니다.
    예: '연차', '출장', '재택근무', '경조사'
    """
    if keyword in COMPANY_POLICIES:
        return COMPANY_POLICIES[keyword]

    results = []
    for key, value in COMPANY_POLICIES.items():
        if keyword in key or keyword in value:
            results.append(value)

    if results:
        return "\n\n".join(results)

    available = ", ".join(COMPANY_POLICIES.keys())
    return f"'{keyword}'에 해당하는 규정을 찾지 못했습니다. 검색 가능한 키워드: {available}"


@tool
def get_meeting_schedule(employee_name: str) -> str:
    """직원의 오늘 회의 일정을 조회합니다.

    특정 직원의 오늘 예정된 회의가 무엇인지 확인할 때 사용합니다.
    employee_name에는 직원 이름을 입력합니다.
    예: '김철수', '이영희'
    """
    if employee_name not in MEETING_SCHEDULE:
        return f"'{employee_name}'님의 일정 정보를 찾을 수 없습니다."
    meetings = MEETING_SCHEDULE[employee_name]
    return "\n".join(f"  - {m['시간']} | {m['제목']} | {m['장소']}" for m in meetings)


# --- ch05 사이드 이펙트 어휘 (8.3 feedback 태깅에 재활용) ---
class ToolEffect(str, Enum):
    READ = "read"
    WRITE = "write"
    IRREVERSIBLE = "irreversible"


TOOL_EFFECTS: dict[str, ToolEffect] = {
    "check_leave_balance":   ToolEffect.READ,
    "search_company_policy": ToolEffect.READ,
    "get_meeting_schedule":  ToolEffect.READ,
}


# --- ch06 메모리 자산 (8.2 thread trace에서 "동일 thread의 누적 대화" 맥락) ---
@dataclass
class MemoryRecord:
    """ch06 6.1과 동일. 8장에서는 LangSmith metadata로 올라갈 수 있다."""
    memory_type: str
    scope: str
    content: str
    evidence_count: int
    confidence: float
    created_at: str


# --- ch07 통합 관측 스키마 (복붙 — 7장 편집 시 이 블록도 함께 업데이트) ---
# 7장에서 수작업으로 만든 스키마를 8장에서는 LangSmith가 자동으로 채운다.
# 복붙을 선택한 이유: ch03~06이 모두 standalone + 복붙 규칙이고, 8장은 LangSmith
# 개념을 설명하는 장이라 7장 파일에 대한 의존을 피하는 게 독립 실행성에 유리.

@dataclass
class ObservabilityRecord:
    """7장 7.5 통합 관측 스키마. LangSmith가 대부분을 자동 채움."""
    trace_id: str
    run_id: str
    thread_id: str
    request_id: str
    user_id: str
    tenant_id: str = "techstart"

    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    model_name: str = "gpt-4o-mini"

    started_at: Optional[datetime] = None
    ended_at: Optional[datetime] = None
    first_token_ms: Optional[int] = None
    total_latency_ms: int = 0
    step_latencies: dict = field(default_factory=dict)

    tool_calls: list = field(default_factory=list)
    tool_success_count: int = 0
    tool_failure_count: int = 0

    error_category: Optional[str] = None
    error_message: Optional[str] = None
    is_silent_failure: bool = False


class ErrorCategory(str, Enum):
    """7장 7.4 에러 범주 6가지."""
    ROUTING            = "routing_error"
    TOOL_SELECTION     = "tool_selection_error"
    TOOL_EXECUTION     = "tool_execution_error"
    MEMORY_MISS        = "memory_miss"
    SILENT_DEGRADATION = "silent_degradation"
    INFRA_FAILURE      = "infra_failure"


def is_silent_failure(run_record: dict) -> bool:
    """7장 7.4 silent failure 탐지 — 응답은 정상인데 실제로는 실패."""
    user_input = run_record.get("user_input", "")
    final_answer = run_record.get("final_answer", "")
    tool_calls = run_record.get("tool_calls", [])

    if any(k in user_input for k in ["확인", "조회", "며칠", "얼마", "언제", "누구"]) and not tool_calls:
        return True
    fallback_phrases = ["죄송합니다", "알 수 없습니다", "확인할 수 없습니다", "다시 한 번"]
    if any(p in final_answer for p in fallback_phrases):
        return True
    return False


# ============================================================
# 8.2 — 자동 계측: 환경 변수만으로 trace 수집
# ============================================================

def section_8_2_auto_trace():
    """LangSmith 자동 계측 데모.

    LANGSMITH_TRACING=true 환경 변수가 설정되어 있으면 자동으로 trace가 수집된다.
    코드 수정은 한 줄도 필요 없다.
    """
    print("=" * 60)
    print("[8.2] LangSmith 자동 계측")
    print("=" * 60)

    # trace 수집 여부는 API 키 유무가 아니라 LANGSMITH_TRACING 플래그로 결정된다.
    tracing_on = os.getenv("LANGSMITH_TRACING", "").lower() == "true"
    if HAS_LANGSMITH and tracing_on:
        print(f"[LangSmith] 활성화 (프로젝트: {os.getenv('LANGSMITH_PROJECT', 'default')})")
        print("   실행 후 https://smith.langchain.com 에서 trace를 확인하세요.\n")
    elif HAS_LANGSMITH:
        print("[LangSmith] API 키는 있으나 LANGSMITH_TRACING=false → trace 미수집")
        print("   에이전트는 정상 동작합니다.\n")
    else:
        print("[LangSmith] 환경 변수가 없습니다. 에이전트는 정상 동작하지만")
        print("   trace는 LangSmith에 기록되지 않습니다.\n")

    llm = ChatOpenAI(model=model, temperature=0)
    agent = create_agent(
        model=llm,
        tools=[check_leave_balance, search_company_policy],
        system_prompt="당신은 사내 비서입니다. 도구를 사용하여 정확한 정보를 확인하세요.",
    )

    result = agent.invoke({
        "messages": [HumanMessage(content="박민수 연차 며칠 남았어? 신청 규정도 알려줘.")]
    })
    print(f"[응답] {result['messages'][-1].content}")


# ============================================================
# 8.2 — 같은 에이전트를 MLflow로 자동 계측 (LangSmith 대안)
# ============================================================
# 핵심: 비즈니스 로직(create_agent + 도구)은 그대로 두고, 관측 레이어만 교체한다.
#   LangSmith → 환경 변수 LANGSMITH_TRACING=true
#   MLflow    → mlflow.langchain.autolog() 한 줄
# self-host 무료 + 벤더 독립이 필요하면 MLflow, LangChain 생태계 즉시 통합이면 LangSmith.

def section_8_2_auto_trace_mlflow():
    """MLflow 자동 계측 데모 — LangSmith와 동일 에이전트, 관측 도구만 MLflow로 교체.

    mlflow.langchain.autolog() 한 줄이면 LangGraph 그래프 실행이 trace로 잡히고
    토큰/비용까지 자동 집계된다. trace는 로컬 ./mlruns(또는 tracking URI)에 쌓인다.
    """
    print("=" * 60)
    print("[8.2] MLflow 자동 계측 (LangSmith 대안)")
    print("=" * 60)

    try:
        import mlflow
    except ImportError:
        print("[경고] mlflow 패키지가 없습니다. uv add mlflow")
        return

    # 관측 레이어: 이 한 줄이 LangSmith 환경 변수 3줄에 대응한다.
    mlflow.langchain.autolog()
    mlflow.set_experiment("company-assistant-dev")  # 로컬 ./mlruns에 기록
    print("[MLflow] autolog 활성화 (experiment: company-assistant-dev)")
    print("   실행 후 `mlflow ui`로 http://localhost:5000 에서 trace를 확인하세요.\n")

    # 비즈니스 로직은 위 LangSmith 데모와 100% 동일 — 손대지 않는다.
    llm = ChatOpenAI(model=model, temperature=0)
    agent = create_agent(
        model=llm,
        tools=[check_leave_balance, search_company_policy],
        system_prompt="당신은 사내 비서입니다. 도구를 사용하여 정확한 정보를 확인하세요.",
    )

    result = agent.invoke({
        "messages": [HumanMessage(content="박민수 연차 며칠 남았어? 신청 규정도 알려줘.")]
    })
    print(f"[응답] {result['messages'][-1].content}")
    print("\n-> 같은 에이전트, 같은 호출. 관측 도구만 LangSmith → MLflow로 바뀌었다.")


# ============================================================
# 8.2 — @traceable로 커스텀 함수 계측
# ============================================================

def section_8_2_traceable():
    """@traceable 데코레이터로 에이전트 진입점에 버전 메타데이터를 주입하는 데모.

    5장에서 만든 RBAC 검증, 7장의 ObservabilityRecord 생성 등 '에이전트 바깥' 코드가
    LangSmith trace에 포함되도록 @traceable로 계측한다.
    """
    print("=" * 60)
    print("[8.2] @traceable 커스텀 계측")
    print("=" * 60)

    try:
        from langsmith import traceable
    except ImportError:
        print("[경고] langsmith 패키지가 없습니다. uv sync")
        return

    # ch05의 RBAC 패턴은 그대로 참조만 한다 (재구현하지 않음)
    # 실무에서는 from assistant.security.rbac import authorize_user 같은 형태
    @traceable(run_type="chain", name="authorize_user")
    def authorize_user(user_id: str, tool_name: str) -> bool:
        """ch05.4의 RBAC 검증 로직을 @traceable로 감싼 것. 본문에서는 import해서 사용."""
        # 여기서는 데모를 위해 간소화. ch05의 ToolPermissionFilter를 쓰는 게 원칙이다.
        return True

    @traceable(
        run_type="chain",
        name="handle_assistant_request",
        metadata={                                        # (1) 버전 정보 주입
            "assistant_version": "v1.2.0",
            "prompt_version": "prompt-1",
            "graph_version": "graph-8.2",
            "environment": "dev",
        },
    )
    def handle_request(user_id: str, message: str) -> str:
        """사내 비서 요청 진입점 — 모든 trace에 버전 정보가 남는다."""
        # ch05의 권한 검증 — trace에 중첩 run으로 기록됨
        if not authorize_user(user_id, "check_leave_balance"):
            return "권한이 없습니다."

        # ch03에서 만든 에이전트를 그대로 재사용
        llm = ChatOpenAI(model=model, temperature=0)
        agent = create_agent(
            model=llm,
            tools=[check_leave_balance, search_company_policy],
            system_prompt="당신은 사내 비서입니다.",
        )
        result = agent.invoke({"messages": [HumanMessage(content=message)]})
        return result["messages"][-1].content

    response = handle_request("EMP001", "박민수 연차 며칠 남았어?")
    print(f"[응답] {response}")

    if HAS_LANGSMITH:
        print("\n[LangSmith UI에서 다음 trace 트리가 보입니다]")
        print("   [root] handle_assistant_request (버전 메타데이터 포함)")
        print("     ├─ authorize_user (ch05 RBAC, @traceable)")
        print("     ├─ model → ChatOpenAI")
        print("     ├─ tools → check_leave_balance")
        print("     └─ model → ChatOpenAI (final)")


# ============================================================
# 8.2 — thread_id로 멀티턴 대화 묶기
# ============================================================

def section_8_2_thread():
    """thread_id와 metadata로 멀티턴 대화를 하나로 묶는 데모."""
    print("=" * 60)
    print("[8.2] thread_id 기반 멀티턴 대화")
    print("=" * 60)

    llm = ChatOpenAI(model=model, temperature=0)
    agent = create_agent(
        model=llm,
        tools=[check_leave_balance, search_company_policy],
        system_prompt="당신은 사내 비서입니다. 이전 대화 맥락을 활용하세요.",
    )

    config = {
        "configurable": {"thread_id": "park-manager-conv-3"},
        "metadata": {
            "user_id": "EMP001",
            "tenant_id": "techstart",
            "request_id": f"req-{uuid.uuid4().hex[:12]}",
        },
        "tags": ["vip-account", "prompt-ab-B"],
    }

    # 첫 번째 요청
    r1 = agent.invoke(
        {"messages": [HumanMessage(content="박민수 연차 며칠 남았어?")]},
        config=config,
    )
    print(f"[1차] {r1['messages'][-1].content}\n")

    # 같은 thread로 후속 요청
    config["metadata"]["request_id"] = f"req-{uuid.uuid4().hex[:12]}"
    r2 = agent.invoke(
        {"messages": [HumanMessage(content="그럼 신청 규정 알려줘")]},
        config=config,
    )
    print(f"[2차] {r2['messages'][-1].content}")

    if HAS_LANGSMITH:
        print("\n[LangSmith Threads 탭에서 park-manager-conv-3로 두 trace가 묶인 것을 확인]")


# ============================================================
# 8.3 — 피드백 API: 에러 범주와 silent failure를 trace에 얹기
# ============================================================

def section_8_3_feedback():
    """ErrorCategory와 silent failure를 LangSmith feedback으로 기록하는 데모."""
    print("=" * 60)
    print("[8.3] 에러 범주와 silent failure 기록")
    print("=" * 60)

    # (1) silent failure 탐지 로직 데모 — LangSmith 없이도 결정론적으로 동작한다.
    #     합성 run_record로 "탐지가 어떻게 동작하는가"만 보여준다 (feedback 전송 아님).
    fake_runs = [
        {
            "run_id": "run-aaaa (합성)",
            "user_input": "박민수 연차 며칠 남았어?",
            "final_answer": "죄송합니다. 확인할 수 없습니다.",
            "tool_calls": [],
        },
        {
            "run_id": "run-bbbb (합성)",
            "user_input": "김철수 오늘 회의 일정 알려줘",
            "final_answer": "김철수님의 오늘 회의는 10시 주간회의입니다.",
            "tool_calls": [{"name": "get_meeting_schedule"}],
        },
    ]
    print("[탐지 로직] 합성 run으로 silent failure 판정만 시연")
    for run in fake_runs:
        silent = is_silent_failure(run)
        print(f"  [{run['run_id']}] silent_failure={silent}  ({run['user_input']})")
        if silent:
            print(f"    → 분류: {ErrorCategory.SILENT_DEGRADATION.value}")

    # (2) LangSmith 연동 시: 실제 에이전트를 돌려 '진짜 run'에 feedback을 붙인다.
    #     합성 run_id는 UUID가 아니라 거부되므로, collect_runs로 실제 run_id를 수집한다.
    if not HAS_LANGSMITH:
        print("\n[안내] LangSmith 키가 없어 탐지 로직만 시연합니다.")
        print("   키를 설정하면 실제 run에 is_silent_failure feedback이 전송됩니다.")
        return

    from langsmith import Client
    from langchain_core.tracers.context import collect_runs

    client = Client()
    # 도구로 답할 수 없는 질의 → 에이전트가 추측 대신 fallback → silent degradation
    llm = ChatOpenAI(model=model, temperature=0)
    agent = create_agent(
        model=llm,
        tools=[check_leave_balance, search_company_policy],
        system_prompt=(
            "당신은 사내 비서입니다. 도구로 확인할 수 없는 정보는 추측하지 말고 "
            "'확인할 수 없습니다'라고만 답하세요."
        ),
    )
    query = "박민수 지난 분기 인사 평가 등급 확인해줘"
    with collect_runs() as cb:
        result = agent.invoke({"messages": [HumanMessage(content=query)]})

    answer = result["messages"][-1].content
    # (3) 에이전트 실행의 루트 run(LangGraph 그래프 trace)을 고른다.
    #     collect_runs는 하위 ChatOpenAI run도 함께 수집하므로 이름으로 루트를 집는다.
    root_run = next((r for r in cb.traced_runs if r.name == "LangGraph"), cb.traced_runs[-1])
    run_id = str(root_run.id)
    tool_calls = [
        tc for m in result["messages"] for tc in (getattr(m, "tool_calls", None) or [])
    ]
    real_run = {"user_input": query, "final_answer": answer, "tool_calls": tool_calls}
    silent = is_silent_failure(real_run)

    print(f"\n[실제 run] {run_id}")
    print(f"  input: {query}")
    print(f"  answer: {answer[:50]}")
    print(f"  tool_calls: {[tc.get('name') for tc in tool_calls]}  → silent_failure={silent}")

    score = 1 if silent else 0
    comment = "Tool 호출 없음/fallback 문구 감지" if silent else "정상 응답"
    client.create_feedback(                                  # (4) 진짜 run에 feedback 부착
        run_id=run_id, key="is_silent_failure", score=score, comment=comment,
    )
    print(f"  → LangSmith feedback 전송 완료 (key=is_silent_failure, score={score})")
    print("    LangSmith UI에서 이 trace를 열면 Feedback 패널에 배지가 표시됩니다.")


# ============================================================
# 8.3 — 데이터셋 저장: trace를 테스트 케이스로 전환
# ============================================================

def section_8_3_dataset():
    """실제 trace를 LangSmith 데이터셋 예제로 전환하는 데모."""
    print("=" * 60)
    print("[8.3] 데이터셋 저장")
    print("=" * 60)

    if not HAS_LANGSMITH:
        print("[안내] LangSmith 계정이 없어 데이터셋 생성은 스킵합니다.")
        print("   로컬 JSON으로만 테스트 케이스를 보여드립니다.\n")
        import json
        example = {
            "inputs": {"question": "박민수 연차 며칠 남았어?"},
            "outputs": {"answer": "박민수님의 연차 현황: 총 15일 중 3일 사용, 잔여 12일"},
            "metadata": {"source": "prod-trace", "user_id": "EMP001"},
        }
        print(json.dumps(example, ensure_ascii=False, indent=2))
        return

    try:
        from langsmith import Client
    except ImportError:
        print("[경고] langsmith 패키지가 없습니다.")
        return

    client = Client()
    dataset_name = "leave-request-prod-failures"

    # 데이터셋 생성 (이미 있으면 무시)
    try:
        dataset = client.create_dataset(
            dataset_name=dataset_name,
            description="연차 요청 관련 테스트 케이스 — ch08 샘플",
        )
        print(f"[데이터셋 생성] {dataset_name}")
    except Exception as e:
        # 이미 존재하는 경우
        datasets = list(client.list_datasets(dataset_name=dataset_name))
        if datasets:
            dataset = datasets[0]
            print(f"[안내] 기존 데이터셋 재사용: {dataset_name}")
        else:
            print(f"[경고] 데이터셋 생성 실패: {e}")
            return

    # 예제 추가
    try:
        client.create_example(
            inputs={"question": "박민수 연차 며칠 남았어?"},
            outputs={"answer": "박민수님의 연차 현황: 총 15일 중 3일 사용, 잔여 12일"},
            dataset_id=dataset.id,
            metadata={"source": "ch08-sample", "user_id": "EMP001"},
        )
        print("[예제 추가 완료] 이 데이터셋은 9장 회귀 테스트에서 재사용된다.")
    except Exception as e:
        print(f"[경고] 예제 추가 실패: {e}")


# ============================================================
# 8.4 — 멀티에이전트 trace: 서브그래프 자동 중첩
# ============================================================

def section_8_4_multi_agent():
    """ch06에서 만든 멀티에이전트 그래프가 LangSmith에서 어떻게 보이는지 데모.

    ch06_memory.py의 Supervisor + Specialist 패턴을 그대로 재사용하고,
    라우팅 판단만 @traceable로 계측한다. 나머지 StateGraph는 자동 계측된다.
    """
    print("=" * 60)
    print("[8.4] 멀티에이전트 trace (ch06 패턴 재사용)")
    print("=" * 60)

    try:
        from langsmith import traceable
    except ImportError:
        print("[경고] langsmith 패키지가 없습니다.")
        return

    # --- ch06.2의 MultiAgentState를 그대로 재사용 ---
    class MultiAgentState(TypedDict):
        messages: Annotated[list, add_messages]
        user_request: str
        tasks: dict
        results: dict
        final_answer: str

    # --- ch06.2의 split_tasks 로직을 @traceable로 감쌈 ---
    @traceable(run_type="chain", name="supervisor_route")
    def split_tasks(user_request: str) -> dict:
        """Supervisor 라우팅 판단. ch06과 동일하지만 계측이 붙었다."""
        tasks = {}
        if any(k in user_request for k in ["일정", "회의실", "참석자", "캘린더", "회의"]):
            tasks["calendar"] = {"goal": "일정 후보 및 회의실 추천"}
        if any(k in user_request for k in ["출장", "규정", "예산", "승인", "연차", "정책"]):
            tasks["policy"] = {"goal": "규정/예산 적합성 검토"}
        if any(k in user_request for k in ["메일", "초안", "공지", "알림"]):
            tasks["communication"] = {"goal": "안내 메시지 작성"}
        return tasks or {"general": {"goal": "일반 질의 응답"}}

    # --- ch06.2의 specialist 함수들을 그대로 재사용 + tool-like는 @traceable 필요 ---
    @traceable(run_type="chain", name="calendar_specialist")
    def calendar_specialist(task, memory_summary=""):
        return {
            "candidate_slots": ["화 14:00", "수 10:00"],
            "recommended_rooms": ["회의실 A", "대회의실"],
        }

    @traceable(run_type="chain", name="policy_specialist")
    def policy_specialist(task, memory_summary=""):
        return {"policy_risk": False, "notes": "규정 충돌 없음"}

    @traceable(run_type="chain", name="communication_specialist")
    def communication_specialist(task, prior_results=None):
        return {"draft": "워크숍 안내 메일 초안입니다.", "channel": "#team"}

    SPECIALISTS = {
        "calendar": calendar_specialist,
        "policy": policy_specialist,
        "communication": communication_specialist,
    }

    # --- ch06.2의 supervisor_node, execute_specialists_node 그대로 ---
    def supervisor_node(state: MultiAgentState) -> dict:
        user_request = state["messages"][-1].content
        tasks = split_tasks(user_request)
        return {
            "user_request": user_request,
            "tasks": tasks,
            "messages": [AIMessage(content=f"[Supervisor] 작업 분할: {list(tasks.keys())}")],
        }

    def execute_specialists_node(state: MultiAgentState) -> dict:
        tasks = state.get("tasks", {})
        results = {}
        for task_name, task_info in tasks.items():
            fn = SPECIALISTS.get(task_name)
            if fn:
                results[task_name] = fn(task_info)
        return {
            "results": results,
            "messages": [AIMessage(content=f"[Specialists] 실행 완료: {list(results.keys())}")],
        }

    # --- 그래프 조립 (ch06과 동일) ---
    builder = StateGraph(MultiAgentState)
    builder.add_node("supervisor", supervisor_node)
    builder.add_node("specialists", execute_specialists_node)
    builder.add_edge(START, "supervisor")
    builder.add_edge("supervisor", "specialists")
    builder.add_edge("specialists", END)
    graph = builder.compile()

    # --- 실행 ---
    user_request = "다음 주 워크숍 일정 잡아줘. 출장 규정도 확인하고, 안내 메일 초안도 작성해줘."
    print(f"[사용자] {user_request}\n")

    result = graph.invoke({
        "messages": [HumanMessage(content=user_request)],
        "user_request": "", "tasks": {}, "results": {}, "final_answer": "",
    })

    for msg in result["messages"]:
        if isinstance(msg, AIMessage):
            print(f"  {msg.content}")

    print(f"\n[결과] {list(result['results'].keys())} specialist가 실행됨")

    if HAS_LANGSMITH:
        print("\n[LangSmith UI에서 다음 구조의 trace가 보입니다]")
        print("   [root] LangGraph")
        print("     ├─ supervisor (자동 계측)")
        print("     │   └─ supervisor_route (@traceable)")
        print("     └─ specialists (자동 계측)")
        print("         ├─ calendar_specialist (@traceable)")
        print("         ├─ policy_specialist (@traceable)")
        print("         └─ communication_specialist (@traceable)")
        print("\n   ch06에서 만든 그래프 구조가 그대로 유지된 채 trace로 펼쳐진다.")


# ============================================================
# 메인 실행
# ============================================================

if __name__ == "__main__":
    sections = {
        "8.2-auto":       section_8_2_auto_trace,
        "8.2-auto-mlflow": section_8_2_auto_trace_mlflow,
        "8.2-traceable":  section_8_2_traceable,
        "8.2-thread":    section_8_2_thread,
        "8.3-feedback":  section_8_3_feedback,
        "8.3-dataset":   section_8_3_dataset,
        "8.4-multi":     section_8_4_multi_agent,
    }

    if len(sys.argv) > 1:
        section = sys.argv[1]
        if section in sections:
            sections[section]()
        elif section == "all":
            for name, func in sections.items():
                print(f"\n{'#' * 60}")
                print(f"# {name}")
                print(f"{'#' * 60}\n")
                try:
                    func()
                except Exception as e:
                    print(f"  [에러] {type(e).__name__}: {e}")
        else:
            print(f"사용 가능한 섹션: {', '.join(sections.keys())}")
    else:
        print("사용법: python ch08_tracing.py <섹션명>")
        print(f"사용 가능한 섹션: {', '.join(sections.keys())}")
        print("전체 실행: python ch08_tracing.py all")
        print()
        print("참고:")
        print("  - LANGSMITH_API_KEY 없이도 모든 섹션이 동작합니다 (LangSmith 기록은 스킵)")
        print("  - LangSmith UI에서 trace를 보려면:")
        print("    LANGSMITH_TRACING=true")
        print("    LANGSMITH_API_KEY=lsv2_...")
        print("    LANGSMITH_PROJECT=company-assistant-dev")
