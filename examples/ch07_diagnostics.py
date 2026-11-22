"""
제7장. 사내 비서 운영 중 문제 진단
============================================================
책 7장 본문의 코드 블록을 실행 가능한 형태로 통합한 예제.

7장의 핵심 메시지: "에이전트는 조용히 실패한다."
이 파일은 4대 축(비용/지연/Tool/에러)을 수작업으로 측정하는 법을 보여준다.
8장 LangSmith 자동 계측은 여기서 만든 수작업 장치들을 자동화한다.

실행 전 필수:
  uv sync
  examples/.env에 OPENAI_API_KEY 설정

사용법:
  python ch07_diagnostics.py <섹션명>
  python ch07_diagnostics.py all

8장과의 연결:
  ch08_tracing.py는 이 파일의 ObservabilityRecord, ErrorCategory,
  is_silent_failure를 import해서 사용한다.
"""

import os
import sys
import json
import time
import uuid
import warnings
from datetime import datetime, timezone
from dataclasses import dataclass, field
from enum import Enum
from functools import wraps
from typing import Annotated, Any, Optional

warnings.filterwarnings("ignore", message="Core Pydantic V1")

import tiktoken
from dotenv import load_dotenv
from typing_extensions import TypedDict

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.tools import tool
from langchain.agents import create_agent
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

load_dotenv()

model = os.getenv("MODEL_NAME", "gpt-4o-mini")


# ============================================================
# 공통 Mock 데이터 & 도구 (ch05→ch06에서 이어받음)
# ============================================================
# 7장은 6장에서 만든 실행 구조(멀티에이전트 그래프) 위에 '관측'만 얹는다.
# 따라서 COMPANY_POLICIES, LEAVE_BALANCE, MEETING_SCHEDULE, 세 도구는
# ch06_memory.py와 동일한 시그니처·동작을 유지한다.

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

# ch04에서 이어받은 회의실 데이터 — 본문 7.3.4 읽기/쓰기 분리 예시 강화
MEETING_ROOMS = {
    "회의실 A": {"수용인원": 6, "장비": ["화이트보드", "모니터"]},
    "회의실 B": {"수용인원": 4, "장비": ["화이트보드"]},
    "회의실 C": {"수용인원": 8, "장비": ["화이트보드", "모니터", "화상카메라"]},
    "대회의실": {"수용인원": 20, "장비": ["빔프로젝터", "마이크", "화상카메라"]},
}
ROOM_RESERVATIONS: dict[str, list[dict]] = {
    "회의실 A": [{"시간": "10:00-11:00", "예약자": "김철수", "제목": "주간 스프린트 회의"}],
}


@tool
def search_company_policy(keyword: str) -> str:
    """사내 규정을 키워드로 검색합니다.

    연차, 출장, 재택근무, 경조사 등 사내 규정이 궁금할 때 사용합니다.
    keyword에는 검색하고 싶은 규정의 핵심 키워드를 입력합니다.
    예: '연차', '출장', '재택근무', '경조사'
    """
    if keyword in COMPANY_POLICIES:
        return COMPANY_POLICIES[keyword]
    return f"'{keyword}'에 해당하는 규정을 찾을 수 없습니다."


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
def get_meeting_schedule(employee_name: str) -> str:
    """직원의 오늘 회의 일정을 조회합니다.

    특정 직원의 오늘 예정된 회의가 무엇인지 확인할 때 사용합니다.
    employee_name에는 직원 이름을 입력합니다.
    예: '김철수', '이영희'
    """
    if employee_name not in MEETING_SCHEDULE:
        return f"'{employee_name}'님의 일정 정보를 찾을 수 없습니다."
    meetings = MEETING_SCHEDULE[employee_name]
    lines = [f"{employee_name}님의 오늘 회의 일정:"]
    for m in meetings:
        lines.append(f"  - {m['시간']} | {m['제목']} | {m['장소']}")
    return "\n".join(lines)


# ch04에서 이어받은 쓰기 도구 (ToolEffect.WRITE)
@tool
def book_meeting_room(room_name: str, time_slot: str, organizer: str, title: str) -> str:
    """회의실을 예약합니다. (쓰기 — 사이드 이펙트 발생)

    참석자 일정과 회의실 빈자리를 확인한 뒤에만 호출해야 합니다.
    time_slot은 "14:00-15:00" 형식으로 입력합니다.
    예: book_meeting_room("회의실 A", "14:00-15:00", "박민수", "주간 회의")
    """
    if room_name not in MEETING_ROOMS:
        return f"'{room_name}'은 존재하지 않는 회의실입니다."
    for r in ROOM_RESERVATIONS.get(room_name, []):
        if r["시간"] == time_slot:
            return f"'{room_name}'의 {time_slot}은 이미 '{r['예약자']}'님이 예약했습니다."
    ROOM_RESERVATIONS.setdefault(room_name, []).append(
        {"시간": time_slot, "예약자": organizer, "제목": title}
    )
    return f"'{room_name}' {time_slot} ({title}) — {organizer} 예약 완료."


@tool
def submit_leave_request(employee_name: str, days: int, reason: str) -> str:
    """연차를 신청합니다. (쓰기 — 사이드 이펙트 발생)

    실제 연차를 접수하는 쓰기 도구입니다. 조회가 아니라 '신청'이므로,
    잔여일 확인(check_leave_balance) 후에만 호출해야 합니다.
    days는 신청 일수, reason은 사유를 입력합니다. 예: (3, '개인 사유')
    실무에서는 승인 워크플로·멱등성 키·롤백이 필요합니다(ch05 참조).
    """
    return f"{employee_name}님의 {days}일 연차 신청이 접수되었습니다. (사유: {reason})"


# ============================================================
# ch05 5.3의 ToolEffect / FailureType 어휘 재활용
# ============================================================
# 본문 7.3.4가 "제5장에서 사이드 이펙트, 롤백, 멱등성이 중요하다고 설명한 이유가
# 바로 여기서 운영 문제로 드러난다"고 연결한다. 어휘를 ch05와 맞춰야 일관.

class ToolEffect(str, Enum):
    """ch05 5.3과 동일 — 도구의 사이드 이펙트 분류."""
    READ         = "read"
    WRITE        = "write"
    IRREVERSIBLE = "irreversible"


class TechFailureType(str, Enum):
    """ch05 5.3 FailureType과 동일 — 기술적 실패 축.

    주의: 아래 ToolFailureType(7.3 의미적 실패)와는 다른 축이다.
      - TechFailureType: HTTP/네트워크/서버 수준의 실패 (is_retryable 판단에 사용)
      - ToolFailureType: 에이전트 의도 수준의 실패 (잘못된 선택, 틀린 인자 등)
    운영에서는 두 축을 동시에 본다.
    """
    TRANSIENT = "transient"   # 재시도로 해결 가능 (429, 5xx 등)
    PERMANENT = "permanent"   # 재시도해도 실패 (4xx 대부분)
    PARTIAL   = "partial"     # 일부만 성공 — 보상 트랜잭션 필요


# ch05 5.3의 HTTP 상태 코드 → 실패 축 매핑 재활용
TRANSIENT_STATUS_CODES = {408, 429, 500, 502, 503, 504}
PERMANENT_STATUS_CODES = {400, 401, 403, 404, 405, 422}


def is_retryable(tech_failure: Optional[TechFailureType]) -> bool:
    """ch05 is_retryable과 동일 정책 — TRANSIENT만 재시도 대상."""
    return tech_failure == TechFailureType.TRANSIENT


# 도구별 사이드 이펙트 등록 (ch05 register_tool의 간소판)
TOOL_EFFECTS: dict[str, ToolEffect] = {
    "check_leave_balance":  ToolEffect.READ,
    "search_company_policy": ToolEffect.READ,
    "get_meeting_schedule":  ToolEffect.READ,
    "book_meeting_room":     ToolEffect.WRITE,   # ch04 쓰기 도구 재활용
    "submit_leave_request":  ToolEffect.WRITE,   # 7장 신규
}


# ============================================================
# ch06 6.1 메모리 자산 (복붙 재활용) — 본문 7.1.2 메모리 비용 분석용
# ============================================================
# 본문 7.1.2가 "메시지 히스토리의 무분별한 누적이 비용을 불린다"고 말한다.
# 이 주장을 시연하려면 ch06의 MemoryRecord/compact_memory가 필요하다.

@dataclass
class MemoryRecord:
    """ch06 6.1과 동일. 장기 기억 레코드."""
    memory_type: str          # semantic / episodic
    scope: str                # user / task / team
    content: str
    evidence_count: int
    confidence: float
    created_at: str


MAX_RECENT_MESSAGES = 6


def compact_memory(messages: list[dict]) -> dict:
    """ch06 6.1과 동일. 오래된 대화를 요약 + 최근 메시지로 압축한다."""
    if len(messages) <= MAX_RECENT_MESSAGES:
        return {"summary": None, "recent_messages": messages}
    old = messages[:-MAX_RECENT_MESSAGES]
    recent = messages[-MAX_RECENT_MESSAGES:]
    topics = set()
    for m in old:
        content = m.get("content", "")
        if "출장" in content: topics.add("출장 규정 논의")
        if "연차" in content: topics.add("연차 관련 대화")
        if "회의" in content: topics.add("회의 일정 관련")
    summary = f"이전 대화 요약 ({len(old)}건): {', '.join(topics) if topics else '일반 업무 대화'}"
    return {"summary": summary, "recent_messages": recent}


# ============================================================
# ch06 6.2의 멀티에이전트 골격 (MultiAgentState + split_tasks + SPECIALISTS)
# ============================================================
# ch07은 이 골격을 그대로 이어받아 각 노드에 관측 장치를 얹는다.
# 본문 7.1.3 "실행 단계 기준 비용"이 성립하려면 노드 경계가 ch06과 같아야 한다.

class MultiAgentState(TypedDict):
    messages: Annotated[list, add_messages]
    user_request: str
    tasks: dict
    results: dict
    final_answer: str
    # ↓ 7장이 추가한 관측 필드
    node_costs: dict
    node_latencies: dict


def split_tasks(user_request: str) -> dict:
    """요청을 분석하여 전문가별 작업으로 분할한다 (ch06 6.2 동일)."""
    tasks = {}
    if any(k in user_request for k in ["일정", "회의실", "참석자", "캘린더", "회의"]):
        tasks["calendar"] = {"goal": "일정 후보 및 회의실 추천"}
    if any(k in user_request for k in ["출장", "규정", "예산", "승인", "연차", "정책"]):
        tasks["policy"] = {"goal": "규정/예산 적합성 검토"}
    if any(k in user_request for k in ["메일", "초안", "공지", "알림"]):
        tasks["communication"] = {"goal": "안내 메시지 작성"}
    if not tasks:
        tasks["general"] = {"goal": "일반 질의 응답"}
    return tasks


def calendar_specialist(task: dict) -> dict:
    return {
        "candidate_slots": ["화 14:00", "수 10:00"],
        "recommended_rooms": ["회의실 A", "대회의실"],
    }


def policy_specialist(task: dict) -> dict:
    return {"policy_risk": False, "notes": "규정 검토 완료"}


def communication_specialist(task: dict, prior_results: dict = None) -> dict:
    return {"draft": "안녕하세요, 안내드립니다.", "channel": "#team-general"}


def general_specialist(task: dict) -> dict:
    return {"answer": "일반 질의에 대한 응답입니다."}


SPECIALISTS = {
    "calendar": calendar_specialist,
    "policy": policy_specialist,
    "communication": communication_specialist,
    "general": general_specialist,
}


# ============================================================
# 7.1 — 토큰 사용량과 비용 구조
# ============================================================

# 7.1.a tiktoken으로 직접 토큰 카운팅
def count_prompt_tokens(messages: list[dict], model_name: str = "gpt-4o-mini") -> int:
    """프롬프트 토큰 수를 계산한다.

    LangSmith가 자동으로 토큰을 잡아주기 전에, 수작업으로 계산하는 법.
    "왜 자동 수집이 필요한가"를 설득하는 기반이 된다.
    """
    try:
        enc = tiktoken.encoding_for_model(model_name)
    except KeyError:
        enc = tiktoken.get_encoding("cl100k_base")
    total = 0
    for msg in messages:
        total += len(enc.encode(msg.get("content", "")))
        total += 4  # role, 구분자 오버헤드
    return total


# 7.1.c 모델별 단가 테이블 (2026년 기준, USD per 1M tokens)
MODEL_PRICING = {
    "gpt-4o":              {"input": 2.50,  "output": 10.00},
    "gpt-4o-mini":         {"input": 0.15,  "output": 0.60},
    "claude-3-5-sonnet":   {"input": 3.00,  "output": 15.00},
    "claude-opus-4":       {"input": 15.00, "output": 75.00},
}


def calculate_cost(prompt_tokens: int, completion_tokens: int, model_name: str) -> float:
    """토큰 수로 USD 비용을 계산한다."""
    pricing = MODEL_PRICING.get(model_name, MODEL_PRICING["gpt-4o-mini"])
    cost = (
        prompt_tokens * pricing["input"] / 1_000_000
        + completion_tokens * pricing["output"] / 1_000_000
    )
    return round(cost, 6)


# 7.1.b CostTrackingCallback — LLM 호출마다 토큰/비용 누적
class CostTrackingCallback(BaseCallbackHandler):
    """LangChain Callback으로 에이전트 실행 중 발생하는 모든 LLM 호출의 비용을 누적."""

    def __init__(self, model_name: str = model):
        self.model_name = model_name
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.call_count = 0

    def on_llm_end(self, response, **kwargs):
        usage = {}
        if response.llm_output:
            usage = response.llm_output.get("token_usage", {}) or {}
        # 일부 provider는 llm_output 대신 response.generations[0][0].message.usage_metadata 사용
        if not usage and response.generations:
            gen = response.generations[0][0]
            if hasattr(gen, "message") and hasattr(gen.message, "usage_metadata"):
                um = gen.message.usage_metadata or {}
                usage = {
                    "prompt_tokens": um.get("input_tokens", 0),
                    "completion_tokens": um.get("output_tokens", 0),
                }
        self.total_prompt_tokens += usage.get("prompt_tokens", 0)
        self.total_completion_tokens += usage.get("completion_tokens", 0)
        self.call_count += 1

    @property
    def total_cost_usd(self) -> float:
        return calculate_cost(
            self.total_prompt_tokens, self.total_completion_tokens, self.model_name
        )


# 7.1.e litellm 기반 통합 비용 계산 (선택)
def calculate_cost_unified(response) -> Optional[float]:
    """litellm을 사용해 provider 무관하게 비용을 계산한다. 설치 안 되어 있으면 None."""
    try:
        from litellm import completion_cost
        return completion_cost(completion_response=response)
    except ImportError:
        return None


# ---- 7.1 비용 절감 기법 (본문 기법1·기법3 실행본) ----

def compress_tool_result(raw_result: dict, keep_fields: list[str]) -> str:
    """기법1: Tool 결과에서 필요한 필드만 추출한다. 나머지는 버린다."""
    compressed = {k: raw_result[k] for k in keep_fields if k in raw_result}
    return json.dumps(compressed, ensure_ascii=False)


def select_model(user_request: str) -> str:
    """기법3: 요청 복잡도에 따라 모델을 선택한다. ch06 split_tasks 재활용."""
    tasks = split_tasks(user_request)
    if len(tasks) >= 2:
        return "gpt-4o"       # 복잡한 멀티태스크
    return "gpt-4o-mini"      # 단순 단일 조회


def section_7_1_optimizations():
    """7.1 — 비용 절감 기법 데모 (필드 추출 / 동적 모델 라우팅). LLM 불필요, 결정론적."""
    print("=" * 60)
    print("[7.1] 비용 절감 기법 — 필드 추출 / 동적 모델 라우팅")
    print("=" * 60)

    raw = {"name": "박민수", "dept": "개발팀", "총_연차": 15, "사용": 3, "잔여": 12,
           "입사일": "2020-03-01", "직급": "과장", "phone": "010-0000-0000"}
    compressed = compress_tool_result(raw, ["name", "총_연차", "잔여"])
    print("\n[기법1] 도구 반환 필드 추출")
    print(f"  원본 {len(raw)}필드 → 3필드")
    print(f"  결과: {compressed}")

    print("\n[기법3] 요청 복잡도 기반 모델 선택")
    for req in ["박민수 연차 며칠 남았어?",
                "다음 주 워크숍 일정 잡고 출장 규정 확인해서 공지 메일 초안까지 작성해줘"]:
        print(f"  '{req[:30]}...' → {select_model(req)}")


def section_7_1_cost_tracking():
    """7.1 — 토큰 카운팅과 비용 수집 데모."""
    print("=" * 60)
    print("[7.1] 비용 수집 — CostTrackingCallback으로 에이전트 실행 비용 측정")
    print("=" * 60)

    # tiktoken 직접 카운팅
    messages = [
        {"role": "system", "content": "당신은 사내 비서입니다."},
        {"role": "user", "content": "박민수 연차 며칠 남았어? 신청 규정도 알려줘."},
    ]
    prompt_tokens = count_prompt_tokens(messages, model)
    print(f"\n프롬프트 토큰 (추정): {prompt_tokens}")
    print(f"예상 비용 (입력만):   ${calculate_cost(prompt_tokens, 0, model)}")

    # Callback으로 실제 에이전트 실행 비용 측정
    callback = CostTrackingCallback(model_name=model)
    llm = ChatOpenAI(model=model, temperature=0, callbacks=[callback])
    agent = create_agent(
        model=llm,
        tools=[check_leave_balance, search_company_policy],
        system_prompt="당신은 사내 비서입니다. 도구를 사용하세요.",
    )

    result = agent.invoke({"messages": [HumanMessage(content="박민수 연차 며칠 남았어? 신청 규정도 알려줘.")]})

    print(f"\n[실행 결과]")
    print(f"  LLM 호출 횟수:     {callback.call_count}")
    print(f"  총 prompt tokens:  {callback.total_prompt_tokens}")
    print(f"  총 completion:     {callback.total_completion_tokens}")
    print(f"  총 비용:           ${callback.total_cost_usd}")
    print(f"\n  최종 응답: {result['messages'][-1].content[:100]}...")

    print("\n[한계 1] 이 값들은 '호출 총합'만 보여준다.")
    print("  어느 단계에서 비용이 급증했는지 보이지 않는다.")
    print("  → 아래 [노드별 분해]에서 한 겹 더 내려간다.")

    # ============================================================
    # 7.1.d 노드별 비용 분해 — ch06 멀티에이전트 그래프 위에 관측 장치 얹기
    # ============================================================
    #
    # ch06 6.2에서 만든 MultiAgentState + supervisor/specialists/synthesize
    # 3노드 그래프를 그대로 가져와, 각 노드에 CostTrackingCallback을 바인딩한다.
    # 본문 7.1.3 "실행 단계 기준 비용"이 말하는 '단계'는 바로 이 노드 경계다.
    print("\n" + "─" * 60)
    print("[노드별 비용 분해] ch06 MultiAgentState 그래프 위에 관측 얹기")
    print("─" * 60)

    # 노드 실행 중 콜백이 비용을 수집할 버킷
    node_callbacks: dict[str, CostTrackingCallback] = {
        "supervisor": CostTrackingCallback(model_name=model),
        "specialists": CostTrackingCallback(model_name=model),
        "synthesize": CostTrackingCallback(model_name=model),
    }

    def supervisor_node(state: MultiAgentState) -> dict:
        """ch06과 동일한 라우팅 노드. 차이점은 LLM에 콜백이 붙어 있다는 것뿐."""
        cb = node_callbacks["supervisor"]
        router_llm = ChatOpenAI(model=model, temperature=0, callbacks=[cb])
        user_request = state["messages"][-1].content
        # ch06의 split_tasks는 규칙 기반이지만, 실제 운영에선 LLM 라우팅이
        # 많으므로 7장에서는 라우팅 근거를 한 줄 생성해 비용을 발생시킨다.
        router_llm.invoke([
            SystemMessage(content="당신은 멀티에이전트 supervisor입니다. 사용자 요청을 어떤 전문가에게 보낼지 한 줄로 판단하세요."),
            HumanMessage(content=user_request),
        ])
        tasks = split_tasks(user_request)
        return {
            "user_request": user_request,
            "tasks": tasks,
            "node_costs": {"supervisor": cb.total_cost_usd},
            "messages": [AIMessage(content=f"[Supervisor] 분할: {list(tasks.keys())}")],
        }

    def execute_specialists_node(state: MultiAgentState) -> dict:
        """ch06과 동일. SPECIALISTS dict 그대로 사용."""
        cb = node_callbacks["specialists"]
        specialist_llm = ChatOpenAI(model=model, temperature=0, callbacks=[cb])
        results = {}
        for task_name, task_info in state.get("tasks", {}).items():
            fn = SPECIALISTS.get(task_name)
            if fn:
                results[task_name] = fn(task_info)
        # policy specialist는 실제 HR 도구를 써서 답을 만드는 구조이므로
        # 여기서 한 번 LLM을 태워 "정책 검토 의견"을 생성한다 (비용 발생).
        if "policy" in results:
            agent = create_agent(
                model=specialist_llm,
                tools=[check_leave_balance, search_company_policy],
                system_prompt="당신은 HR/정책 전문가입니다. 도구를 사용해 사용자 질문에 답하세요.",
            )
            agent_result = agent.invoke(
                {"messages": [HumanMessage(content=state["user_request"])]}
            )
            results["policy"]["agent_answer"] = agent_result["messages"][-1].content[:100]

        return {
            "results": results,
            "node_costs": {**state.get("node_costs", {}), "specialists": cb.total_cost_usd},
            "messages": [AIMessage(content=f"[Specialists] 완료: {list(results.keys())}")],
        }

    def synthesize_node(state: MultiAgentState) -> dict:
        """ch06과 동일한 결과 종합 노드."""
        cb = node_callbacks["synthesize"]
        synth_llm = ChatOpenAI(model=model, temperature=0, callbacks=[cb])
        response = synth_llm.invoke([
            SystemMessage(content="당신은 사내 비서의 총괄 에이전트입니다. 전문가 결과를 사용자에게 전달할 답으로 종합하세요."),
            HumanMessage(content=f"요청: {state['user_request']}\n결과: {json.dumps(state.get('results', {}), ensure_ascii=False)}"),
        ])
        return {
            "final_answer": response.content,
            "node_costs": {**state.get("node_costs", {}), "synthesize": cb.total_cost_usd},
            "messages": [AIMessage(content=response.content)],
        }

    # ch06과 동일한 토폴로지: supervisor → specialists → synthesize
    builder = StateGraph(MultiAgentState)
    builder.add_node("supervisor", supervisor_node)
    builder.add_node("specialists", execute_specialists_node)
    builder.add_node("synthesize", synthesize_node)
    builder.add_edge(START, "supervisor")
    builder.add_edge("supervisor", "specialists")
    builder.add_edge("specialists", "synthesize")
    builder.add_edge("synthesize", END)
    graph = builder.compile()

    user_request = "박민수 연차 며칠 남았어? 연차 신청 규정도 알려줘."
    result = graph.invoke({
        "messages": [HumanMessage(content=user_request)],
        "user_request": "", "tasks": {}, "results": {},
        "final_answer": "", "node_costs": {}, "node_latencies": {},
    })

    node_costs = result.get("node_costs", {})
    total = sum(node_costs.values())
    print(f"\n  요청: {user_request}")
    print(f"  분할된 작업: {list(result['tasks'].keys())}")
    print(f"\n  [노드별 비용]")
    for node_name, cost in node_costs.items():
        cb = node_callbacks[node_name]
        pct = (cost / total * 100) if total else 0
        print(f"    {node_name:12} — 호출 {cb.call_count}회, "
              f"prompt {cb.total_prompt_tokens:>5} / completion {cb.total_completion_tokens:>4}, "
              f"${cost:.6f}  ({pct:.1f}%)")
    print(f"    {'─' * 12}")
    print(f"    {'합계':12} — ${total:.6f}")

    print(f"\n  해석: specialists 비중이 가장 커야 정상(실제 답 생성).")
    print(f"        supervisor가 specialists에 가깝거나 크다면 라우팅 오버헤드가")
    print(f"        답변 비용을 잠식한 것 → split_tasks 규칙화, 프롬프트 단축 검토.")

    print("\n→ 한계 2: 노드 단위까지는 쪼갰지만 '노드 안'에서 어떤 LLM/Tool 호출이")
    print("  어떤 토큰을 썼는지는 여전히 하나의 숫자로 뭉쳐 있다.")
    print("  → 8장 LangSmith span trace가 이 안쪽까지 자동으로 쪼갠다.")

    # ============================================================
    # 7.1.e 메모리 누적 비용 — 본문 7.1.2 "메시지 히스토리의 무분별한 누적"
    # ============================================================
    # ch06의 compact_memory를 그대로 가져와 "압축 전 vs 후" 토큰 차이를 보여준다.
    print("\n" + "─" * 60)
    print("[메모리 누적 비용] compact_memory(ch06) 적용 전/후 토큰 비교")
    print("─" * 60)

    long_history = [
        {"role": "user", "content": f"메시지 {i}: 출장 규정 다시 확인 부탁"}
        for i in range(20)
    ] + [
        {"role": "user", "content": "박민수 연차 며칠 남았어?"},
    ]

    raw_tokens = count_prompt_tokens(long_history, model)
    compacted = compact_memory(long_history)
    compact_msgs = (
        [{"role": "system", "content": compacted["summary"]}]
        + compacted["recent_messages"]
    )
    compact_tokens = count_prompt_tokens(compact_msgs, model)

    print(f"\n  원본 히스토리:   {len(long_history)}개 메시지, {raw_tokens} tokens, ${calculate_cost(raw_tokens, 0, model)}")
    print(f"  compact 후:      요약 1 + 최근 {MAX_RECENT_MESSAGES}개, {compact_tokens} tokens, ${calculate_cost(compact_tokens, 0, model)}")
    print(f"  절감률:          {(1 - compact_tokens/raw_tokens) * 100:.1f}%")
    print(f"\n  → 본문 7.1.2의 '메모리 누적이 비용을 불린다'가 숫자로 보이는 지점.")
    print(f"    ch06 compact_memory가 7장에서는 '비용 최적화 도구'로 재해석된다.")


# ============================================================
# 7.2 — 지연 시간 분석
# ============================================================

# 7.2.a 단계별 타이밍 측정 데코레이터
def measure_latency(step_name: str):
    """함수 실행 시간을 측정해 latencies 딕셔너리에 기록하는 데코레이터."""
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, latencies: Optional[dict] = None, **kwargs):
            start = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                elapsed_ms = int((time.perf_counter() - start) * 1000)
                if latencies is not None:
                    latencies[step_name] = elapsed_ms
                else:
                    print(f"  [latency] {step_name}: {elapsed_ms}ms")
        return wrapper
    return decorator


# 7.2.b Latency Budget — 각 단계의 허용 지연
LATENCY_BUDGET_MS = {
    "route":       300,
    "memory_load": 100,
    "llm_call":    2000,
    "tool_call":   500,
    "synthesize":  1000,
    "total":       4000,
}


# 7.2.c TTFT(첫 토큰까지 시간) 측정 콜백 — 본문 7.2.1 강조점
class TTFTCallback(BaseCallbackHandler):
    """streaming LLM의 첫 토큰 도착 시각을 잡아 TTFT를 계산한다.

    본문 7.2.1: "사용자는 화면에 뭔가 나타나기 시작하면 안심한다."
    → TTFT와 total completion time은 반드시 따로 관리해야 한다.
    """

    def __init__(self):
        self.start_time: Optional[float] = None
        self.first_token_time: Optional[float] = None

    def on_llm_start(self, serialized, prompts, **kwargs):
        self.start_time = time.perf_counter()
        self.first_token_time = None

    def on_llm_new_token(self, token: str, **kwargs):
        if self.first_token_time is None:
            self.first_token_time = time.perf_counter()

    @property
    def ttft_ms(self) -> Optional[int]:
        if self.start_time is None or self.first_token_time is None:
            return None
        return int((self.first_token_time - self.start_time) * 1000)


# 7.2.d p50/p95/p99 계산
def calculate_percentiles(latencies_ms: list[int]) -> dict:
    """평균만 보면 숨는 롱테일 지연을 드러내기 위한 분위수 계산."""
    if not latencies_ms:
        return {}
    sorted_vals = sorted(latencies_ms)
    n = len(sorted_vals)

    def pct(p: float) -> int:
        idx = min(int(n * p), n - 1)
        return sorted_vals[idx]

    return {
        "p50": pct(0.50),
        "p95": pct(0.95),
        "p99": pct(0.99),
        "max": sorted_vals[-1],
        "avg": sum(sorted_vals) // n,
    }


def section_7_2_latency_analysis():
    """7.2 — 지연 측정과 분위수 분석."""
    print("=" * 60)
    print("[7.2] 지연 분석 — 단계별 타이밍 + p50/p95/p99")
    print("=" * 60)

    # 단계별 타이밍 측정 데모
    latencies = {}

    @measure_latency("route")
    def fake_route():
        time.sleep(0.05)

    @measure_latency("llm_call")
    def fake_llm():
        time.sleep(0.3)

    @measure_latency("tool_call")
    def fake_tool():
        time.sleep(0.1)

    @measure_latency("synthesize")
    def fake_synthesize():
        time.sleep(0.2)

    print("\n단일 요청 실행 — 단계별 지연 측정")
    fake_route(latencies=latencies)
    fake_llm(latencies=latencies)
    fake_tool(latencies=latencies)
    fake_synthesize(latencies=latencies)

    print(f"  step_latencies: {latencies}")
    total = sum(latencies.values())
    print(f"  total: {total}ms (budget: {LATENCY_BUDGET_MS['total']}ms)")

    # Budget 초과 여부 확인
    for step, elapsed in latencies.items():
        budget = LATENCY_BUDGET_MS.get(step, 0)
        status = "OK  " if elapsed <= budget else "OVER"
        print(f"    [{status}] {step}: {elapsed}ms / budget {budget}ms")

    # 반복 측정 → 분위수
    print("\n100회 반복 실행 → 지연 분포 분석")
    all_totals = []
    import random
    for _ in range(100):
        # 정상 분포 + 5% 확률로 느린 요청
        if random.random() < 0.05:
            all_totals.append(random.randint(3000, 5000))
        else:
            all_totals.append(random.randint(400, 900))

    pcts = calculate_percentiles(all_totals)
    print(f"  평균 (avg):  {pcts['avg']}ms")
    print(f"  p50:         {pcts['p50']}ms")
    print(f"  p95:         {pcts['p95']}ms  ← 여기를 봐야 실제 사용자 체감 파악")
    print(f"  p99:         {pcts['p99']}ms  ← 롱테일 경고")
    print(f"  max:         {pcts['max']}ms")

    # ============================================================
    # TTFT — 첫 토큰까지 시간 (본문 7.2.1 체감 성능의 핵심)
    # ============================================================
    print("\n" + "─" * 60)
    print("[TTFT] 첫 토큰 도착 시각 vs 완료 시각")
    print("─" * 60)

    ttft_cb = TTFTCallback()
    streaming_llm = ChatOpenAI(
        model=model, temperature=0, streaming=True, callbacks=[ttft_cb]
    )

    wall_start = time.perf_counter()
    chunks: list[str] = []
    for chunk in streaming_llm.stream(
        [{"role": "user", "content": "사내 비서 시스템의 장점을 3줄로 요약해줘."}]
    ):
        chunks.append(chunk.content or "")
    total_ms = int((time.perf_counter() - wall_start) * 1000)
    answer = "".join(chunks)

    print(f"\n  TTFT(첫 토큰): {ttft_cb.ttft_ms}ms   ← 사용자가 '반응한다'고 느끼는 시점")
    print(f"  완료 시간:     {total_ms}ms   ← 사용자가 '다 받았다'고 느끼는 시점")
    if ttft_cb.ttft_ms and total_ms:
        ratio = ttft_cb.ttft_ms / total_ms * 100
        print(f"  TTFT/total:    {ratio:.1f}%")
    print(f"  응답 길이:     {len(answer)}자")

    print("\n  해석: TTFT가 짧고 total이 길면 → 스트리밍으로 체감 향상 가능.")
    print("        TTFT 자체가 길면 → 프롬프트 길이·모델 크기 문제.")
    print("        둘 다 길면 → 인프라/큐 대기 의심.")

    print("\n→ 한계: 이 측정은 '요청 전체'의 TTFT만 본다. 멀티에이전트에서")
    print("  supervisor 판단이 끝나고 specialist의 첫 토큰이 나올 때까지의")
    print("  '노드 경계 TTFT'는 수작업으로 잡기 어렵다.")
    print("  → 8장 LangSmith trace는 이 모든 span을 자동으로 수집한다.")


# ============================================================
# 7.3 — Tool 호출 정확도
# ============================================================

# 7.3.c Tool 실패 유형 분류 (의미 축) — ch05 TechFailureType(기술 축)과 짝
class ToolFailureType(str, Enum):
    """7.3의 의미적 실패 유형. 기술적 실패는 위쪽 TechFailureType(ch05)을 쓴다."""
    WRONG_SELECTION = "wrong_selection"   # 잘못된 Tool 선택
    INVALID_ARGS    = "invalid_args"      # 맞는 Tool, 틀린 인자
    PARTIAL_SUCCESS = "partial_success"   # 일부만 성공 (ch05 FailureType.PARTIAL과 대응)
    SILENT_FALLBACK = "silent_fallback"   # 도구 없이 자연어로 얼버무림
    # EXTERNAL_ERROR는 의미 축이 아니라 기술 축 → ch05 TechFailureType.TRANSIENT/PERMANENT로 이관


# 7.3.b Tool 래퍼 패턴 (with_metrics)
@dataclass
class ToolCallRecord:
    name: str
    args: dict
    result: Any
    success: bool
    latency_ms: int
    effect: ToolEffect = ToolEffect.READ              # ch05 ToolEffect 재활용
    failure_type: Optional[ToolFailureType] = None    # 의미 축 (7장)
    tech_failure: Optional[TechFailureType] = None    # 기술 축 (ch05)
    status_code: Optional[int] = None                 # ch05 상태 코드 매핑과 연결


class MetricsToolProxy:
    """@tool로 만든 도구를 감싸서 호출 기록을 수집하는 프록시.

    StructuredTool은 Pydantic 모델이라 속성 주입이 제한되므로,
    동일한 .name/.invoke 인터페이스를 갖는 얇은 프록시로 감싼다.
    metrics_bucket 리스트에 ToolCallRecord가 쌓인다.
    """

    def __init__(self, tool_obj, metrics_bucket: list):
        self._tool = tool_obj
        self._bucket = metrics_bucket
        self.name = tool_obj.name
        # ch05 ToolEffect 재활용: 도구 이름으로 사이드 이펙트 분류 조회
        self.effect = TOOL_EFFECTS.get(tool_obj.name, ToolEffect.READ)

    def invoke(self, tool_input, config=None, **kwargs):
        start = time.perf_counter()
        args = tool_input if isinstance(tool_input, dict) else {"input": tool_input}
        try:
            result = self._tool.invoke(tool_input, config=config, **kwargs)
            latency = int((time.perf_counter() - start) * 1000)
            self._bucket.append(ToolCallRecord(
                name=self._tool.name, args=args, result=result,
                success=True, latency_ms=latency, effect=self.effect,
            ))
            return result
        except Exception as e:
            latency = int((time.perf_counter() - start) * 1000)
            # 예외를 ch05의 기술 축으로 번역 (상태 코드가 있으면 ch05 테이블 참조)
            status = getattr(e, "status_code", None)
            if status in TRANSIENT_STATUS_CODES:
                tech = TechFailureType.TRANSIENT
            elif status in PERMANENT_STATUS_CODES:
                tech = TechFailureType.PERMANENT
            else:
                tech = TechFailureType.TRANSIENT  # 분류 불명은 보수적으로 재시도 후보
            self._bucket.append(ToolCallRecord(
                name=self._tool.name, args=args, result=str(e),
                success=False, latency_ms=latency, effect=self.effect,
                tech_failure=tech, status_code=status,
            ))
            raise


def with_metrics(tool_obj, metrics_bucket: list) -> MetricsToolProxy:
    return MetricsToolProxy(tool_obj, metrics_bucket)


# 7.3.d 골드 데이터셋 — expected_tool=None이면 "도구를 호출하면 안 되는" 케이스
GOLD_DATASET = [
    {
        "question": "박민수 연차 며칠 남았어?",
        "expected_tool": "check_leave_balance",
        "notes": "읽기 조회 — Tool 호출 필수",
    },
    {
        "question": "출장 규정 알려줘",
        "expected_tool": "search_company_policy",
        "notes": "읽기 조회 — Tool 호출 필수",
    },
    {
        "question": "박민수 연차 2일만 신청해줘. 사유는 개인 사정.",
        "expected_tool": "submit_leave_request",
        "notes": "쓰기 — 사이드 이펙트 있음",
    },
    {
        "question": "안녕하세요, 오늘 날씨 좋네요",
        "expected_tool": None,
        "notes": "잡담 — Tool 호출 안 해야 함 (false positive 방지)",
    },
]


def _extract_called_tools(agent_result: dict) -> list[str]:
    """agent 실행 결과 messages에서 실제로 호출된 tool 이름 목록을 뽑는다."""
    called = []
    for msg in agent_result.get("messages", []):
        tool_calls = getattr(msg, "tool_calls", None) or []
        for tc in tool_calls:
            name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", None)
            if name:
                called.append(name)
    return called


def evaluate_tool_selection(
    eval_results: list[dict], gold: list[dict]
) -> dict:
    """본문 7.3.6 지표 체계에 맞춰 Tool 호출 품질을 계산한다.

    eval_results 각 원소: {"called_tools": [...], "records": [ToolCallRecord, ...]}
    gold 각 원소:         {"expected_tool": str|None, ...}

    본문이 강조한 네 축을 모두 잡는다:
      - 선택 정확도 (true positive)
      - false positive: 호출하면 안 되는데 호출한 경우
      - false negative: 호출했어야 하는데 안 한 경우
      - 기술적 성공률
    """
    n = len(gold)
    correct_selection = 0
    false_positive = 0     # 잡담인데 Tool 호출
    false_negative = 0     # 조회/쓰기인데 도구 미호출
    total_read_calls = 0
    total_write_calls = 0
    read_success = 0
    write_success = 0

    for result, g in zip(eval_results, gold):
        called = result["called_tools"]
        expected = g["expected_tool"]

        if expected is None:
            if len(called) == 0:
                correct_selection += 1
            else:
                false_positive += 1
        else:
            if expected in called:
                correct_selection += 1
            elif len(called) == 0:
                false_negative += 1
            # else: 호출은 했는데 다른 걸 골랐다 — 단순 오선택

        # 사이드 이펙트 축 집계 — ch05 ToolEffect 재활용
        for rec in result["records"]:
            if rec.effect == ToolEffect.READ:
                total_read_calls += 1
                if rec.success:
                    read_success += 1
            elif rec.effect in (ToolEffect.WRITE, ToolEffect.IRREVERSIBLE):
                total_write_calls += 1
                if rec.success:
                    write_success += 1

    return {
        "selection_accuracy": round(correct_selection / n, 3),
        "false_positive_rate": round(false_positive / n, 3),
        "false_negative_rate": round(false_negative / n, 3),
        "read_tool_success_rate": (
            round(read_success / total_read_calls, 3) if total_read_calls else None
        ),
        "write_tool_success_rate": (
            round(write_success / total_write_calls, 3) if total_write_calls else None
        ),
        "total_read_calls": total_read_calls,
        "total_write_calls": total_write_calls,
    }


def section_7_3_tool_quality():
    """7.3 — 실제 agent 실행 + 골드 데이터셋 평가 + 읽기/쓰기 분리."""
    print("=" * 60)
    print("[7.3] 도구 품질 — 실제 에이전트 + 골드 데이터셋 평가")
    print("=" * 60)

    llm = ChatOpenAI(model=model, temperature=0)

    eval_results = []
    for i, case in enumerate(GOLD_DATASET, 1):
        # 케이스마다 이 케이스의 호출 기록을 담을 버킷 (agent.invoke 결과 messages에서 추출해 채운다)
        metrics: list[ToolCallRecord] = []
        # create_agent는 LangChain Tool 객체를 기대하므로 에이전트에는 원본 도구를 주고,
        # 실제 호출은 messages에서 뽑아 기록한다. (MetricsToolProxy는 직접 호출 경로용)
        agent = create_agent(
            model=llm,
            tools=[check_leave_balance, search_company_policy, submit_leave_request],
            system_prompt=(
                "당신은 사내 비서입니다. 사용자 의도에 맞는 도구가 있으면 호출하고, "
                "잡담이나 도구가 필요 없는 요청이면 도구를 호출하지 말고 자연스럽게 대화하세요."
            ),
        )

        result = agent.invoke(
            {"messages": [HumanMessage(content=case["question"])]}
        )
        called_tools = _extract_called_tools(result)

        # agent.invoke 결과 messages에서 실제 호출 기록을 수동으로 옮겨 담는다.
        # (MetricsToolProxy는 직접 호출 경로용 — 여기서는 ch05 ToolEffect를 재활용해 분류)
        for msg in result.get("messages", []):
            tool_calls = getattr(msg, "tool_calls", None) or []
            for tc in tool_calls:
                name = tc.get("name") if isinstance(tc, dict) else tc.name
                args = tc.get("args") if isinstance(tc, dict) else tc.args
                metrics.append(ToolCallRecord(
                    name=name, args=args or {}, result=None,
                    success=True, latency_ms=0,
                    effect=TOOL_EFFECTS.get(name, ToolEffect.READ),
                ))

        eval_results.append({
            "called_tools": called_tools,
            "records": metrics,
        })

        expected = case["expected_tool"] or "(호출 없음)"
        actual = called_tools or ["(호출 없음)"]
        ok = (
            (case["expected_tool"] is None and not called_tools)
            or (case["expected_tool"] in called_tools)
        )
        marker = "PASS" if ok else "FAIL"
        print(f"\n  [{marker}] 케이스 {i}: {case['question']}")
        print(f"     expected: {expected}  ({case['notes']})")
        print(f"     called:   {actual}")

    scores = evaluate_tool_selection(eval_results, GOLD_DATASET)
    print(f"\n[품질 지표 — 본문 7.3.6 기준]")
    print(f"  선택 정확도:              {scores['selection_accuracy']}")
    print(f"  false positive (잡담에 Tool): {scores['false_positive_rate']}")
    print(f"  false negative (누락):    {scores['false_negative_rate']}")
    print(f"\n[ToolEffect 축 집계 — ch05 5.3 어휘 재활용]")
    print(f"  ToolEffect.READ              {scores['total_read_calls']}회, 성공률 {scores['read_tool_success_rate']}")
    print(f"  ToolEffect.WRITE|IRREVERSIBLE {scores['total_write_calls']}회, 성공률 {scores['write_tool_success_rate']}")
    print(f"  → 쓰기는 복구 불가능한 사이드 이펙트로 이어질 수 있어,")
    print(f"    동일 성공률이어도 읽기보다 훨씬 민감하게 봐야 한다.")
    print(f"    기술 실패(ch05 TechFailureType)까지 함께 보면 재시도 전략이 갈린다:")
    print(f"      TRANSIENT → is_retryable() == True,  PERMANENT → 즉시 중단")

    print("\n→ 한계: 여기까지는 '도구를 맞게 골랐는가'만 본다. 응답이 업무 의미상")
    print("  맞는가는 사람 라벨링 또는 LLM-as-judge가 필요하다.")
    print("  → 8.3.3 LangSmith feedback + 10.2 평가 루프로 확장된다.")


# ============================================================
# 7.4 — 에이전트 전용 에러 트래킹
# ============================================================

# 7.4.c 에러 범주 enum (8장이 이 enum을 import해서 사용)
class ErrorCategory(str, Enum):
    """7.4에서 정의한 6가지 장애 범주. 8장 ch08_tracing.py가 import한다."""
    ROUTING            = "routing_error"
    TOOL_SELECTION     = "tool_selection_error"
    TOOL_EXECUTION     = "tool_execution_error"
    MEMORY_MISS        = "memory_miss"
    SILENT_DEGRADATION = "silent_degradation"
    INFRA_FAILURE      = "infra_failure"


# 7.4.a 식별자 생성
def new_request_id() -> str:
    return f"req-{uuid.uuid4().hex[:12]}"


def new_run_id() -> str:
    return f"run-{uuid.uuid4().hex[:12]}"


def new_trace_id() -> str:
    return f"trc-{uuid.uuid4().hex[:12]}"


# 7.4.b StructuredLogger — 모든 로그에 식별자 자동 주입
class StructuredLogger:
    """request_id, thread_id, run_id가 자동으로 붙는 구조화 로거.

    실무에서는 structlog이나 loguru를 써도 된다. 이 클래스는 '자체 구현' 예시.
    """

    def __init__(self, request_id: str, thread_id: str, run_id: str):
        self.context = {
            "request_id": request_id,
            "thread_id": thread_id,
            "run_id": run_id,
        }

    def log(self, event: str, **fields):
        record = {"ts": datetime.now(timezone.utc).isoformat(), **self.context, "event": event, **fields}
        print(json.dumps(record, ensure_ascii=False))


# 7.4.d Silent failure 탐지 (8장이 이 함수를 import해서 사용)
def is_silent_failure(run_record: dict) -> bool:
    """응답은 정상으로 돌아왔지만 실제로는 실패한 케이스를 탐지.

    8장 ch08_tracing.py의 section_8_3_feedback이 이 함수를 호출한다.
    """
    user_input = run_record.get("user_input", "")
    final_answer = run_record.get("final_answer", "")
    tool_calls = run_record.get("tool_calls", [])

    # 데이터 조회 의도인데 도구 호출이 없음
    data_keywords = ["확인", "조회", "며칠", "얼마", "언제", "누구"]
    if any(k in user_input for k in data_keywords) and not tool_calls:
        return True

    # 기본 fallback 문구 감지
    fallback_phrases = ["죄송합니다", "알 수 없습니다", "확인할 수 없습니다", "다시 한 번"]
    if any(p in final_answer for p in fallback_phrases):
        return True

    return False


# 7.4.e Triage 체크리스트 — "이 실행이 비정상인가?" 빠른 판단
def is_anomalous(record: "ObservabilityRecord") -> tuple[bool, list[str]]:
    """장애 triage: 비정상 징후 목록을 반환."""
    reasons = []
    if record.total_latency_ms > LATENCY_BUDGET_MS["total"]:
        reasons.append(f"총 지연 초과: {record.total_latency_ms}ms > {LATENCY_BUDGET_MS['total']}ms")
    if record.tool_failure_count > 0:
        reasons.append(f"Tool 실패 {record.tool_failure_count}회")
    if record.is_silent_failure:
        reasons.append("silent failure 탐지")
    if record.error_category:
        reasons.append(f"에러 범주: {record.error_category}")
    if record.estimated_cost_usd > 0.10:
        reasons.append(f"비용 급증: ${record.estimated_cost_usd}")
    return (len(reasons) > 0, reasons)


def section_7_4_error_triage():
    """7.4 — 식별자 + 구조화 로깅 + silent failure 탐지 데모."""
    print("=" * 60)
    print("[7.4] 에러 트래킹 — 식별자 체계 + silent failure")
    print("=" * 60)

    # 식별자 생성
    request_id = new_request_id()
    thread_id = "park-manager-conv-3"
    run_id = new_run_id()

    logger = StructuredLogger(request_id, thread_id, run_id)

    print("\n[구조화 로그 예시]")
    logger.log("request_received", user_id="EMP001", message="박민수 연차 확인")
    logger.log("tool_call_start", tool="check_leave_balance")
    logger.log("tool_call_end", tool="check_leave_balance", success=True, latency_ms=45)
    logger.log("response_sent", status=200)

    # Silent failure 탐지 테스트
    print("\n[Silent failure 탐지]")
    test_records = [
        {
            "user_input": "박민수 연차 며칠 남았어?",
            "final_answer": "죄송합니다. 확인할 수 없습니다.",
            "tool_calls": [],
        },
        {
            "user_input": "안녕하세요",
            "final_answer": "안녕하세요! 무엇을 도와드릴까요?",
            "tool_calls": [],
        },
        {
            "user_input": "김철수 오늘 회의 알려줘",
            "final_answer": "김철수님의 오늘 회의는 10시 주간회의입니다.",
            "tool_calls": [{"name": "get_meeting_schedule"}],
        },
    ]

    for i, rec in enumerate(test_records, 1):
        silent = is_silent_failure(rec)
        marker = "SILENT" if silent else "OK    "
        print(f"  [{marker}] 테스트 {i}: silent={silent}")
        print(f"     input:  {rec['user_input']}")
        print(f"     answer: {rec['final_answer'][:50]}")

    print("\n→ 한계: 탐지 규칙은 키워드 기반이라 한국어/영어 혼용이나 우회 표현을 놓친다.")
    print("  → 8.3.3 LangSmith feedback + 10.2 LLM-as-Judge로 확장된다.")


# ============================================================
# 7.5 — ObservabilityRecord 통합 스키마 (8장이 의존)
# ============================================================

@dataclass
class ObservabilityRecord:
    """7장의 결론이자 8장의 출발점이 되는 통합 관측 스키마.

    8장 ch08_tracing.py는 이 dataclass를 import해서 사용한다.
    LangSmith가 자동 계측하는 필드는 주석으로 표시.
    """
    # 식별자 (7.4)
    trace_id: str
    run_id: str
    thread_id: str
    request_id: str
    user_id: str
    tenant_id: str = "techstart"

    # 비용 (7.1) — 8장에서 자동 수집
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    model_name: str = model

    # 지연 (7.2) — 8장에서 자동 수집
    started_at: Optional[datetime] = None
    ended_at: Optional[datetime] = None
    first_token_ms: Optional[int] = None
    total_latency_ms: int = 0
    step_latencies: dict = field(default_factory=dict)

    # 도구 품질 (7.3) — 8장에서 자동 수집
    tool_calls: list = field(default_factory=list)
    tool_success_count: int = 0
    tool_failure_count: int = 0

    # 에러 (7.4) — 수동 (LangSmith도 자동으로 못 함)
    error_category: Optional[str] = None
    error_message: Optional[str] = None
    is_silent_failure: bool = False


def section_7_5_observability_record():
    """7장 결론: 통합 스키마 생성과 triage 데모."""
    print("=" * 60)
    print("[7.5] ObservabilityRecord — 7장의 결론이자 8장의 출발점")
    print("=" * 60)

    # 정상 실행 기록
    normal = ObservabilityRecord(
        trace_id=new_trace_id(),
        run_id=new_run_id(),
        thread_id="park-manager-conv-3",
        request_id=new_request_id(),
        user_id="EMP001",
        prompt_tokens=180,
        completion_tokens=90,
        estimated_cost_usd=0.00125,
        total_latency_ms=1800,
        step_latencies={"route": 80, "llm_call": 1200, "tool_call": 200, "synthesize": 320},
        tool_success_count=2,
        tool_failure_count=0,
    )

    anomalous = ObservabilityRecord(
        trace_id=new_trace_id(),
        run_id=new_run_id(),
        thread_id="park-manager-conv-3",
        request_id=new_request_id(),
        user_id="EMP001",
        prompt_tokens=12_000,            # 비용 급증
        completion_tokens=800,
        estimated_cost_usd=0.032,
        total_latency_ms=8500,           # latency budget 초과
        step_latencies={"llm_call": 7200, "tool_call": 1100},
        tool_success_count=1,
        tool_failure_count=2,             # Tool 실패
        error_category=ErrorCategory.ROUTING.value,
        is_silent_failure=False,
    )

    for label, record in [("정상 실행", normal), ("비정상 실행", anomalous)]:
        print(f"\n[{label}]")
        is_anom, reasons = is_anomalous(record)
        if is_anom:
            print(f"  [비정상] 사유 {len(reasons)}개")
            for r in reasons:
                print(f"     - {r}")
        else:
            print(f"  [정상]")
        print(f"  비용:   ${record.estimated_cost_usd}")
        print(f"  지연:   {record.total_latency_ms}ms")
        print(f"  Tool:   성공 {record.tool_success_count}, 실패 {record.tool_failure_count}")
        if record.error_category:
            print(f"  에러:   {record.error_category}")

    print("\n→ 이 스키마의 거의 모든 필드는 8장에서 LangSmith가 자동으로 채운다.")
    print("  수작업으로 남아야 하는 것은 error_category와 is_silent_failure 두 개뿐이다.")


# ============================================================
# 메인 실행
# ============================================================

if __name__ == "__main__":
    sections = {
        "7.1-cost":    section_7_1_cost_tracking,
        "7.1-optim":   section_7_1_optimizations,
        "7.2-latency": section_7_2_latency_analysis,
        "7.3-tool":    section_7_3_tool_quality,
        "7.4-triage":  section_7_4_error_triage,
        "7.5-record":  section_7_5_observability_record,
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
        print("사용법: python ch07_diagnostics.py <섹션명>")
        print(f"사용 가능한 섹션: {', '.join(sections.keys())}")
        print("전체 실행: python ch07_diagnostics.py all")
