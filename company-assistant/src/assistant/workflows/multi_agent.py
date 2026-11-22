"""멀티 에이전트 오케스트레이션 (6장).

하나의 요청을 작업 단위로 나누고, 도메인별 전문 에이전트에 위임한 뒤
결과를 종합한다. 에이전트 수를 늘리는 것이 목적이 아니라 책임의 경계를
나누는 것이 목적이다.

총괄 에이전트에 라우팅 판단을 전부 맡기지 않는다. 분류 기준이 명확한
요청은 규칙으로 처리하고, 모호한 경우에만 모델의 판단을 빌린다.
"""

from typing import Annotated

from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from ..data import COMPANY_POLICIES


class MultiAgentState(TypedDict):
    messages: Annotated[list, add_messages]
    user_request: str
    tasks: dict      # 총괄이 나눈 작업 — 전문가 이름 → 목표
    results: dict    # 전문가별 실행 결과
    final_answer: str


def split_tasks(user_request: str) -> dict:
    """요청을 전문가별 작업으로 나눈다.

    키워드 규칙이라 결과를 예측하기 쉽지만, 표현이 달라지면 놓칠 수 있다.
    실무에서는 규칙을 기본으로 두고 모호한 요청만 모델 분류로 보완한다.
    """
    tasks: dict = {}
    if any(k in user_request for k in ("일정", "회의실", "참석자", "캘린더", "회의")):
        tasks["calendar"] = {"goal": "일정 후보 및 회의실 추천"}
    if any(k in user_request for k in ("출장", "규정", "예산", "승인", "연차", "정책")):
        tasks["policy"] = {"goal": "규정/예산 적합성 검토"}
    if any(k in user_request for k in ("메일", "초안", "공지", "알림")):
        tasks["communication"] = {"goal": "안내 메시지 작성"}
    return tasks or {"general": {"goal": "일반 질의 응답"}}


# ── 전문 에이전트 ─────────────────────────────────────────────
# 여기서는 함수 하나로 두었다. 내부에 분기·재시도·승인이 생기면
# 각자를 서브그래프로 승격시킨다.


def calendar_specialist(task: dict, prior_results: dict | None = None) -> dict:
    """일정 조율과 회의실 추천을 맡는다."""
    return {
        "candidate_slots": ["화 14:00", "수 10:00"],
        "recommended_rooms": ["회의실 A", "대회의실"],
        "notes": "10인 이상 회의실 기준 충족",
    }


def policy_specialist(task: dict, prior_results: dict | None = None) -> dict:
    """규정과 예산 적합성을 검토한다."""
    return {
        "policy_risk": False,
        "notes": "현재 예산 기준과 출장 규정 충돌 없음",
        "relevant_policy": COMPANY_POLICIES.get("출장", ""),
    }


def communication_specialist(task: dict, prior_results: dict | None = None) -> dict:
    """앞선 전문가의 결과를 반영해 안내 메시지를 작성한다."""
    prior = prior_results or {}
    slot, room = "화 14:00", "회의실 A"
    if "calendar" in prior:
        slot = prior["calendar"]["candidate_slots"][0]
        room = prior["calendar"]["recommended_rooms"][0]
    return {
        "draft": (
            "안녕하세요, 다음 주 워크숍 관련 안내드립니다.\n"
            f"- 일정: {slot}\n"
            f"- 장소: {room}\n"
            "- 세부 의제는 추후 공유드리겠습니다."
        ),
        "channel": "#team-general",
    }


def general_specialist(task: dict, prior_results: dict | None = None) -> dict:
    """어느 도메인에도 속하지 않는 요청을 받는다."""
    return {"answer": "일반 질의에 대한 응답입니다."}


SPECIALISTS = {
    "calendar": calendar_specialist,
    "policy": policy_specialist,
    "communication": communication_specialist,
    "general": general_specialist,
}


# ── 노드 ──────────────────────────────────────────────────────


def supervisor_node(state: MultiAgentState) -> dict:
    """요청을 분석해 작업을 나눈다."""
    request = state["messages"][-1].content
    tasks = split_tasks(request)
    return {
        "user_request": request,
        "tasks": tasks,
        "messages": [AIMessage(content=f"[총괄] 작업 분할: {list(tasks.keys())}")],
    }


def execute_specialists_node(state: MultiAgentState) -> dict:
    """전문가를 차례로 실행하고 결과를 모은다.

    communication은 앞 결과를 참고해야 하므로 누적된 results를 함께 넘긴다.
    """
    results: dict = {}
    for name, info in state.get("tasks", {}).items():
        fn = SPECIALISTS.get(name)
        if fn is None:
            continue
        results[name] = fn(info, prior_results=results)
    return {
        "results": results,
        "messages": [AIMessage(content=f"[전문가] 실행 완료: {list(results.keys())}")],
    }


def synthesize_node(state: MultiAgentState) -> dict:
    """전문가 결과를 하나의 답변으로 묶는다."""
    r = state.get("results", {})
    lines = [f"요청: {state.get('user_request', '')}", "", "종합 결과:"]

    if "calendar" in r:
        lines.append(f"- 일정 후보: {', '.join(r['calendar']['candidate_slots'])}")
        lines.append(f"- 추천 회의실: {', '.join(r['calendar']['recommended_rooms'])}")
    if "policy" in r:
        risk = "있음" if r["policy"]["policy_risk"] else "없음"
        lines.append(f"- 정책 리스크: {risk}")
        lines.append(f"- 정책 메모: {r['policy']['notes']}")
    if "communication" in r:
        lines.append(f"- 발송 채널: {r['communication']['channel']}")
        lines.append("- 안내 초안:")
        lines += [f"  {ln}" for ln in r["communication"]["draft"].splitlines()]
    if "general" in r:
        lines.append(f"- {r['general']['answer']}")

    answer = "\n".join(lines)
    return {"final_answer": answer, "messages": [AIMessage(content=answer)]}


def build_multi_agent_graph():
    """요청 분해 → 전문가 실행 → 결과 종합으로 이어지는 그래프."""
    builder = StateGraph(MultiAgentState)
    builder.add_node("supervisor", supervisor_node)
    builder.add_node("specialists", execute_specialists_node)
    builder.add_node("synthesize", synthesize_node)
    builder.add_edge(START, "supervisor")
    builder.add_edge("supervisor", "specialists")
    builder.add_edge("specialists", "synthesize")
    builder.add_edge("synthesize", END)
    return builder.compile()