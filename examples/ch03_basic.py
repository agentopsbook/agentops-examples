"""
제3장. LangChain으로 사내 비서 개발 시작
============================================================
이 파일은 책 3장의 모든 샘플 코드를 실행 가능한 형태로 통합한 것입니다.

실행 전 필수:
  uv sync
  examples/.env 파일에 OPENAI_API_KEY 설정
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore", message="Core Pydantic V1")
from typing import Annotated

import tiktoken
from dotenv import load_dotenv
from typing_extensions import TypedDict

from langchain_openai import ChatOpenAI
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
    ToolMessage,
    trim_messages,
)
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

model = os.getenv("MODEL_NAME", "gpt-4o-mini")

# ============================================================
# 3.1 — 핵심 컴포넌트 기초
# ============================================================

def section_3_1_chatmodel():
    """ChatModel 기본 사용법"""
    llm = ChatOpenAI(model=model, temperature=0.1)
    response = llm.invoke("안녕하세요, 오늘 일정을 알려주세요.")
    print(response.content)


def section_3_1_lcel_pipeline():
    """LCEL 파이프라인 예제"""
    prompt = ChatPromptTemplate.from_messages([
        ("system", "당신은 테크스타트의 사내 비서입니다."),
        ("human", "{question}")
    ])
    llm = ChatOpenAI(model=model, temperature=0.1)
    parser = StrOutputParser()

    chain = prompt | llm | parser

    answer = chain.invoke({"question": "점심 메뉴 추천해줘"})
    print(answer)


# ============================================================
# 3.2 — 환경 구성과 기초 실습
# ============================================================

def section_3_2_first_chat():
    """첫 번째 대화 — ChatOpenAI 기본 사용"""
    llm = ChatOpenAI(model=model, temperature=0.1)

    messages = [
        SystemMessage(
            content="당신은 테크스타트의 사내 비서입니다. "
                    "직원들의 질문에 정확하고 친절하게 답변합니다."
        ),
        HumanMessage(content="안녕하세요! 저는 신입사원 김민수입니다."),
    ]

    response = llm.invoke(messages)

    print(f"[비서] {response.content}")
    print(f"모델: {response.response_metadata.get('model_name', 'N/A')}")
    print(f"토큰 사용량: {response.usage_metadata}")


COMPANY_RULES = """
테크스타트 사내 규정 (2026년 개정판)

[근무 시간]
- 기본 근무 시간: 오전 9시 ~ 오후 6시 (8시간)
- 유연 근무제: 오전 8시 ~ 오전 10시 사이 출근 가능
- 점심시간: 오후 12시 ~ 오후 1시 (1시간)
- 야근 시 저녁 식대 15,000원 지원 (오후 8시 이후)

[휴가]
- 연차: 입사 1년 미만 월 1일, 1년 이상 15일/년
- 경조사 휴가: 본인 결혼 5일, 자녀 결혼 1일, 부모/배우자 사망 5일, 형제자매 사망 3일, 배우자 출산 10일
- 병가: 연 60일 (유급), 진단서 필요
- 연차 신청: 최소 3일 전 팀장 승인 필요

[재택근무]
- 주 2회까지 재택근무 가능
- 신청: HR 포털에서 전일까지
- 09:00, 13:00, 18:00에 메신저 상태 업데이트 필수

[경비 처리]
- 법인카드 사용 원칙 (10만원 이상 사전 승인)
- 출장비: 교통비 실비, 숙박 1박 15만원 한도, 식비 1일 5만원

[교육/자기개발]
- 연간 교육비 지원: 100만원
- 외부 컨퍼런스: 팀장 승인 후 연 2회
- 사내 스터디 그룹: 월 활동비 10만원 지원 (3인 이상)
"""


def section_3_2_qa_prototype():
    """사내 규정 Q&A 프로토타입"""
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "당신은 {company_name}의 사내 비서입니다.\n\n"
         "## 역할\n"
         "- 직원들의 사내 규정 관련 질문에 답변합니다.\n"
         "- 아래 제공된 사내 규정을 기반으로만 답변합니다.\n"
         "- 규정에 없는 내용은 'HR팀(hr@techstart.co.kr)에 문의해 주세요.'라고 안내합니다.\n\n"
         "## 사내 규정\n{company_rules}"),
        ("human", "{question}"),
    ])

    llm = ChatOpenAI(model=model, temperature=0.1)
    parser = StrOutputParser()

    prompt = prompt.partial(company_name="테크스타트", company_rules=COMPANY_RULES)
    qa_chain = prompt | llm | parser

    questions = [
        "경조사 휴가는 며칠인가요?",
        "재택근무 할 때 지켜야 할 규칙이 있나요?",
        "회사에서 반려동물 데려올 수 있나요?",
    ]

    for q in questions:
        answer = qa_chain.invoke({"question": q})
        print(f"Q: {q}")
        print(f"A: {answer}")
        print("-" * 60)


def section_3_2_streaming():
    """스트리밍 출력"""
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "당신은 테크스타트의 사내 비서입니다.\n"
         "사내 규정:\n{company_rules}"),
        ("human", "{question}"),
    ])

    llm = ChatOpenAI(model=model, temperature=0.1)
    parser = StrOutputParser()

    prompt = prompt.partial(company_rules=COMPANY_RULES)
    qa_chain = prompt | llm | parser

    sys.stdout.write("[비서] ")
    for chunk in qa_chain.stream({"question": "재택근무 규칙 알려줘"}):
        sys.stdout.write(chunk)
        sys.stdout.flush()
    print("\n")


# ============================================================
# 3.3 — 첫 번째 사내 비서 에이전트 구현
# ============================================================

# ── Mock 데이터 ──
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
def check_leave_balance(employee_name: str) -> str:
    """직원의 연차 잔여일을 조회합니다.

    특정 직원의 남은 연차가 며칠인지 확인할 때 사용합니다.
    employee_name에는 직원 이름을 입력합니다.
    예: '김철수', '이영희'
    """
    if employee_name in LEAVE_BALANCE:
        info = LEAVE_BALANCE[employee_name]
        return (
            f"{employee_name}님의 연차 현황: "
            f"총 {info['총_연차']}일 중 {info['사용']}일 사용, "
            f"잔여 {info['잔여']}일"
        )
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
    if not meetings:
        return f"{employee_name}님은 오늘 예정된 회의가 없습니다."

    lines = [f"{employee_name}님의 오늘 회의 일정:"]
    for m in meetings:
        lines.append(f"  - {m['시간']} | {m['제목']} | {m['장소']}")
    return "\n".join(lines)


def section_3_3_agent():
    """첫 번째 에이전트 생성 및 테스트"""
    llm = ChatOpenAI(model=model, temperature=0)

    tools = [search_company_policy, check_leave_balance, get_meeting_schedule]

    system_prompt = (
        "당신은 친절하고 정확한 사내 비서 AI입니다. "
        "직원들의 사내 규정, 연차, 회의 일정 관련 질문에 답변합니다. "
        "반드시 제공된 도구를 사용하여 정확한 정보를 확인한 후 답변하세요. "
        "도구를 통해 확인되지 않은 정보는 추측하지 마세요. "
        "답변은 한국어로, 간결하고 명확하게 작성합니다."
    )

    agent = create_agent(model=llm, tools=tools, system_prompt=system_prompt)

    # 테스트 1: 사내 규정 검색
    print("=" * 60)
    print("[테스트 1] 사내 규정 검색")
    print("=" * 60)
    response = agent.invoke(
        {"messages": [{"role": "user", "content": "우리 회사 연차 정책이 어떻게 되나요?"}]}
    )
    print(response["messages"][-1].content)
    print()

    # 테스트 2: 연차 잔여일 조회
    print("=" * 60)
    print("[테스트 2] 연차 잔여일 조회")
    print("=" * 60)
    response = agent.invoke(
        {"messages": [{"role": "user", "content": "김철수의 연차가 며칠 남았나요?"}]}
    )
    print(response["messages"][-1].content)
    print()

    # 테스트 3: 회의 일정 조회
    print("=" * 60)
    print("[테스트 3] 회의 일정 조회")
    print("=" * 60)
    response = agent.invoke(
        {"messages": [{"role": "user", "content": "이영희의 오늘 회의 일정 알려줘"}]}
    )
    print(response["messages"][-1].content)
    print()

    # 테스트 4: 멀티 Tool 호출
    print("=" * 60)
    print("[테스트 4] 멀티 Tool 호출")
    print("=" * 60)
    response = agent.invoke(
        {"messages": [{
            "role": "user",
            "content": "박민수가 연차 3일 쓰고 싶대. 남은 연차 확인하고 연차 신청 규정도 알려줘.",
        }]}
    )
    print(response["messages"][-1].content)
    print()

    # 실행 흐름 분석
    print("=" * 60)
    print("[실행 흐름 분석]")
    print("=" * 60)
    for i, msg in enumerate(response["messages"]):
        print(f"── [{i}] {type(msg).__name__} ──")

        if isinstance(msg, HumanMessage):
            print(f"  사용자: {msg.content}")
        elif isinstance(msg, AIMessage):
            if msg.tool_calls:
                print("  에이전트 판단: 도구 호출 필요")
                for tc in msg.tool_calls:
                    print(f"    → {tc['name']}({tc['args']})")
            else:
                print(f"  최종 응답: {msg.content[:80]}...")
        elif isinstance(msg, ToolMessage):
            print(f"  도구 결과 ({msg.name}): {msg.content[:80]}...")
        print()


# ============================================================
# 3.4 — 상태(State)와 컨텍스트(Context)의 생명주기
# ============================================================

def count_tokens(messages: list[dict], model: str = model) -> int:
    """메시지 리스트의 총 토큰 수를 계산한다."""
    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        encoding = tiktoken.get_encoding("cl100k_base")
    total = 0
    for msg in messages:
        total += len(encoding.encode(msg.get("role", "")))
        total += len(encoding.encode(msg.get("content", "")))
        total += 4
    return total


def section_3_4_token_counting():
    """토큰 카운팅 시뮬레이션"""
    sample_messages = []
    for i in range(50):
        sample_messages.append({
            "role": "user",
            "content": f"사내 규정 {i+1}번 항목에 대해 자세히 알려줘."
        })
        sample_messages.append({
            "role": "assistant",
            "content": f"규정 {i+1}번 항목은 다음과 같습니다. "
                       f"해당 규정은 2024년에 개정되었으며, 모든 직원에게 적용됩니다."
        })

        if (i + 1) % 10 == 0:
            tokens = count_tokens(sample_messages)
            print(f"대화 {i+1}턴: {tokens:,} 토큰 (예상 비용: ${tokens * 0.0000025:.4f})")


class State(TypedDict):
    messages: Annotated[list, add_messages]


def section_3_4_stateful_agent():
    """대화가 이어지는 사내 비서 (체크포인터 적용) — 3.3절 도구를 그대로 재사용"""
    tools_34 = [search_company_policy, check_leave_balance, get_meeting_schedule]

    llm = ChatOpenAI(model=model, temperature=0)
    llm_with_tools = llm.bind_tools(tools_34)

    def assistant_node(state: State) -> dict:
        system_message = {
            "role": "system",
            "content": (
                "당신은 친절한 사내 비서 AI입니다. "
                "직원들의 연차, 사내 규정, 회의 일정에 대한 질문에 답변합니다. "
                "이전 대화 맥락을 활용하여 자연스럽게 응답하세요."
            ),
        }
        response = llm_with_tools.invoke([system_message] + state["messages"])
        return {"messages": [response]}

    # 대화가 길어질 때 쓰는 변형 — trim_messages로 LLM에 넘기는 프롬프트 크기만 줄인다.
    # 체크포인터의 원본 히스토리는 그대로 유지된다. (본문 3.4)
    def assistant_with_trimming(state: State) -> dict:
        """토큰 제한을 고려하여 메시지를 트리밍한 뒤 LLM을 호출한다."""
        system_message = {"role": "system", "content": "당신은 친절한 사내 비서 AI입니다."}
        trimmed = trim_messages(
            state["messages"],
            max_tokens=4000,
            strategy="last",
            token_counter=ChatOpenAI(model=model),
            start_on="human",
            include_system=True,
        )
        response = llm_with_tools.invoke([system_message] + trimmed)
        return {"messages": [response]}

    # 기본 데모는 assistant_node를 사용한다. 긴 대화에서는 위 assistant_with_trimming으로 교체하면 된다.
    graph_builder = StateGraph(State)
    graph_builder.add_node("assistant", assistant_node)
    graph_builder.add_node("tools", ToolNode(tools_34))
    graph_builder.add_edge(START, "assistant")
    graph_builder.add_conditional_edges("assistant", tools_condition)
    graph_builder.add_edge("tools", "assistant")

    memory = MemorySaver()
    graph = graph_builder.compile(checkpointer=memory)

    def chat(message: str, thread_id: str = "default") -> str:
        config = {"configurable": {"thread_id": thread_id}}
        result = graph.invoke(
            {"messages": [HumanMessage(content=message)]},
            config=config,
        )
        return result["messages"][-1].content

    # 세션 1: 김철수
    print("=" * 60)
    print("[세션 1 - 김철수]")
    print("=" * 60)

    response = chat("김철수 남은 연차 알려줘.", thread_id="session-kim")
    print(f"비서: {response}\n")

    response = chat("그럼 연차 신청은 며칠 전에 해야 해?", thread_id="session-kim")
    print(f"비서: {response}\n")

    # 세션 2: 이영희 (별도 세션)
    print("=" * 60)
    print("[세션 2 - 이영희]")
    print("=" * 60)

    response = chat("이영희 오늘 회의 일정 확인해줘.", thread_id="session-lee")
    print(f"비서: {response}\n")

    # 세션 1 복귀
    print("=" * 60)
    print("[세션 1 복귀 - 김철수]")
    print("=" * 60)

    response = chat("그럼 아까 조회한 내 잔여 연차로 다음 주에 3일 신청할 수 있어?", thread_id="session-kim")
    print(f"비서: {response}\n")


# ============================================================
# 메인 실행
# ============================================================

if __name__ == "__main__":
    sections = {
        "3.1-chatmodel": section_3_1_chatmodel,
        "3.1-lcel": section_3_1_lcel_pipeline,
        "3.2-first-chat": section_3_2_first_chat,
        "3.2-qa": section_3_2_qa_prototype,
        "3.2-stream": section_3_2_streaming,
        "3.3-agent": section_3_3_agent,
        "3.4-tokens": section_3_4_token_counting,
        "3.4-stateful": section_3_4_stateful_agent,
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
                func()
        else:
            print(f"사용 가능한 섹션: {', '.join(sections.keys())}")
            print("전체 실행: python ch03_basic.py all")
    else:
        print("사용법: python ch03_basic.py <섹션명>")
        print(f"사용 가능한 섹션: {', '.join(sections.keys())}")
        print("전체 실행: python ch03_basic.py all")
