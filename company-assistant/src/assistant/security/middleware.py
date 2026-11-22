"""가드레일을 에이전트에 붙이는 미들웨어 (11.1절).

가드레일을 요청 앞뒤를 감싸는 래퍼로 두면 첫 입력과 마지막 출력만 본다.
에이전트는 그 사이에서 모델을 여러 번 호출하므로, 도구 결과를 받아 다시
판단하는 중간 단계가 검사 밖으로 빠진다.

미들웨어로 붙이면 매 모델 호출마다 발동한다.
"""

from langchain.agents.middleware import after_model, before_model
from langchain_core.messages import AIMessage

from .guardrails import check_output_safety, detect_injection


@before_model(can_jump_to=["end"])
def input_guardrail(state, runtime):
    """인젝션이 걸리면 모델을 부르지 않고 끝낸다.

    차단이 모델 호출 전에 일어나므로 비용이 들지 않고 결과가 결정론적이다.
    """
    blocked, pattern = detect_injection(state["messages"][-1].content or "")
    if blocked:
        return {
            "jump_to": "end",
            "messages": [
                AIMessage(content=f"요청을 처리할 수 없습니다. (차단 패턴: {pattern})")
            ],
        }
    return None


@after_model
def output_guardrail(state, runtime):
    """민감 정보가 섞인 응답을 차단 메시지로 교체한다.

    같은 메시지 id로 돌려줘야 원래 응답을 덮어쓴다. 새 id를 쓰면 유출된
    응답이 대화 기록에 남는다.
    """
    msg = state["messages"][-1]
    is_safe, violations = check_output_safety(msg.content or "")
    if not is_safe:
        # 차단 사실은 관측 플랫폼에 기록해야 오탐을 추적할 수 있다
        return {
            "messages": [
                AIMessage(
                    content="[출력 가드레일] 민감정보가 감지되어 응답을 차단했습니다.",
                    id=msg.id,
                )
            ]
        }
    return None


GUARDRAIL_MIDDLEWARE = [input_guardrail, output_guardrail]
