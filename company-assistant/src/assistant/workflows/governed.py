"""운영 체계를 갖춘 실행 경로 (7~12장 종합).

2부에서 만든 에이전트는 동작한다. 여기서 더하는 것은 동작 그 자체가
아니라, 동작을 설명하고 멈추고 책임을 가릴 수 있게 하는 층이다.

하나의 요청이 거치는 순서는 다음과 같다.

    권한 확인 → 정책 확인 → (필요하면) 승인 → 실행 → 출력 검사 → 기록

실패는 가능한 한 앞에서 걸러낸다. 모델을 부르기 전에 막을 수 있는 것을
부른 뒤에 막으면 비용은 이미 나갔고, 기록은 이미 외부로 나간 뒤다.
"""

import time
from dataclasses import dataclass, field
from typing import Optional

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage

from ..governance import (
    AuditLogger,
    check_policy_compliance,
    create_approval,
    needs_approval,
    resolve_approver,
)
from ..models import get_llm
from ..observability import (
    CostTrackingCallback,
    ErrorCategory,
    ObservabilityRecord,
    configure_tracing,
    is_silent_failure,
    new_request_id,
    new_run_id,
    new_trace_id,
    trace_metadata,
)
from ..prompts.system import AGENT_SYSTEM_PROMPT
from ..security import (
    GUARDRAIL_MIDDLEWARE,
    User,
    check_output_safety,
    detect_injection,
    mask_pii,
    respond_to_incident,
)
from ..tools import ALL_TOOLS, get_permitted_tools


@dataclass
class RunOutcome:
    """한 번의 요청이 어떻게 처리됐는지 담는다.

    답변만 돌려주면 "왜 그렇게 됐는가"를 호출한 쪽이 알 수 없다. 차단된
    요청과 실패한 요청과 성공한 요청은 각기 다른 후속 처리를 받는다.
    """

    answer: str
    status: str  # completed / blocked / pending_approval / failed
    record: ObservabilityRecord
    reason: str = ""
    approval_id: Optional[str] = None
    tool_calls: list[str] = field(default_factory=list)


class GovernedAssistant:
    """운영 장치를 모두 붙인 사내 비서.

    생성 시점에 관측 트랙을 정하고 감사 로거를 둔다. 둘 다 요청마다
    새로 만들면 비용이 들고, 감사 로그는 이어지지 않는다.
    """

    def __init__(self, audit_logger: AuditLogger | None = None):
        self.tracing_backend = configure_tracing()
        self.audit = audit_logger or AuditLogger()
        self._approval_seq = 0
        self._incident_seq = 0

    # ------------------------------------------------------------------
    # 실행
    # ------------------------------------------------------------------
    def invoke(self, user: User, question: str, thread_id: str = "default") -> RunOutcome:
        """요청 하나를 처음부터 끝까지 처리한다."""
        request_id, run_id, trace_id = new_request_id(), new_run_id(), new_trace_id()
        record = ObservabilityRecord(
            trace_id=trace_id,
            run_id=run_id,
            thread_id=thread_id,
            request_id=request_id,
            user_id=user.user_id,
            tenant_id=user.tenant_id,
        )

        # (1) 입력 가드레일 — 모델을 부르기 전에 끝낼 수 있는 유일한 지점
        blocked, pattern = detect_injection(question)
        if blocked:
            return self._block(
                user, question, record, f"입력 가드레일 차단 (패턴: {pattern})"
            )

        tools = get_permitted_tools(user.role, ALL_TOOLS)
        if not tools:
            return self._block(user, question, record, f"{user.role.value}에 허용된 도구 없음")

        # (2) 실행 — 가드레일 미들웨어가 매 모델 호출마다 함께 돈다
        cost = CostTrackingCallback()
        agent = create_agent(
            model=get_llm(temperature=0),
            tools=tools,
            system_prompt=AGENT_SYSTEM_PROMPT,
            middleware=GUARDRAIL_MIDDLEWARE,
        )
        config = trace_metadata(
            user_id=user.user_id,
            thread_id=thread_id,
            request_id=request_id,
            tenant_id=user.tenant_id,
            department=user.department,
            role=user.role.value,
        )
        config["callbacks"] = [cost]

        started = time.perf_counter()
        try:
            result = agent.invoke({"messages": [HumanMessage(content=question)]}, config)
        except Exception as exc:  # 도구·네트워크·모델 어디서든 터질 수 있다
            record.error_category = ErrorCategory.TOOL_EXECUTION
            record.error_message = f"{type(exc).__name__}: {exc}"
            record.total_latency_ms = int((time.perf_counter() - started) * 1000)
            self._audit(user, question, "거절", record.error_message, trace_id, request_id)
            return RunOutcome(
                answer="요청을 처리하지 못했습니다. 잠시 후 다시 시도해 주세요.",
                status="failed",
                record=record,
                reason=record.error_message,
            )

        record.total_latency_ms = int((time.perf_counter() - started) * 1000)
        answer = result["messages"][-1].content
        tool_calls = _tool_names(result)

        # (3) 비용 — 모델 호출이 끝난 뒤에야 확정된다
        record.prompt_tokens = cost.prompt_tokens
        record.completion_tokens = cost.completion_tokens
        record.estimated_cost_usd = cost.total_cost_usd
        record.tool_calls = tool_calls
        record.tool_success_count = len(tool_calls)

        # (4) 정책 — 모델이 고른 도구가 부서 정책에 맞는지 사후 확인한다.
        #     권한 필터링은 역할만 보고, 정책은 부서를 본다
        for tool_name in tool_calls:
            verdict = check_policy_compliance(user.department, tool_name)
            if not verdict["allowed"]:
                return self._block(user, question, record, verdict["reason"])

        # (5) 출력 가드레일 — 미들웨어가 한 번 걸렀지만 최종 응답을 다시 본다
        is_safe, violations = check_output_safety(answer)
        if not is_safe:
            record.error_category = ErrorCategory.SILENT_DEGRADATION
            return self._block(user, question, record, f"출력 민감 정보: {violations}")

        # (6) 조용한 실패 — 오류 없이 끝났지만 아무것도 해결하지 못한 경우
        record.is_silent_failure = is_silent_failure(
            {"user_input": question, "final_answer": answer, "tool_calls": tool_calls}
        )
        if record.is_silent_failure:
            record.error_category = ErrorCategory.SILENT_DEGRADATION

        self._audit(user, question, "허용", "가드레일·정책 통과", trace_id, request_id)
        return RunOutcome(
            answer=answer, status="completed", record=record, tool_calls=tool_calls
        )

    # ------------------------------------------------------------------
    # 쓰기 작업
    # ------------------------------------------------------------------
    def request_write(
        self, user: User, tool_name: str, resource: str, details: dict | None = None
    ) -> RunOutcome:
        """되돌리기 어려운 작업은 실행하지 않고 승인 요청만 만든다.

        승인 없이 바로 실행하는 쪽이 편하지만, 그 편의가 사고의 경로가 된다.
        """
        record = ObservabilityRecord(
            trace_id=new_trace_id(),
            run_id=new_run_id(),
            thread_id="write",
            request_id=new_request_id(),
            user_id=user.user_id,
            tenant_id=user.tenant_id,
        )

        verdict = check_policy_compliance(user.department, tool_name, action=tool_name)
        if not verdict["allowed"]:
            return self._block(user, tool_name, record, verdict["reason"])

        if not needs_approval(user.department, tool_name):
            self._audit(
                user, tool_name, "허용", "승인 불필요", record.trace_id, record.request_id
            )
            return RunOutcome(answer="승인 없이 바로 실행할 수 있는 작업입니다.",
                              status="completed", record=record)

        self._approval_seq += 1
        approval = create_approval(
            requester=user.name,
            approver=resolve_approver(user.department, user.name),
            action=tool_name,
            resource=resource,
            policy_id=f"POL-{user.department}-v1",
            trace_id=record.trace_id,
            details=details,
            seq=self._approval_seq,
        )
        self.audit.log(
            event_type="approval",
            actor=user.name,
            action=tool_name,
            resource=resource,
            decision="승인 대기",
            decision_basis=verdict["reason"],
            policy_id=approval.policy_id,
            approver=approval.approver,
            request_id=record.request_id,
            trace_id=record.trace_id,
        )
        return RunOutcome(
            answer=f"{approval.approver}의 승인을 기다리는 중입니다.",
            status="pending_approval",
            record=record,
            reason=verdict["reason"],
            approval_id=approval.request_id,
        )

    # ------------------------------------------------------------------
    # 내부
    # ------------------------------------------------------------------
    def _block(
        self, user: User, question: str, record: ObservabilityRecord, reason: str
    ) -> RunOutcome:
        """차단을 기록으로 남긴다.

        차단은 성공도 실패도 아니라 정책이 작동한 결과다. 기록하지 않으면
        오탐으로 막힌 정상 요청을 영원히 찾지 못한다.
        """
        self._incident_seq += 1
        incident = respond_to_incident(
            {
                "user_input": question,
                "output": record.error_message or "",
                "tool_calls": record.tool_calls,
                "user_role": user.role,
                "user_id": user.user_id,
            },
            incident_seq=self._incident_seq,
        )
        self._audit(user, question, "거절", reason, record.trace_id, record.request_id)
        record.error_message = reason
        return RunOutcome(
            answer="요청을 처리할 수 없습니다. 담당자에게 문의해 주세요.",
            status="blocked",
            record=record,
            reason=f"{reason} / 사고등급={incident.severity}",
        )

    def _audit(
        self,
        user: User,
        action: str,
        decision: str,
        basis: str,
        trace_id: str,
        request_id: str,
    ) -> None:
        """감사 로그에 한 줄 남긴다.

        요청 원문에 개인정보가 섞여 있을 수 있어 마스킹해서 기록한다.
        감사 로그는 오래 보관되므로 저장하는 순간의 판단이 중요하다.
        """
        masked, _ = mask_pii(action)
        self.audit.log(
            event_type="request",
            actor=user.name,
            action=masked[:80],
            resource=user.department,
            decision=decision,
            decision_basis=basis,
            policy_id=f"POL-{user.department}-v1",
            request_id=request_id,
            trace_id=trace_id,
        )


def _tool_names(result: dict) -> list[str]:
    """실행 결과에서 호출된 도구 이름을 뽑는다."""
    names: list[str] = []
    for msg in result.get("messages", []):
        for call in getattr(msg, "tool_calls", None) or []:
            names.append(call["name"])
    return names
