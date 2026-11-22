"""관측 스키마와 식별자 (7장).

하나의 실행을 나중에 다시 설명하려면 무엇을 남겨야 하는가. 이 모듈은 그
최소 기록 단위를 정의한다. 8장에서 관측 플랫폼을 붙이면 대부분의 필드는
자동으로 채워지지만, 비즈니스 의미가 섞인 판단은 여전히 직접 기록해야 한다.
"""

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from ..config import settings


class ErrorCategory(str, Enum):
    """장애를 여섯 범주로 나눈다. 범주가 정해져야 담당과 조치가 결정된다."""

    ROUTING = "routing_error"                    # 잘못된 전문가로 전달
    TOOL_SELECTION = "tool_selection_error"      # 잘못된 도구 선택
    TOOL_EXECUTION = "tool_execution_error"      # 도구 호출 자체가 실패
    MEMORY_MISS = "memory_miss"                  # 오래된 기억 주입, 상태 오염
    SILENT_DEGRADATION = "silent_degradation"    # 정상처럼 보이나 실패
    INFRA_FAILURE = "infra_failure"              # 큐 적체, 타임아웃


def new_request_id() -> str:
    """HTTP 요청 하나를 식별한다."""
    return f"req-{uuid.uuid4().hex[:12]}"


def new_run_id() -> str:
    """에이전트 실행 한 번을 식별한다. 재시도하면 새로 발급한다."""
    return f"run-{uuid.uuid4().hex[:12]}"


def new_trace_id() -> str:
    """하위 호출들을 하나의 흐름으로 묶는다."""
    return f"trc-{uuid.uuid4().hex[:12]}"


@dataclass
class ObservabilityRecord:
    """한 번의 실행에서 남겨야 하는 최소 정보.

    7장의 네 진단 축(비용·지연·도구 품질·오류)이 하나의 구조로 모인다.
    8장의 관측 플랫폼은 이 필드들을 자동으로 수집하는 역할을 한다.
    """

    # 식별자 — 흩어진 기록을 하나로 잇는 열쇠
    trace_id: str
    run_id: str
    thread_id: str
    request_id: str
    user_id: str
    tenant_id: str = "techstart"

    # 비용
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    model_name: str = field(default_factory=lambda: settings.MODEL_NAME)

    # 지연
    started_at: Optional[datetime] = None
    ended_at: Optional[datetime] = None
    first_token_ms: Optional[int] = None
    total_latency_ms: int = 0
    step_latencies: dict = field(default_factory=dict)

    # 도구 품질
    tool_calls: list = field(default_factory=list)
    tool_success_count: int = 0
    tool_failure_count: int = 0

    # 오류 — 관측 플랫폼도 자동으로는 채우지 못한다.
    # 정책 가드레일의 오탐인지 조용한 실패인지는 비즈니스 맥락이 있어야 안다
    error_category: Optional[str] = None
    error_message: Optional[str] = None
    is_silent_failure: bool = False


class StructuredLogger:
    """식별자가 자동으로 붙는 로거.

    로그를 많이 남기는 것보다, 흩어진 로그를 언제든 하나로 모을 수 있는
    일관된 식별자를 함께 기록하는 쪽이 중요하다.
    실무에서는 structlog이나 loguru로 같은 일을 한다.
    """

    def __init__(self, request_id: str, thread_id: str, run_id: str):
        self.context = {
            "request_id": request_id,
            "thread_id": thread_id,
            "run_id": run_id,
        }

    def log(self, event: str, **fields) -> None:
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            **self.context,
            "event": event,
            **fields,
        }
        print(json.dumps(record, ensure_ascii=False))