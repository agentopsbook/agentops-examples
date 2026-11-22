"""런 상태 관리 (6.4절).

/chat이 즉시 응답하고 실행은 나중에 끝나므로, 그 사이의 상태를 어딘가
들고 있어야 한다. 이것이 없으면 사용자는 요청이 처리 중인지 실패한지
알 방법이 없다.

스레드와 런은 다른 단위다. 스레드는 하나의 대화를 식별하고 어떤 체크포인트를
이어받을지 정한다. 런은 그 스레드 안에서 일어난 개별 실행이다. 같은 대화에
후속 요청을 보내면 thread_id는 그대로이고 run_id만 새로 생긴다.
"""

import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional


@dataclass
class Run:
    """실행 한 건의 상태.

    status는 accepted → running → (completed | blocked | failed)로 옮겨 간다.
    차단은 실패가 아니다. 정책이 작동한 결과이므로 따로 구분한다.
    """

    run_id: str
    thread_id: str
    user_id: str
    tenant_id: str
    message: str
    status: str = "accepted"
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    finished_at: Optional[str] = None
    answer: Optional[str] = None
    reason: Optional[str] = None
    tool_calls: list[str] = field(default_factory=list)
    trace_id: Optional[str] = None
    cost_usd: float = 0.0
    latency_ms: int = 0


class RunRegistry:
    """런 상태를 보관한다.

    프로세스 메모리에 둔다. 서버를 여러 대 띄우면 공유되지 않으므로
    운영에서는 PostgreSQL이나 Redis로 옮겨야 한다. 대화 자체는 이미
    체크포인터가 영속화하므로, 여기서 잃는 것은 진행 상태뿐이다.
    """

    def __init__(self):
        self._runs: dict[str, Run] = {}
        # 백그라운드 작업과 요청 처리가 같은 사전을 건드린다
        self._lock = threading.Lock()
        self._seq = 0

    def create(self, thread_id: str, user_id: str, tenant_id: str, message: str) -> Run:
        with self._lock:
            self._seq += 1
            run = Run(
                run_id=f"run-{self._seq:06d}",
                thread_id=thread_id,
                user_id=user_id,
                tenant_id=tenant_id,
                message=message,
            )
            self._runs[run.run_id] = run
            return run

    def get(self, run_id: str) -> Run | None:
        with self._lock:
            return self._runs.get(run_id)

    def update(self, run_id: str, **fields) -> Run | None:
        with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                return None
            for key, value in fields.items():
                setattr(run, key, value)
            if run.status in ("completed", "blocked", "failed"):
                run.finished_at = datetime.now(timezone.utc).isoformat()
            return run

    def list_for_thread(self, thread_id: str) -> list[Run]:
        with self._lock:
            return [r for r in self._runs.values() if r.thread_id == thread_id]

    def next_thread_id(self) -> str:
        """새 대화의 스레드 식별자를 만든다."""
        with self._lock:
            self._seq += 1
            return f"thread-{self._seq:06d}"