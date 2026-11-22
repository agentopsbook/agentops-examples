"""감사 로그와 무결성 (12.1절).

트레이스는 "무엇이 실행됐는가"를 남긴다. 감사 로그는 "왜 그 결정이
허용됐는가"를 남긴다. 어떤 정책의 몇 번째 버전이 적용됐고 누가 승인했는지가
없으면, 사고 조사에서 "에이전트가 그렇게 판단했다"는 말밖에 할 수 없다.
"""

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Optional


@dataclass
class AuditLogEntry:
    """감사 로그 한 건."""

    timestamp: str
    event_type: str  # request / tool_call / approval / response / incident
    actor: str  # 요청자 또는 실행 주체
    action: str  # 무엇을 했는가
    resource: str  # 어떤 자원에 대해
    decision: str  # 허용 / 거절 / 승인 대기
    decision_basis: str  # 왜 그렇게 결정했는가
    policy_id: Optional[str] = None  # 적용된 정책과 버전
    approver: Optional[str] = None  # 사람 승인자
    request_id: Optional[str] = None  # 일반 로그와 잇는 열쇠
    trace_id: Optional[str] = None  # 기술 트레이스와 잇는 열쇠
    previous_hash: Optional[str] = None  # 바로 앞 기록의 해시


class AuditLogger:
    """기록을 해시로 이어 붙여 변조를 드러내는 로거.

    한 건을 고치면 그 뒤의 모든 해시가 어긋나므로, 조용히 바꿀 수 없다.
    실무에서는 WORM 스토리지나 외부 타임스탬프 서비스를 함께 쓴다.
    """

    def __init__(self):
        self.entries: list[AuditLogEntry] = []
        self._previous_hash = "genesis"

    def log(self, **fields) -> AuditLogEntry:
        entry = AuditLogEntry(
            timestamp=datetime.now().isoformat(),
            previous_hash=self._previous_hash,
            **fields,
        )
        self._previous_hash = self._hash(entry)
        self.entries.append(entry)
        return entry

    @staticmethod
    def _hash(entry: AuditLogEntry) -> str:
        payload = json.dumps(asdict(entry), ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def verify_integrity(self) -> tuple[bool, int]:
        """체인을 처음부터 다시 계산한다. (정상 여부, 어긋난 위치)"""
        previous_hash = "genesis"
        for i, entry in enumerate(self.entries):
            if entry.previous_hash != previous_hash:
                return False, i
            previous_hash = self._hash(entry)
        return True, -1
