"""영속 계층 — 프로세스가 죽어도 남아야 하는 것을 가린다 (6.3~6.4절).

본문 6.3절은 저장소를 역할에 따라 나눈다. 유실되면 안 되는 상태는
PostgreSQL에, 다시 만들 수 있는 것은 Redis에 둔다. 이 디렉터리는 그 설계를
실제로 연결한 코드다.

설정하지 않아도 모든 기능이 그대로 동작한다. `DATABASE_URL`이 없으면
인메모리 체크포인터로, `REDIS_URL`이 없으면 프로세스 안의 사전으로 떨어진다.
없는 상태가 기본값이어야 독자가 도커를 띄우지 않고도 책을 따라갈 수 있다.
"""

from .cache import SummaryCache, get_cache, reset_cache
from .checkpointer import (
    PersistenceBackend,
    close_persistence,
    describe_backend,
    get_checkpointer,
    get_store,
)

__all__ = [
    "PersistenceBackend", "describe_backend",
    "get_checkpointer", "get_store", "close_persistence",
    "SummaryCache", "get_cache", "reset_cache",
]