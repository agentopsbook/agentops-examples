"""체크포인터와 스토어의 영속화 (6.3절).

인메모리 체크포인터는 프로세스가 재시작되면 상태가 모두 사라진다. 로드
밸런서 뒤에 서버를 여러 대 두면 다음 요청이 다른 서버로 가서 이전 대화를
이어 가지 못한다. 그래서 운영에서는 외부 저장소가 필요하다.

바꾸는 데 필요한 것은 체크포인터 객체 하나다. 그래프 코드는 손대지 않는다.
교체 지점을 한곳에 모아 두면 그게 가능해진다.
"""

from dataclasses import dataclass

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from ..config import settings

# 연결 풀은 프로세스 하나에 하나만 둔다. 요청마다 새로 열면
# 커넥션이 금방 바닥나고, 연결 비용이 지연으로 그대로 나타난다
_pool = None
_checkpointer = None
_store = None


@dataclass
class PersistenceBackend:
    """현재 어떤 저장소를 쓰는지."""

    checkpointer: str  # postgres | memory
    store: str  # postgres | memory
    cache: str  # redis | memory


# 연결 확인에 쓰는 제한 시간. 기본값(30초)을 그대로 쓰면 설정이 틀렸을 때
# 기동이 30초간 멈춘 뒤 실패한다. 빨리 포기하고 인메모리로 떨어지는 편이 낫다
CONNECT_TIMEOUT_SEC = 3.0


def _get_pool():
    """PostgreSQL 연결 풀을 만든다. 붙지 못하면 None을 돌려준다.

    자동 커밋을 켜는 이유는 체크포인터가 트랜잭션을 직접 관리하기
    때문이고, prepare_threshold를 0으로 두는 이유는 커넥션 풀 환경에서
    준비된 구문이 커넥션 간에 재사용되며 어긋나는 것을 막기 위해서다.

    풀 생성 자체는 연결하지 않는다. open(wait=True)로 실제로 붙는지
    확인해야 설정 오류가 여기서 드러난다. 확인하지 않으면 한참 뒤
    첫 질의에서 터진다.
    """
    global _pool
    if _pool is not None:
        return _pool
    if not settings.DATABASE_URL:
        return None

    try:
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool
    except ImportError:
        # 선택 의존성이므로 없는 것이 오류는 아니다
        return None

    pool = ConnectionPool(
        settings.DATABASE_URL,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        open=False,
        timeout=CONNECT_TIMEOUT_SEC,
    )
    try:
        pool.open(wait=True, timeout=CONNECT_TIMEOUT_SEC)
    except Exception:
        # 도커를 띄우지 않은 독자가 여기서 막히면 안 된다
        pool.close()
        return None

    _pool = pool
    return _pool


def get_checkpointer():
    """단기 상태(스레드별 대화)를 저장할 체크포인터를 돌려준다.

    setup()은 테이블이 없으면 만든다. 여러 번 호출해도 안전하므로
    기동할 때마다 불러 두면 배포 절차에서 마이그레이션이 빠지는 일이 없다.
    """
    global _checkpointer
    if _checkpointer is not None:
        return _checkpointer

    pool = _get_pool()
    if pool is None:
        _checkpointer = InMemorySaver()
        return _checkpointer

    from langgraph.checkpoint.postgres import PostgresSaver

    saver = PostgresSaver(pool)
    try:
        saver.setup()
    except Exception:
        # 붙기는 했지만 테이블을 만들 권한이 없는 경우가 있다
        _checkpointer = InMemorySaver()
        return _checkpointer

    _checkpointer = saver
    return _checkpointer


def get_store():
    """장기 기억(사용자별 선호·이력)을 저장할 스토어를 돌려준다.

    체크포인터와 스토어는 수명이 다르다. 대화는 끝나면 지워도 되지만
    "이 사용자는 요약을 선호한다"는 사실은 스레드가 바뀌어도 남아야 한다.
    """
    global _store
    if _store is not None:
        return _store

    pool = _get_pool()
    if pool is None:
        _store = InMemoryStore()
        return _store

    from langgraph.store.postgres import PostgresStore

    store = PostgresStore(pool)
    try:
        store.setup()
    except Exception:
        _store = InMemoryStore()
        return _store

    _store = store
    return _store


def describe_backend() -> PersistenceBackend:
    """지금 무엇에 붙어 있는지 알려준다.

    기동 로그에 한 줄 남겨 두면 "영속 설정을 했다고 생각했는데 인메모리로
    돌고 있었다"는 사고를 막을 수 있다.
    """
    from .cache import get_cache

    return PersistenceBackend(
        checkpointer="postgres" if _is_postgres(get_checkpointer()) else "memory",
        store="postgres" if _is_postgres(get_store()) else "memory",
        cache=get_cache().backend,
    )


def _is_postgres(obj) -> bool:
    return type(obj).__name__.startswith("Postgres")


def close_persistence() -> None:
    """연결을 모두 정리한다. 테스트와 종료 처리에서 쓴다.

    캐시까지 함께 끊어야 한다. 하나라도 남겨 두면 설정을 바꾼 뒤에도
    이전 연결이 살아 있어, describe_backend()가 실제와 다른 값을 보고한다.
    """
    global _pool, _checkpointer, _store
    from .cache import reset_cache

    if _pool is not None:
        _pool.close()
    _pool = _checkpointer = _store = None
    reset_cache()