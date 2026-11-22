"""영속 계층 테스트 (6.3~6.4절).

여기서 지켜야 할 것은 "PostgreSQL이 잘 동작하는가"가 아니라 **없어도
동작하는가**다. 독자가 도커를 띄우지 않고 책을 따라갈 수 있어야 하고,
운영에서도 저장소 장애가 전체 중단으로 번지지 않아야 한다.

외부 저장소가 떠 있을 때의 동작은 `main.py persist`로 확인한다.
"""

import assistant.persistence.checkpointer as cp_module
from assistant.persistence import SummaryCache, describe_backend, get_checkpointer, get_store
from assistant.workflows import build_leave_request_graph


def setup_function() -> None:
    """모듈 수준 캐시를 비워 테스트 간 상태가 새지 않게 한다."""
    cp_module.close_persistence()


teardown_function = setup_function


def test_falls_back_to_memory_without_database_url(monkeypatch):
    monkeypatch.setattr(cp_module.settings, "DATABASE_URL", "")
    assert type(get_checkpointer()).__name__ == "InMemorySaver"
    assert type(get_store()).__name__ == "InMemoryStore"


def test_unreachable_database_does_not_crash(monkeypatch):
    # 꺼져 있는 포트를 가리켜도 예외가 아니라 인메모리로 떨어져야 한다
    monkeypatch.setattr(
        cp_module.settings, "DATABASE_URL", "postgresql://nobody@127.0.0.1:1/none"
    )
    assert type(get_checkpointer()).__name__ == "InMemorySaver"


def test_checkpointer_is_reused(monkeypatch):
    # 요청마다 새로 만들면 커넥션이 바닥난다
    monkeypatch.setattr(cp_module.settings, "DATABASE_URL", "")
    assert get_checkpointer() is get_checkpointer()


def test_backend_reports_what_is_actually_in_use(monkeypatch):
    monkeypatch.setattr(cp_module.settings, "DATABASE_URL", "")
    monkeypatch.setattr(cp_module.settings, "REDIS_URL", "")
    backend = describe_backend()
    assert (backend.checkpointer, backend.store, backend.cache) == (
        "memory", "memory", "memory",
    )


def test_graph_runs_on_the_default_checkpointer(monkeypatch):
    """그래프 코드는 어느 저장소든 그대로 동작해야 한다."""
    monkeypatch.setattr(cp_module.settings, "DATABASE_URL", "")
    graph = build_leave_request_graph()
    config = {"configurable": {"thread_id": "test-persist"}}
    graph.invoke(
        {"messages": [], "employee_name": "최유진", "request_date": "2026-03-18",
         "retry_count": 0},
        config,
    )
    assert graph.get_state(config).values["employee_name"] == "최유진"


# ------------------------------------------------------------------ 캐시

def test_cache_round_trip_without_redis():
    cache = SummaryCache(url="")
    assert cache.backend == "memory"
    cache.set_summary("t-1", "출장 규정 문의")
    assert cache.get_summary("t-1") == "출장 규정 문의"


def test_unreachable_redis_falls_back_to_memory():
    cache = SummaryCache(url="redis://127.0.0.1:1/0")
    assert cache.backend == "memory"
    cache.set_summary("t-1", "요약")
    assert cache.get_summary("t-1") == "요약"


def test_missing_summary_returns_none():
    assert SummaryCache(url="").get_summary("없는-스레드") is None


def test_cache_can_be_invalidated():
    # 지울 방법이 없으면 틀린 맥락이 TTL이 끝날 때까지 주입된다
    cache = SummaryCache(url="")
    cache.set_summary("t-1", "틀린 요약")
    cache.invalidate("t-1")
    assert cache.get_summary("t-1") is None


def test_threads_do_not_share_summaries():
    cache = SummaryCache(url="")
    cache.set_summary("t-1", "A")
    cache.set_summary("t-2", "B")
    assert (cache.get_summary("t-1"), cache.get_summary("t-2")) == ("A", "B")