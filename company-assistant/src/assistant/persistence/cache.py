"""요약 캐시 (6.3절).

최근 요약은 유실되어도 다시 만들 수 있다. 그래서 PostgreSQL이 아니라
Redis에 둔다. 반대로 Redis가 빠르다는 이유로 체크포인트까지 맡기면,
캐시가 비워지는 날 대화가 사라진다. 어느 저장소에 두는지는 속도가 아니라
유실을 감당할 수 있는지로 정한다.

TTL을 두는 이유도 같다. 요약은 오래되면 틀린 맥락이 되므로, 지워지는 편이
남아 있는 편보다 안전하다.
"""

from ..config import settings

DEFAULT_TTL_SEC = 1800  # 30분


class SummaryCache:
    """스레드별 최근 요약을 담는 캐시.

    Redis가 없으면 프로세스 안의 사전으로 떨어진다. 동작은 같지만 서버가
    여러 대일 때 공유되지 않으므로 운영에서는 Redis가 필요하다.
    """

    def __init__(self, url: str | None = None, ttl_sec: int = DEFAULT_TTL_SEC):
        self.ttl_sec = ttl_sec
        self._client = None
        self._fallback: dict[str, str] = {}
        self.backend = "memory"

        # url=""은 "Redis를 쓰지 않는다"는 뜻이다. or 로 쓰면 설정값이
        # 되살아나 테스트에서 의도와 다른 백엔드에 붙는다
        url = settings.REDIS_URL if url is None else url
        if not url:
            return

        try:
            import redis
        except ImportError:
            return  # 선택 의존성

        try:
            client = redis.Redis.from_url(url, decode_responses=True)
            client.ping()  # 연결을 확인하고 나서 쓴다
            self._client = client
            self.backend = "redis"
        except Exception:
            # 도커를 띄우지 않았어도 캐시 없이 동작해야 한다
            self._client = None

    @staticmethod
    def _key(thread_id: str) -> str:
        return f"thread:{thread_id}:summary"

    def set_summary(self, thread_id: str, summary: str) -> None:
        if self._client is not None:
            self._client.set(self._key(thread_id), summary, ex=self.ttl_sec)
        else:
            self._fallback[self._key(thread_id)] = summary

    def get_summary(self, thread_id: str) -> str | None:
        if self._client is not None:
            return self._client.get(self._key(thread_id))
        return self._fallback.get(self._key(thread_id))

    def ttl(self, thread_id: str) -> int:
        """남은 수명(초). 인메모리 대체 구현은 만료를 흉내내지 않으므로 -1."""
        if self._client is not None:
            return self._client.ttl(self._key(thread_id))
        return -1

    def invalidate(self, thread_id: str) -> None:
        """요약이 틀렸다고 판단되면 지운다.

        캐시를 지울 방법이 없으면, 잘못된 맥락이 TTL이 끝날 때까지 계속
        주입된다.
        """
        if self._client is not None:
            self._client.delete(self._key(thread_id))
        else:
            self._fallback.pop(self._key(thread_id), None)


_cache: SummaryCache | None = None


def get_cache() -> SummaryCache:
    """프로세스 공용 캐시를 돌려준다."""
    global _cache
    if _cache is None:
        _cache = SummaryCache()
    return _cache


def reset_cache() -> None:
    """캐시 연결을 끊고 다시 만들 수 있게 한다.

    설정을 바꾼 뒤에도 이전 연결이 살아 있으면, 무엇에 붙어 있는지
    보고하는 값이 실제와 달라진다.
    """
    global _cache
    if _cache is not None and _cache._client is not None:
        _cache._client.close()
    _cache = None