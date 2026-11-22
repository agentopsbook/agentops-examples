"""API 계층 — 요청을 수락하고 실행 계층으로 넘긴다 (6.4절).

FastAPI는 선택 의존성이다. 설치하지 않아도 CLI와 테스트는 그대로 동작한다.

    uv sync --extra api
    uv run uvicorn assistant.api.server:app --reload
"""

from .runs import Run, RunRegistry

__all__ = ["Run", "RunRegistry"]
