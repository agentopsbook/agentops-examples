"""관측 플랫폼 연동 (8장).

7장에서 손으로 만든 계측 장치를 플랫폼이 대신 수집하게 한다. 비즈니스
로직은 그대로 두고 계측만 덧붙이는 것이 핵심이다. 관측은 실행 과정 위에
얹는 계층이지, 코드 안에 뒤섞이는 것이 아니다.

데이터를 외부로 보낼 수 있으면 랭스미스를, 폐쇄망이면 MLflow를 쓴다.
둘 다 설정하지 않아도 모든 기능은 그대로 동작한다.
"""

import os

from ..config import settings


def configure_tracing(project: str | None = None) -> str:
    """환경 변수를 보고 사용할 관측 트랙을 정한다.

    돌려주는 값은 'langsmith' | 'mlflow' | 'none' 중 하나다.
    """
    if settings.LANGSMITH_TRACING and os.getenv("LANGSMITH_API_KEY"):
        os.environ.setdefault("LANGSMITH_PROJECT", project or settings.LANGSMITH_PROJECT)
        return "langsmith"

    if os.getenv("MLFLOW_TRACKING_URI"):
        try:
            import mlflow

            mlflow.set_experiment(project or settings.LANGSMITH_PROJECT)
            mlflow.langchain.autolog()
            return "mlflow"
        except ImportError:
            return "none"

    return "none"


def trace_metadata(
    user_id: str,
    thread_id: str,
    request_id: str,
    tenant_id: str = "techstart",
    **extra,
) -> dict:
    """실행에 붙일 메타데이터를 만든다.

    버전 정보를 함께 남겨야 "이 버전에서만 생긴 문제"를 찾을 수 있다.
    트레이스가 남아 있는 것과 같은 실행을 재현할 수 있는 것은 다른 문제다.
    """
    return {
        "configurable": {"thread_id": thread_id},
        "metadata": {
            "user_id": user_id,
            "tenant_id": tenant_id,
            "request_id": request_id,
            "assistant_version": "1.0.0",
            "model_name": settings.MODEL_NAME,
            **extra,
        },
    }