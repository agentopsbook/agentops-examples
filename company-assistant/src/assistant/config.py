"""환경 변수 로딩과 설정 관리.

API 키처럼 환경마다 달라지는 값은 코드에 직접 쓰지 않고 .env 파일로 분리한다.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"


class Settings:
    """사내 비서 실행에 필요한 설정값."""

    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    OPENAI_BASE_URL: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    MODEL_NAME: str = os.getenv("MODEL_NAME", "gpt-4o-mini")
    TEMPERATURE: float = float(os.getenv("TEMPERATURE", "0.1"))
    COMPANY_NAME: str = os.getenv("COMPANY_NAME", "테크스타트")

    # 영속 계층 (선택) — 설정하지 않으면 인메모리로 동작한다
    DATABASE_URL: str = os.getenv("DATABASE_URL", "")
    REDIS_URL: str = os.getenv("REDIS_URL", "")

    # 관측 (선택) — 설정하지 않아도 모든 기능이 동작한다
    LANGSMITH_TRACING: bool = os.getenv("LANGSMITH_TRACING", "").lower() == "true"
    LANGSMITH_PROJECT: str = os.getenv("LANGSMITH_PROJECT", "company-assistant")

    def validate(self) -> None:
        """실행 전에 필수 설정이 채워졌는지 확인한다."""
        if not self.OPENAI_API_KEY:
            raise ValueError(
                "OPENAI_API_KEY가 설정되지 않았습니다. .env 파일을 확인해 주세요."
            )

    def load_company_rules(self) -> str:
        """사내 규정 전문을 읽어 온다."""
        return (DATA_DIR / "company_rules.txt").read_text(encoding="utf-8")


settings = Settings()
