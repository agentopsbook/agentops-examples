"""LLM 인스턴스 팩토리.

모델 교체가 설정 한 줄로 끝나도록 생성 지점을 한곳에 모은다.
"""

from langchain_openai import ChatOpenAI

from .config import settings


def get_llm(temperature: float | None = None, **kwargs) -> ChatOpenAI:
    """설정값으로 채팅 모델을 만든다.

    도구 호출처럼 결정론적 동작이 필요한 곳은 temperature=0을 쓰고,
    자연스러운 표현이 필요한 곳만 값을 높인다.
    """
    return ChatOpenAI(
        model=settings.MODEL_NAME,
        temperature=settings.TEMPERATURE if temperature is None else temperature,
        **kwargs,
    )
