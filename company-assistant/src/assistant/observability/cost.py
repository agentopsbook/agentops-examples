"""토큰과 비용 계측 (7.1절).

에이전트의 비용은 모델 단가가 아니라 실행 구조에서 갈린다. 한 번의 요청이
내부에서 몇 번의 모델 호출로 퍼지는지, 매번 얼마나 긴 컨텍스트를 다시
주입하는지가 청구서를 결정한다. 그래서 총액이 아니라 노드별로 쪼개 본다.
"""

import json

from langchain_core.callbacks import BaseCallbackHandler

from ..config import settings

# 100만 토큰당 USD. 모델 가격은 바뀌므로 공급사 공지를 확인해 갱신한다
MODEL_PRICING = {
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "claude-sonnet-4-5": {"input": 3.00, "output": 15.00},
}


def calculate_cost(prompt_tokens: int, completion_tokens: int, model_name: str) -> float:
    """토큰 수를 USD로 환산한다."""
    pricing = MODEL_PRICING.get(model_name, MODEL_PRICING["gpt-4o-mini"])
    cost = (
        prompt_tokens * pricing["input"] / 1_000_000
        + completion_tokens * pricing["output"] / 1_000_000
    )
    return round(cost, 6)


class CostTrackingCallback(BaseCallbackHandler):
    """LLM 호출마다 토큰과 비용을 누적한다.

    노드마다 별도 인스턴스를 붙이면 어느 단계가 비용을 쓰는지 드러난다.
    총괄이 전문가만큼 토큰을 쓰고 있다면 라우팅 오버헤드가 업무 처리를
    잠식하고 있다는 신호다.
    """

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or settings.MODEL_NAME
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.call_count = 0

    def on_llm_end(self, response, **kwargs) -> None:
        usage = {}
        if response.llm_output:
            usage = response.llm_output.get("token_usage", {}) or {}

        # 공급사에 따라 토큰 정보 위치가 다르다
        if not usage and response.generations:
            gen = response.generations[0][0]
            meta = getattr(getattr(gen, "message", None), "usage_metadata", None) or {}
            usage = {
                "prompt_tokens": meta.get("input_tokens", 0),
                "completion_tokens": meta.get("output_tokens", 0),
            }

        self.prompt_tokens += usage.get("prompt_tokens", 0)
        self.completion_tokens += usage.get("completion_tokens", 0)
        self.call_count += 1

    @property
    def total_cost_usd(self) -> float:
        return calculate_cost(self.prompt_tokens, self.completion_tokens, self.model_name)

    def summary(self) -> dict:
        return {
            "calls": self.call_count,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cost_usd": self.total_cost_usd,
        }


def compress_tool_result(raw_result: dict, keep_fields: list[str]) -> str:
    """도구 결과에서 필요한 필드만 남긴다.

    사내 API가 20개 필드를 돌려줘도 현재 판단에 쓰이는 값은 서넛인 경우가
    많다. 원본을 그대로 넘기면 토큰도 낭비되고 모델의 판단도 흐려진다.
    """
    compressed = {k: raw_result[k] for k in keep_fields if k in raw_result}
    return json.dumps(compressed, ensure_ascii=False)


def select_model(task_count: int) -> str:
    """요청 복잡도에 따라 모델을 고른다.

    단순 조회까지 최상위 모델을 쓸 이유가 없다. 분기 판단 자체는
    규칙으로 처리해 추가 호출을 만들지 않는다.
    """
    return "gpt-4o" if task_count >= 2 else "gpt-4o-mini"