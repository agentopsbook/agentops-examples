"""사내 규정 Q&A 체인 (3장).

도구 없이 규정 본문을 프롬프트에 직접 넣어 답한다. 문서가 적을 때 쓰는
가장 단순한 방식이며, 양이 늘면 RAG로 전환한다.
"""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from ..models import get_llm
from ..prompts.system import QA_SYSTEM_PROMPT, qa_prompt_values


def build_qa_chain():
    """프롬프트 → 모델 → 파서로 이어지는 Q&A 체인을 만든다."""
    prompt = ChatPromptTemplate.from_messages(
        [("system", QA_SYSTEM_PROMPT), ("human", "{question}")]
    ).partial(**qa_prompt_values())

    return prompt | get_llm(temperature=0.1) | StrOutputParser()
