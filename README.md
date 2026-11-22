# AgentOps 실습 코드

## 어느 쪽을 보면 되는가

코드가 두 벌 들어 있습니다. 목적이 다릅니다.

| | `examples/` | `company-assistant/` |
|---|---|---|
| **무엇** | 장별 실습 코드 | 책을 끝까지 따라간 완성본 |
| **언제** | 책을 읽으며 그 장을 실습할 때 | 전체 구조를 보고 싶을 때 |
| **본문과의 관계** | 본문 코드 블록과 1:1로 대응 | 3.2절이 제시한 디렉터리 구조의 실물 |
| **파일 간 관계** | 없음. 파일 하나로 독립 실행 | 하나의 패키지로 import |
| **중복** | 허용 — 파일마다 필요한 것을 복사 | 제거 — 한 곳에 정의하고 참조 |

**책을 처음 읽는다면 `examples/`부터 시작하세요.** 3장을 펼친 상태에서 그 장의
파일만 실행하면 되고, 앞 장의 코드를 찾아다닐 필요가 없습니다.

`company-assistant/`는 본문 3.2절에 나오는 디렉터리 구조를 실제로 만들어 둔
것입니다. 본문은 이 구조를 독자가 직접 만들도록 안내하므로, 여기 있는 것은
**정답지**로 쓰시면 됩니다. 다 만든 뒤 비교하거나, 막혔을 때 참고하거나,
4장 이후 기능이 어디에 어떻게 붙는지 보는 용도입니다.

> 완성본에는 본문에 코드 블록으로 싣지 않은 코드도 있습니다. 장별 실습이
> 주제별로 흩어 놓은 것을 하나로 엮는 과정에서 필요해진 연결 코드입니다.
> 본문과 대조하며 공부할 때는 `examples/` 쪽이 정확합니다.

---

## 구성

```
agentopsbook-code/
├── README.md              # 이 파일
├── pyproject.toml         # 의존성 정의
├── uv.lock                # 버전 고정 (재현용)
├── Makefile               # 장별 실행 단축 명령
├── .env.example           # 환경 변수 템플릿
├── examples/
│   ├── ch03_basic.py      # 장별 실습 코드
│   ├── ...
│   ├── ch12_governance.py
│   ├── ch05_hr_server.py  # 5.2절용 HR 목(mock) 서버
│   └── ch03.output ~ ch12.output   # 실행 결과 예시
├── company-assistant/     # 완성본 (자체 README·pyproject를 가진 독립 프로젝트)
└── infra/
    └── docker-compose.yml # PostgreSQL + Redis (완성본의 영속 계층용)
```

각 실습 파일은 **독립 실행**됩니다. 파일 사이에 import 관계가 없으므로
관심 있는 장만 골라 실행해도 됩니다. 앞 장의 도구·데이터가 필요한 경우에는
해당 파일 안에 그대로 복사해 두었고, 주석으로 출처를 밝혀 두었습니다.

`company-assistant/`는 의존성과 실행 방법이 따로이므로, 그 안의 `README.md`를
보고 별도로 설치합니다.

`infra/docker-compose.yml`은 완성본의 영속 계층(PostgreSQL 체크포인터, Redis
요약 캐시)에 쓰입니다. 장별 실습은 모두 인메모리로 동작하므로 띄우지 않아도
됩니다.

---

## 시작하기

### 1. 요구 사항

- Python 3.11 이상
- [uv](https://docs.astral.sh/uv/) (권장) 또는 pip
- OpenAI API 키 — 대부분의 실습이 실제 LLM을 호출합니다

### 2. 설치

uv를 사용하는 경우(권장, `uv.lock`의 고정 버전을 그대로 재현합니다):

```bash
git clone <이-저장소-URL>
cd agentopsbook-code
uv sync
```

pip를 사용하는 경우:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
```

### 3. API 키 설정

```bash
cp .env.example examples/.env
```

`examples/.env` 파일을 열어 키를 입력합니다.

```dotenv
OPENAI_API_KEY=sk-...            # 필수
MODEL_NAME=gpt-4o-mini           # 책 기준 모델
```

> `examples/.env`는 `.gitignore`에 등록되어 있습니다. 키가 들어간 파일은 절대 커밋하지 마세요.

### 4. 실행

```bash
make ch03                        # 3장 전체 실행
```

또는 직접 실행합니다.

```bash
cd examples
uv run ch03_basic.py all         # 3장 전체
uv run ch03_basic.py 3.3-agent   # 3장의 특정 섹션만
```

섹션명을 빼고 실행하면 그 파일에서 쓸 수 있는 섹션 목록을 보여 줍니다.

```bash
uv run ch03_basic.py
```

---

## 장별 실습 목록

| 파일 | 장 | 다루는 내용 | 실행 | 추가 준비 |
|---|---|---|---|---|
| `ch03_basic.py` | 3장 | 랭체인 기초, LCEL, 도구 3개, `create_agent()`, 체크포인터 | `make ch03` | — |
| `ch04_graph.py` | 4장 | `StateGraph`, 조건 분기, 반복, HITL 인터럽트, 하이브리드 패턴 | `make ch04` | — |
| `ch05_tools.py` | 5장 | ReAct 심화, 병렬 도구 호출, 회의실 예약, 사가 패턴, 멱등성, RBAC, 동적 도구 선택 | `make ch05` | `5.2-http`만 HR 서버 필요 |
| `ch05_hr_server.py` | 5장 | 5.2절용 HR 목 서버 (FastAPI) — 연차 조회, 회의실 예약(409), 멱등 연차 신청 | `make ch05-server` | 별도 터미널에서 실행 |
| `ch06_memory.py` | 6장 | 단기·장기 메모리, 멀티 에이전트, 서브 그래프, 서빙 아키텍처 | `make ch06` | — |
| `ch07_diagnostics.py` | 7장 | 비용·지연·도구 품질·오류를 수작업으로 계측, 토큰 절감 기법, `ObservabilityRecord` | `make ch07` | — |
| `ch08_tracing.py` | 8장 | 랭스미스 자동 계측, `@traceable`, `thread_id`, 피드백, 데이터 세트, MLflow 대안 | `make ch08` | 랭스미스 또는 MLflow (선택) |
| `ch09_testing.py` | 9장 | 시나리오·장애·회귀·일관성·유닛 테스트 | `make ch09` | MLflow 섹션만 MLflow 필요 |
| `ch10_evaluation.py` | 10장 | 핵심 지표, LLM-as-a-Judge, 실행 경로 평가, 데이터 플라이휠 | `make ch10` | MLflow 섹션만 MLflow 필요 |
| `ch11_safety.py` | 11장 | 프롬프트 인젝션 방어, 미들웨어 가드레일, RBAC, PII 마스킹, 긴급 정지 | `make ch11` | — |
| `ch12_governance.py` | 12장 | 해시 체인 감사 로그, 부서별 정책 엔진, HITL 승인, 운영 성숙도 진단 | `make ch12` | — |

`make help`로 전체 명령을 확인할 수 있습니다.

---

## 섹션 목록

파일 하나에 여러 절의 실습이 들어 있습니다. 섹션명을 인자로 주면 그 부분만 실행합니다.

| 파일 | 섹션 |
|---|---|
| `ch03_basic.py` | `3.1-chatmodel` `3.1-lcel` `3.2-first-chat` `3.2-qa` `3.2-stream` `3.3-agent` `3.4-tokens` `3.4-stateful` |
| `ch04_graph.py` | `4.1-inspect` `4.2-graph` `4.3-leave` `4.4-hybrid` |
| `ch05_tools.py` | `5.1-react` `5.1-meeting` `5.2-http` `5.3-saga` `5.4-rbac` `5.4-dynamic` `5.4-validation` |
| `ch06_memory.py` | `6.1-memory` `6.2-multi` `6.3-workflow` `6.4-serving` |
| `ch07_diagnostics.py` | `7.1-cost` `7.1-optim` `7.2-latency` `7.3-tool` `7.4-triage` `7.5-record` |
| `ch08_tracing.py` | `8.2-auto` `8.2-auto-mlflow` `8.2-traceable` `8.2-thread` `8.3-feedback` `8.3-dataset` `8.4-multi` |
| `ch09_testing.py` | `9.1-scenario` `9.1b-failure` `9.2-regression` `9.3-consistency` `9.4-unit` `9.5-mlflow` `9.6-mlflow-regression` `9.7-mlflow-consistency` |
| `ch10_evaluation.py` | `10.1-metrics` `10.1-mlflow` `10.2-judge` `10.2-action` `10.3-flywheel` `10.4-feedback` `10.5-mlflow` `10.6-mlflow-mixed` |
| `ch11_safety.py` | `11.1-guardrail` `11.1-middleware` `11.2-rbac` `11.3-pii` `11.4-incident` |
| `ch12_governance.py` | `12.1-audit` `12.2-policy` `12.3-hitl` `12.4-maturity` |

---

## 추가 준비가 필요한 실습

### 5.2절 — HR 목 서버

`5.2-http` 섹션은 실제 HTTP API를 호출합니다. 터미널 두 개가 필요합니다.

```bash
# 터미널 1 — 서버 실행 (localhost:8000)
make ch05-server

# 터미널 2 — 실습 실행
cd examples && uv run ch05_tools.py 5.2-http
```

서버를 띄우지 않으면 "HR 시스템에 연결할 수 없습니다"라는 메시지가 나옵니다.
이것도 책에서 설명하는 정상 동작(도구 내부에서 예외를 잡아 안내 문구를 반환)입니다.

### 8장 — 랭스미스 (선택)

랭스미스 없이도 8장 실습은 동작합니다. 트레이스만 전송되지 않습니다.
트레이스를 실제로 보려면 [랭스미스](https://smith.langchain.com) 계정을 만들고
`examples/.env`에 다음을 추가합니다.

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_...
LANGSMITH_PROJECT=company-assistant-dev
```

### 8~10장 — MLflow (선택)

폐쇄망처럼 외부 SaaS를 쓸 수 없는 환경을 위한 대안 트랙입니다.
`*-mlflow` 섹션이 여기에 해당합니다. 별도 서버 없이 로컬 파일로 기록할 수 있습니다.

```bash
export MLFLOW_TRACKING_URI=file:./mlruns
cd examples && uv run ch08_tracing.py 8.2-auto-mlflow

# 기록 확인
uv run mlflow ui --backend-store-uri ./mlruns
```

### 6장 — PostgreSQL / Redis (선택)

6장 실습은 인메모리 구현으로 동작하므로 인프라 없이 실행됩니다.
영속 체크포인터를 직접 붙여 보려면 다음으로 띄울 수 있습니다.

```bash
make infra-up      # PostgreSQL(5432) + Redis(6379)
make infra-down
```

---

## 실행 결과 예시

`examples/chXX.output` 파일에 각 장의 실행 결과를 담아 두었습니다.
LLM 응답은 실행마다 달라지므로, 표현이 아니라 **흐름과 형식**을 비교하는 용도로 보세요.

```bash
cat examples/ch03.output
```

---

## 비용 안내

대부분의 실습이 실제 OpenAI API를 호출하므로 **요금이 발생합니다.**

- 책 기준 모델은 `gpt-4o-mini`입니다. `MODEL_NAME`으로 바꿀 수 있습니다.
- 한 장을 `all`로 돌리면 모델 호출이 수십 회 발생할 수 있습니다.
  처음에는 섹션 단위로 실행해 보기를 권합니다.
- 9장 `9.3-consistency`는 같은 질문을 **10회 반복 호출**합니다.
- 10장 LLM-as-a-Judge 섹션은 답변 생성 + 채점으로 호출이 **두 배**가 됩니다.
- OpenAI 대시보드에서 사용량 한도(usage limit)를 미리 설정해 두세요.

---

## 자주 겪는 문제

**`OPENAI_API_KEY`가 설정되지 않았다는 오류**
`examples/.env` 위치를 확인하세요. 저장소 루트가 아니라 `examples/` 안에 있어야 합니다.

**`ModuleNotFoundError`**
`uv run`으로 실행하거나, 가상 환경을 활성화한 뒤 실행하세요.

**버전 충돌로 코드가 동작하지 않을 때**
랭체인 생태계는 변경이 빠릅니다. `uv sync`로 `uv.lock`의 고정 버전을 설치하면
책 집필 시점과 같은 환경이 재현됩니다. 책의 기준 버전은 다음과 같습니다.

| 패키지 | 기준 버전 |
|---|---|
| langchain-core | 1.2.x |
| langchain-openai | 1.1.x |
| langgraph | 1.1.x |
| langsmith | 0.7.x |
| pydantic | 2.12.x |

**실행 결과가 책과 다를 때**
LLM은 비결정론적입니다. 같은 입력에도 표현, 도구 호출 순서, 호출 횟수가 달라질 수 있습니다.
이 차이 자체가 7장부터 다루는 운영 과제의 출발점입니다.

**`5.2-http`에서 연결 오류**
HR 목 서버를 먼저 띄워야 합니다. 위 "추가 준비가 필요한 실습"을 참고하세요.

---

## 참고

- 실습 파일의 주석에 있는 `7.1절`, `본문 9.1절` 같은 표기는 책의 해당 절을 가리킵니다.
- 코드는 개념을 보여 주기 위한 교육용 구현입니다. 프로덕션에 적용할 때 고려할
  점과 대체할 수 있는 검증된 도구는 책 본문과 부록 B에서 안내합니다.