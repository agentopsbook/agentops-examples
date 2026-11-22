# 사내 비서 — 완성본

《AgentOps》 3~12장을 끝까지 따라간 결과물이다.

본문 3.2절은 `company-assistant/` 디렉터리 구조를 보여 주고 독자가 직접 만들도록
안내한다. 이 패키지는 그 구조를 끝까지 채운 **정답지**다. 다 만든 뒤 비교하거나,
막혔을 때 참고하거나, 4장 이후 기능이 어디에 어떻게 붙는지 볼 때 쓴다.

`../examples/`의 장별 실습 코드는 그 장의 주제에 집중하도록 필요한 것을 파일마다
복사해 둔다. 3장을 펼친 독자가 그 페이지의 코드만으로 끝까지 갈 수 있어야 하기
때문이다. 이 패키지는 그 중복을 걷어내고 하나의 구조로 합친 형태다.

> 본문과 대조하며 공부할 때는 `../examples/`가 정확하다. 본문에 코드 블록으로
> 싣지 않은 연결 코드가 이 패키지에는 들어 있다.

---

## 구조

2부에서 만든 것은 `chains/`, `tools/`, `workflows/`다. 3·4부에서 더하는 것은
동작 그 자체가 아니라 **동작을 설명하고 멈추고 책임을 가릴 수 있게 하는 층**이다.

```
company-assistant/
├── data/company_rules.txt        사내 규정 원문
├── src/assistant/
│   ├── config.py                 환경 변수·설정                      3장
│   ├── models.py                 LLM 팩토리                          3장
│   ├── data.py                   모의 사내 시스템 데이터
│   ├── prompts/system.py         시스템 프롬프트                     3장
│   ├── chains/qa.py              규정 Q&A 체인                       3장
│   ├── tools/
│   │   ├── base.py               부작용 분류·권한·레지스트리          5장
│   │   └── hr.py                 도구 구현                          3~5장
│   ├── workflows/
│   │   ├── agent.py              기본 에이전트 그래프                 4장
│   │   ├── leave_request.py      연차 신청(분기·반복·HITL)            4장
│   │   ├── memory.py             단기·장기 메모리                     6장
│   │   ├── multi_agent.py        멀티 에이전트                        6장
│   │   └── governed.py           운영 장치를 모두 붙인 실행 경로    7~12장
│   ├── observability/
│   │   ├── records.py            관측 스키마·식별자                   7장
│   │   ├── cost.py               토큰·비용 계측                      7장
│   │   ├── latency.py            지연 측정·백분위                     7장
│   │   ├── diagnostics.py        조용한 실패·이상 탐지                7장
│   │   └── tracing.py            랭스미스·MLflow 연동                 8장
│   ├── evaluation/
│   │   ├── scenarios.py          시나리오·회귀·일관성 테스트           9장
│   │   ├── metrics.py            성능 지표·종합 점수·예산            10장
│   │   └── judge.py              LLM 평가자                         10장
│   ├── security/
│   │   ├── guardrails.py         입력·출력 가드레일                  11장
│   │   ├── middleware.py         가드레일 미들웨어 훅                11장
│   │   ├── access.py             권한 재확인·사용량 제한             11장
│   │   ├── pii.py                개인정보 탐지·마스킹                11장
│   │   └── incident.py           이상 탐지·사고 대응                 11장
│   ├── api/
│   │   ├── server.py             FastAPI 엔드포인트                   6장
│   │   └── runs.py               스레드·런 상태 관리                  6장
│   ├── persistence/
│   │   ├── checkpointer.py       PostgreSQL 체크포인터·스토어         6장
│   │   └── cache.py              Redis 요약 캐시                      6장
│   ├── governance/
│   │   ├── audit.py              감사 로그·해시 체인                 12장
│   │   ├── policy.py             부서 정책·데이터 범위               12장
│   │   ├── approval.py           승인 절차·기한 만료                 12장
│   │   └── maturity.py           성숙도 모델·자가 진단               12장
│   └── main.py                   진입점
└── tests/                        유닛 테스트                         9장
```

본문 3.2절이 제시한 디렉터리 구조를 뼈대로 삼되, 4~12장에서 늘어난 기능에 맞춰
계층이 확장됐다.

---

## 실행

```bash
uv sync
cp .env.example .env     # OPENAI_API_KEY 입력
```

### 2부 — 에이전트 만들기

```bash
uv run python -m assistant.main qa       # 3장 규정 Q&A
uv run python -m assistant.main agent    # 4장 도구 사용 에이전트
uv run python -m assistant.main leave    # 4장 연차 신청(HITL)
uv run python -m assistant.main memory   # 6장 단기·장기 메모리
uv run python -m assistant.main multi    # 6장 멀티 에이전트
```

### 3·4부 — 운영 체계 얹기

```bash
uv run python -m assistant.main observe   # 7~8장 관측 기록과 진단
uv run python -m assistant.main evaluate  # 9~10장 시나리오 테스트와 평가
uv run python -m assistant.main secure    # 11장 가드레일·권한·개인정보
uv run python -m assistant.main govern    # 12장 감사·정책·승인·성숙도
uv run python -m assistant.main serve     # 7~12장을 모두 붙인 실행 경로
```

`qa`, `agent`, `memory`를 뺀 모든 명령은 모델을 호출하지 않는다. 구조와 판정
규칙은 API 키 없이도 확인할 수 있다. `serve`는 가드레일 차단과 승인 절차까지
키 없이 돌고, 정상 요청의 모델 호출 단계만 건너뛴다.

### 테스트

```bash
uv run --with pytest python -m pytest tests -q
```

도구 반환값, 멱등성, 권한 필터링, 라우팅 분기, 비용·지연 지표, 회귀 판정,
가드레일, 감사 로그 무결성, 승인 기한을 검증한다. 모델을 호출하지 않으므로
비용이 들지 않고 1초 안에 끝난다.

---

## `serve`가 거치는 순서

```
권한 확인 → 정책 확인 → (필요하면) 승인 → 실행 → 출력 검사 → 기록
```

실패는 가능한 한 앞에서 걸러낸다. 모델을 부르기 전에 막을 수 있는 것을 부른
뒤에 막으면 비용은 이미 나갔고, 기록은 이미 외부로 나간 뒤다.

| 단계 | 담당 | 막히면 |
|---|---|---|
| 입력 가드레일 | `security/guardrails.py` | 모델 호출 0회로 차단 |
| 권한 필터링 | `tools/base.py` | 권한 밖 도구는 모델이 존재조차 모름 |
| 가드레일 미들웨어 | `security/middleware.py` | 매 모델 호출마다 입·출력 검사 |
| 부서 정책 | `governance/policy.py` | 호출된 도구가 정책 밖이면 차단 |
| 출력 가드레일 | `security/guardrails.py` | 응답을 차단 메시지로 교체 |
| 조용한 실패 탐지 | `observability/diagnostics.py` | 기록에 표시 후 통과 |
| 감사 로그 | `governance/audit.py` | 차단·허용 모두 남긴다 |

차단은 성공도 실패도 아니라 정책이 작동한 결과다. 기록하지 않으면 오탐으로
막힌 정상 요청을 영원히 찾지 못한다.

---

## API 서버

CLI는 한 번에 한 요청만 처리한다. 서비스로 쓰려면 요청을 받는 계층이 필요하다.

```bash
uv sync --extra api
uv run uvicorn assistant.api.server:app --reload
```

| 엔드포인트 | 역할 |
|---|---|
| `POST /chat` | 스레드·런을 식별하고 즉시 수락(`accepted`) |
| `GET /runs/{run_id}` | 실행 상태와 결과, 비용·지연·트레이스 식별자 |
| `GET /threads/{id}` | 대화 이력 (`user_id`·`tenant_id` 필수) |
| `GET /healthz` | 기동 확인 + 어느 저장소에 붙었는지 보고 |
| `GET /audit` | 감사 로그와 해시 체인 검증 |
| `GET /docs` | 대화형 API 문서 |

**`/chat`은 응답을 직접 만들지 않는다.** 스레드와 런을 식별한 뒤 실행을 넘기는
계약 계층이다. 요청을 받은 자리에서 끝까지 실행하면 장시간 작업이 연결과 서버
자원을 계속 점유하고, 한 실행의 오류가 API 서버의 안정성까지 흔든다.

```bash
curl -X POST localhost:8000/chat -H 'Content-Type: application/json' \
  -d '{"user_id":"park-manager","tenant_id":"techstart","message":"출장 규정 알려줘"}'
# {"thread_id":"thread-000001","run_id":"run-000001","status":"accepted","stream":true}

curl localhost:8000/runs/run-000001
```

실행은 `GovernedAssistant`를 거치므로 권한·정책·가드레일·감사가 그대로 걸린다.
인젝션 요청은 모델을 부르기 전에 `blocked`로 끝나고, 그 사실이 `/audit`에 남는다.

`thread_id`를 넘기면 같은 대화를 이어 간다. `run_id`는 매번 새로 생긴다 —
스레드는 대화를 식별하고, 런은 그 안의 개별 실행을 식별한다.

`/threads`가 `user_id`와 `tenant_id`를 모두 요구하는 이유는, 식별자만 아는
누구나 남의 대화를 열 수 있으면 안 되기 때문이다. 사용자 식별자만 보면 다른
회사의 같은 아이디가 통과한다.

---

## 영속 계층

체크포인터와 스토어는 기본이 인메모리다. 프로세스가 끝나면 사라지고, 서버를
여러 대 두면 다음 요청이 다른 서버로 가서 대화를 이어 가지 못한다. 운영에서는
외부 저장소가 필요하다.

```bash
docker compose -f ../infra/docker-compose.yml up -d
uv sync --extra postgres --extra redis
```

`.env`에 두 줄을 넣으면 끝이다.

```
DATABASE_URL=postgresql://assistant:assistant@localhost:5432/assistant
REDIS_URL=redis://localhost:6379/0
```

**그래프 코드는 한 줄도 바뀌지 않는다.** 교체되는 것은 체크포인터 객체
하나뿐이고, 그 결정이 `persistence/`에 모여 있다.

| 데이터 | 저장소 | 왜 |
|---|---|---|
| 스레드 상태·체크포인트 | PostgreSQL | 유실되면 대화를 복원할 수 없다 |
| 장기 기억(사용자 선호·이력) | PostgreSQL | 스레드가 바뀌어도 남아야 한다 |
| 최근 요약 | Redis (TTL 30분) | 유실되어도 다시 만들 수 있다 |

어느 저장소에 둘지는 속도가 아니라 **유실을 감당할 수 있는지**로 정한다.
Redis가 빠르다는 이유로 체크포인트까지 맡기면, 캐시가 비워지는 날 대화가
사라진다. 요약에 TTL을 두는 이유도 같다 — 오래된 요약은 틀린 맥락이므로
남아 있는 편보다 지워지는 편이 안전하다.

설정이 틀렸거나 도커가 꺼져 있으면 3초 안에 포기하고 인메모리로 떨어진다.
기동이 멈추지 않는다. 지금 무엇에 붙어 있는지는 `persist`로 확인한다.

---

## 관측 플랫폼 연동

`.env`에 설정한 값에 따라 자동으로 결정된다. 둘 다 없어도 모든 기능은 그대로
동작한다.

| 설정 | 트랙 |
|---|---|
| `LANGSMITH_TRACING=true` + `LANGSMITH_API_KEY` | 랭스미스 |
| `MLFLOW_TRACKING_URI` | MLflow (폐쇄망) |
| 없음 | 로컬 구조화 로그만 |

---

## 장별 예제와 다른 점

| | 장별 예제 | 이 패키지 |
|---|---|---|
| 목적 | 그 장의 주제를 보여 준다 | 끝까지 따라간 결과를 보여 준다 |
| 중복 | 허용 — 파일마다 필요한 것을 복사 | 제거 — 한 곳에 정의하고 참조 |
| 실행 | 파일 하나로 독립 실행 | 패키지로 import |
| 도구 이름 | 장 안에서 충돌을 피해 접미사 사용 | 본래 이름 유지 |

---

## 여기 없는 것

- **관측 플랫폼 화면 설정** — 대시보드, 알림 규칙, 온라인 평가 등록은 코드가
  아니라 콘솔 작업이다. 8장과 10장 본문을 참고한다.
- **CI 파이프라인** — 회귀 테스트를 어느 시점에 돌릴지는 팀의 배포 방식에
  달렸다. `tests/`를 그대로 호출하면 된다.
- **작업 큐와 워커 분리** — `/chat`은 같은 프로세스의 백그라운드 작업으로
  실행한다. 본문 6.4절이 제시한 durable queue와 별도 워커 프로세스는 넣지
  않았다. 계약(즉시 수락 후 상태 조회)은 같으므로 큐로 바꿀 때 API는 그대로다.
- **런 상태의 영속화** — 대화는 체크포인터가 영속화하지만 런 진행 상태는
  프로세스 메모리에 있다. 서버를 여러 대 띄우면 공유되지 않는다.
- **스트리밍** — `stream` 필드는 계약에만 있고 SSE 구현은 없다.