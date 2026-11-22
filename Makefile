.PHONY: help setup ch03 ch04 ch05 ch05-server ch06 ch07 ch08 ch09 ch10 ch11 ch12 infra-up infra-down clean

help:
	@echo "AgentOps 실습 코드"
	@echo ""
	@echo "  make setup       환경 설정 (uv sync + .env 템플릿 복사)"
	@echo ""
	@echo "  make ch03        3장  랭체인 기초와 첫 에이전트"
	@echo "  make ch04        4장  랭그래프 흐름 설계"
	@echo "  make ch05        5장  도구 호출과 실행 제어"
	@echo "  make ch05-server 5장  HR 목 서버 (5.2-http용, localhost:8000)"
	@echo "  make ch06        6장  메모리, 멀티 에이전트, 서비스"
	@echo "  make ch07        7장  문제 진단과 모니터링"
	@echo "  make ch08        8장  관측 플랫폼 추적 (랭스미스/MLflow 선택)"
	@echo "  make ch09        9장  테스트 전략"
	@echo "  make ch10        10장 평가 지표와 데이터 플라이휠"
	@echo "  make ch11        11장 안전 운영"
	@echo "  make ch12        12장 컴플라이언스와 감사"
	@echo ""
	@echo "  make infra-up    PostgreSQL + Redis 실행 (선택)"
	@echo "  make infra-down  인프라 종료"
	@echo "  make clean       캐시 정리"
	@echo ""
	@echo "특정 섹션만 실행하려면:"
	@echo "  cd examples && uv run ch03_basic.py 3.3-agent"

setup:
	uv sync
	@test -f examples/.env || cp .env.example examples/.env
	@echo ""
	@echo "완료. examples/.env 를 열어 OPENAI_API_KEY 를 입력하세요."

ch03:
	cd examples && uv run ch03_basic.py all

ch04:
	cd examples && uv run ch04_graph.py all

ch05:
	cd examples && uv run ch05_tools.py all

ch05-server:
	cd examples && uv run uvicorn ch05_hr_server:app --port 8000

ch06:
	cd examples && uv run ch06_memory.py all

ch07:
	cd examples && uv run ch07_diagnostics.py all

ch08:
	cd examples && uv run ch08_tracing.py all

ch09:
	cd examples && uv run ch09_testing.py all

ch10:
	cd examples && uv run ch10_evaluation.py all

ch11:
	cd examples && uv run ch11_safety.py all

ch12:
	cd examples && uv run ch12_governance.py all

infra-up:
	docker compose -f infra/docker-compose.yml up -d
	@echo "PostgreSQL(5432) + Redis(6379) 실행 중"

infra-down:
	docker compose -f infra/docker-compose.yml down

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true