"""
제5장. 사내 HR 목(Mock) 서버 (5.2 HTTP/MCP 도구 연동용)
============================================================
책 5장 5.2절의 hr_server.py 예시를 실행 가능한 형태로 담은 파일입니다.
ch05_tools.py의 HTTP 호출 도구(check_leave_balance_http)와 5.2절의
book_meeting_room(HTTP 버전)이 접속하는 대상 서버입니다.

에이전트와 별도 프로세스로 실행합니다.

실행 전 필수:
  uv sync

사용법:
  # 1) 이 서버를 먼저 띄운다 (localhost:8000)
  uv run uvicorn ch05_hr_server:app --port 8000
  #    또는
  uv run python ch05_hr_server.py

  # 2) 다른 터미널에서 HTTP 도구 데모 실행
  uv run python ch05_tools.py 5.2-http
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="사내 HR API")

# ============================================================
# Mock 데이터 (ch03~05 관통 예제와 동일한 인물·잔여일)
# ============================================================
# 사번(EMPXXX) → 이름/부서. 잔여일은 LEAVE_BALANCE(ch03~05)와 일치시킨다.

EMPLOYEES = {
    "EMP001": {"name": "김철수", "department": "개발팀"},
    "EMP002": {"name": "이영희", "department": "디자인팀"},
    "EMP003": {"name": "박민수", "department": "개발팀"},
    "EMP004": {"name": "정수진", "department": "마케팅팀"},
}

LEAVE_BALANCES = {
    "EMP001": {"total": 15, "used": 7, "remaining": 8},
    "EMP002": {"total": 17, "used": 12, "remaining": 5},
    "EMP003": {"total": 15, "used": 3, "remaining": 12},
    "EMP004": {"total": 20, "used": 15, "remaining": 5},
}

# 회의실 예약 현황 (ch04/05 book_meeting_room과 동일한 초기 상태)
ROOM_RESERVATIONS: dict[str, list[dict]] = {
    "회의실 A": [{"time_slot": "10:00-11:00", "organizer": "김철수", "title": "주간 스프린트 회의"}],
}

# 멱등성: 처리한 요청 키 → 결과 (실무에선 Redis/DB). 5.3 멱등성 논의 실증용.
_PROCESSED_LEAVE: dict[str, dict] = {}
_reservation_seq = 0


# ============================================================
# 연차 조회 — check_leave_balance_http(ch05_tools.py)가 호출
# ============================================================

@app.get("/employees/{employee_id}/leave-balance")
def get_leave_balance(employee_id: str):
    if employee_id not in LEAVE_BALANCES:
        raise HTTPException(status_code=404, detail="직원을 찾을 수 없습니다.")
    return {
        "employee_id": employee_id,
        "employee_name": EMPLOYEES[employee_id]["name"],
        **LEAVE_BALANCES[employee_id],
    }


# ============================================================
# 회의실 예약 (쓰기) — 5.2절 book_meeting_room(HTTP 버전)이 호출
# ============================================================

class ReserveRequest(BaseModel):
    room_name: str
    time_slot: str
    organizer: str
    title: str


@app.post("/meeting-rooms/reserve")
def reserve_meeting_room(req: ReserveRequest):
    global _reservation_seq
    existing = ROOM_RESERVATIONS.get(req.room_name, [])
    for r in existing:
        if r["time_slot"] == req.time_slot:
            # 409 Conflict — 이미 예약된 시간대 (handle_tool_error 데모용)
            raise HTTPException(
                status_code=409,
                detail=f"{req.room_name} {req.time_slot}은 이미 예약되었습니다.",
            )
    _reservation_seq += 1
    reservation = {
        "id": f"RSV-{_reservation_seq:04d}",
        "room_name": req.room_name,
        "time_slot": req.time_slot,
        "organizer": req.organizer,
        "title": req.title,
    }
    ROOM_RESERVATIONS.setdefault(req.room_name, []).append({
        "time_slot": req.time_slot, "organizer": req.organizer, "title": req.title,
    })
    return {"reservation": reservation}


# ============================================================
# 연차 신청 (쓰기 — 멱등성) — 5.3 submit_leave_safe 논의 실증용
# ============================================================
# Idempotency-Key 헤더가 같은 요청은 재시도해도 한 번만 접수한다.

class LeaveRequest(BaseModel):
    employee_id: str
    date: str
    reason: str = ""


@app.post("/api/leave")
def submit_leave(req: LeaveRequest, idempotency_key: str | None = None):
    if req.employee_id not in EMPLOYEES:
        raise HTTPException(status_code=404, detail="직원을 찾을 수 없습니다.")
    key = idempotency_key or f"leave-{req.employee_id}-{req.date}"
    if key in _PROCESSED_LEAVE:
        # 멱등 반환: 재시도여도 새 접수 없이 1차 결과를 그대로 반환
        return {"idempotent": True, **_PROCESSED_LEAVE[key]}
    result = {
        "leave_id": f"LV-{len(_PROCESSED_LEAVE) + 1:04d}",
        "employee_id": req.employee_id,
        "date": req.date,
        "status": "approved",
    }
    _PROCESSED_LEAVE[key] = result
    return {"idempotent": False, **result}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
