"""도구 계층 — 에이전트가 사내 시스템과 상호작용하는 통로."""

from .base import (
    TOOL_PERMISSIONS,
    FailureType,
    Role,
    ToolEffect,
    ToolExecutionError,
    ToolMetadata,
    get_permitted_tools,
    get_tool_metadata,
    register_tool,
)
from .hr import (
    ALL_TOOLS,
    book_meeting_room,
    check_leave_balance,
    get_meeting_schedule,
    get_salary_info,
    search_company_policy,
)

__all__ = [
    "ALL_TOOLS", "Role", "ToolEffect", "FailureType", "ToolMetadata",
    "ToolExecutionError", "TOOL_PERMISSIONS", "register_tool",
    "get_tool_metadata", "get_permitted_tools",
    "search_company_policy", "check_leave_balance", "get_meeting_schedule",
    "book_meeting_room", "get_salary_info",
]
