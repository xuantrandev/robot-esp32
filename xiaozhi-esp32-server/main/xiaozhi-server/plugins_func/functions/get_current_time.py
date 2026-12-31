"""Read the host clock with an explicit timezone on every request."""

from datetime import datetime, timedelta, timezone as fixed_timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from plugins_func.register import Action, ActionResponse, ToolType, register_function


GET_CURRENT_TIME_FUNCTION_DESC = {
    "type": "function",
    "function": {
        "name": "get_current_time",
        "description": "Lấy giờ, ngày tháng và thứ hiện tại. Mặc định giờ Việt Nam theo cấu hình máy chủ. Luôn gọi khi hỏi mấy giờ hoặc hôm nay ngày mấy.",
        "parameters": {
            "type": "object",
            "properties": {
                "timezone": {"type": "string", "description": "Múi giờ IANA nếu hỏi nơi khác, ví dụ Asia/Ho_Chi_Minh, Europe/London, America/New_York."}
            },
            "required": [],
        },
    },
}


@register_function("get_current_time", GET_CURRENT_TIME_FUNCTION_DESC, ToolType.SYSTEM_CTL)
def get_current_time(conn, timezone=None):
    try:
        zone = ZoneInfo(timezone) if timezone else fixed_timezone(
            timedelta(hours=float(conn.config.get("server", {}).get("timezone_offset", 7)))
        )
    except (ZoneInfoNotFoundError, ValueError, TypeError):
        return ActionResponse(Action.REQLLM, "Múi giờ không hợp lệ. Hãy hỏi lại địa điểm hoặc múi giờ.", None)
    now = datetime.now(zone)
    weekday = ("Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật")[now.weekday()]
    return ActionResponse(
        Action.REQLLM,
        f"Đồng hồ máy chủ: {now.isoformat(timespec='seconds')}; {weekday}; múi giờ {timezone or str(zone)}.",
        None,
    )
