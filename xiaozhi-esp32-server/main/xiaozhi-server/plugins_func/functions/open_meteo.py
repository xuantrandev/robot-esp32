"""Key-free Open-Meteo weather lookup; no separate service required."""

import json
from datetime import datetime, timezone

import requests


def fetch_weather(location, period=None):
    if not location or not str(location).strip():
        return "Chưa biết địa điểm. Hãy hỏi người dùng muốn xem thời tiết ở thành phố nào."
    if period not in (None, "today", "tomorrow", "week"):
        return "Chỉ hỗ trợ thời tiết hôm nay, ngày mai hoặc 7 ngày tới."
    response = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": str(location).strip()[:160], "count": 3, "language": "vi"},
        timeout=(5, 12),
    )
    response.raise_for_status()
    places = response.json().get("results", [])
    if not places:
        return "Không tìm thấy địa điểm này. Hãy hỏi lại tên thành phố hoặc tỉnh."
    place = places[0]
    response = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "current": "temperature_2m,relative_humidity_2m,apparent_temperature,precipitation,wind_speed_10m",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,precipitation_sum",
            "timezone": "auto",
            "forecast_days": 7 if period == "week" else 2,
        },
        timeout=(5, 12),
    )
    response.raise_for_status()
    data = response.json()
    daily = data["daily"]
    indices = range(len(daily["time"])) if period == "week" else [1 if period == "tomorrow" else 0]
    result = {
        "source": "https://open-meteo.com/",
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "location": ", ".join(str(place[k]) for k in ("name", "admin1", "country") if place.get(k)),
        "timezone": data["timezone"],
        "daily_units": data["daily_units"],
        "forecast": [{key: values[i] for key, values in daily.items()} for i in indices],
    }
    if period not in ("tomorrow", "week"):
        result["current"] = data["current"]
        result["current_units"] = data["current_units"]
    return (
        "Dữ liệu thời tiết từ Open-Meteo. Nêu rõ địa điểm đã tìm được; nếu không đúng nơi "
        "người dùng muốn thì hỏi lại. Phân biệt dự báo với thời tiết hiện tại, không tự suy diễn "
        "điều kiện không có trong dữ liệu. Tóm tắt ngắn bằng tiếng Việt:\n"
        + json.dumps(result, ensure_ascii=False)
    )
