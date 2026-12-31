"""Short, localizable failures; never expose provider exceptions to the speaker."""
import asyncio
import json

ERROR_TEXT = {
    "connection": "Mình chưa kết nối được máy chủ. Bạn vui lòng kiểm tra kết nối mạng và thử lại nhé.",
    "llm": "Dịch vụ trả lời hiện không phản hồi. Bạn vui lòng thử lại sau nhé.",
    "stt": "Dịch vụ nhận dạng giọng nói đang gặp sự cố. Bạn vui lòng thử lại sau nhé.",
    "tts": "Dịch vụ tạo giọng nói đang gặp sự cố. Bạn vui lòng thử lại sau nhé.",
    "internal": "Mình gặp sự cố khi xử lý yêu cầu. Bạn vui lòng thử lại nhé.",
}


def supports_local_errors(conn):
    return bool((getattr(conn, "features", None) or {}).get("service_error")) and not getattr(conn, "text_only", False)


async def notify_service_error(conn, code, sentence_id):
    """Runs on the connection loop, with stale-turn and duplicate checks at send time."""
    if sentence_id != conn.sentence_id or getattr(conn, "client_abort", False):
        return
    if getattr(conn, "_reported_error_turn", None) == sentence_id:
        return
    code = code if code in ERROR_TEXT else "internal"
    if supports_local_errors(conn):
        # Reserve before awaiting transport I/O: LLM and TTS workers may fail together.
        conn._reported_error_turn = sentence_id
        await conn.websocket.send(json.dumps({
            "type": "service_error", "session_id": conn.session_id,
            "turn_id": sentence_id, "code": code,
        }))


def notify_service_error_from_worker(conn, code, sentence_id):
    if not supports_local_errors(conn):
        return False
    future = asyncio.run_coroutine_threadsafe(notify_service_error(conn, code, sentence_id), conn.loop)
    try:
        future.result(timeout=3)
    except Exception:
        future.cancel()
        # A closed transport cannot carry synthesized speech either.
    return True
