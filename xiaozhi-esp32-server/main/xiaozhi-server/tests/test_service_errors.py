"""Offline checks for error delivery, silence, stale turns and persona overrides."""
import asyncio
import json
from pathlib import Path
import queue
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.utils.service_errors import ERROR_TEXT, notify_service_error
from core.utils.speech_policy import polite_prompt, POLITE_MARKER
from core.connection import ConnectionHandler
from core.providers.asr.openai import ASRProvider
from core.providers.asr.base import ASRProviderBase
from core.providers.tts.base import TTSProviderBase
from core.providers.tts.custom import TTSProvider as CustomTTSProvider


class ServiceErrorsTest(unittest.IsolatedAsyncioTestCase):
    def connection(self, local=True):
        return SimpleNamespace(sentence_id="new", client_abort=False, session_id="session",
            features={"service_error": local}, websocket=SimpleNamespace(send=AsyncMock()),
            text_only=False)

    async def test_service_error_sent_once_without_exception_details(self):
        conn = self.connection()
        await notify_service_error(conn, "llm", "new")
        await notify_service_error(conn, "tts", "new")
        conn.websocket.send.assert_awaited_once()
        self.assertEqual(json.loads(conn.websocket.send.call_args.args[0]),
            {"type": "service_error", "code": "llm", "turn_id": "new", "session_id": "session"})

    async def test_old_aborted_legacy_and_text_only_connections_receive_no_event(self):
        conn = self.connection()
        await notify_service_error(conn, "llm", "old")
        conn.client_abort = True
        await notify_service_error(conn, "llm", "new")
        conn.client_abort = False
        conn.text_only = True
        await notify_service_error(conn, "llm", "new")
        conn.text_only = False
        conn.features = {}
        await notify_service_error(conn, "llm", "new")
        conn.websocket.send.assert_not_awaited()

    async def test_concurrent_worker_failures_only_send_one_notice(self):
        conn = self.connection()
        async def delayed_send(_message):
            await asyncio.sleep(0)
        conn.websocket.send.side_effect = delayed_send
        await asyncio.gather(notify_service_error(conn, "llm", "new"), notify_service_error(conn, "tts", "new"))
        conn.websocket.send.assert_awaited_once()

    async def test_recognizer_failure_is_distinct_from_silence(self):
        provider = object.__new__(ASRProvider)
        provider.api_url = "http://unused"
        provider.api_key = "test"
        provider.model = "test"
        async def immediate_executor(_executor, operation):
            return operation()
        with patch("builtins.open", unittest.mock.mock_open(read_data=b"pcm")), patch(
                "core.providers.asr.openai.requests.post", side_effect=TimeoutError), patch.object(
                asyncio.get_running_loop(), "run_in_executor", side_effect=immediate_executor):
            text, _ = await provider.speech_to_text([], "s", artifacts=SimpleNamespace(file_path="unused"))
        self.assertIsNone(text)
        text, _ = await provider.speech_to_text([], "s", artifacts=None)
        self.assertEqual(text, "")

    async def test_asr_stop_reports_failure_but_leaves_silence_alone(self):
        provider = object.__new__(ASRProvider)
        provider.stop_ws_connection = Mock()
        provider.speech_to_text_wrapper = AsyncMock(return_value=(None, None))
        conn = self.connection()
        conn.audio_format = "pcm"
        conn.voiceprint_provider = None
        with patch("core.providers.asr.base.enqueue_asr_report"), patch("core.providers.asr.base.startToChat", new_callable=AsyncMock) as chat:
            await provider.handle_voice_stop(conn, [b"pcm"])
            conn.websocket.send.assert_awaited_once()
            self.assertEqual(json.loads(conn.websocket.send.call_args.args[0])["code"], "stt")
            chat.assert_not_awaited()
            conn.websocket.send.reset_mock()
            provider.speech_to_text_wrapper.return_value = ("", None)
            await provider.handle_voice_stop(conn, [b"pcm"])
            conn.websocket.send.assert_not_awaited()

    async def test_stale_recognition_cannot_replace_new_turn(self):
        provider = object.__new__(ASRProvider)
        provider.stop_ws_connection = Mock()
        conn = self.connection()
        conn.audio_format = "pcm"
        conn.voiceprint_provider = None
        async def superseded(*args):
            conn.sentence_id = "newer"
            return None, None
        provider.speech_to_text_wrapper = superseded
        await provider.handle_voice_stop(conn, [b"pcm"])
        self.assertEqual(conn.sentence_id, "newer")
        conn.websocket.send.assert_not_awaited()

    async def test_recognition_after_barge_in_reports_a_real_service_failure(self):
        provider = object.__new__(ASRProvider)
        provider.stop_ws_connection = Mock()
        provider.speech_to_text_wrapper = AsyncMock(return_value=(None, None))
        conn = self.connection()
        conn.client_abort = True  # Previous assistant answer was interrupted.
        conn.audio_format = "pcm"
        conn.voiceprint_provider = None
        await provider.handle_voice_stop(conn, [b"pcm"])
        conn.websocket.send.assert_awaited_once()
        self.assertFalse(conn.client_abort)

    async def test_abort_during_recognition_keeps_the_cancelled_request_silent(self):
        provider = object.__new__(ASRProvider)
        provider.stop_ws_connection = Mock()
        conn = self.connection()
        conn.audio_format = "pcm"
        conn.voiceprint_provider = None
        async def cancelled(*args):
            conn._listen_generation = 1
            return None, None
        provider.speech_to_text_wrapper = cancelled
        await provider.handle_voice_stop(conn, [b"pcm"])
        conn.websocket.send.assert_not_awaited()
        self.assertEqual(conn.sentence_id, "new")

    def test_custom_persona_gets_the_same_polite_policy_once(self):
        conn = SimpleNamespace(dialogue=SimpleNamespace(update_system_message=Mock()))
        ConnectionHandler.change_system_prompt(conn, "Existing custom instructions")
        self.assertIn("Existing custom instructions", conn.prompt)
        self.assertIn("Xưng “mình”", conn.prompt)
        self.assertEqual(polite_prompt(conn.prompt).count(POLITE_MARKER), 1)
        enhanced = polite_prompt(conn.prompt + "\nDevice and weather context")
        self.assertIn("Device and weather context", enhanced)
        self.assertEqual(enhanced.count(POLITE_MARKER), 1)

    def test_streamed_tts_exhaustion_reports_the_synthesizing_turn(self):
        provider = object.__new__(CustomTTSProvider)
        provider.current_sentence_id = "old"
        provider.conn = self.connection()
        provider._retry_deadline = lambda: 0
        provider.speech_pcm = Mock(side_effect=TimeoutError())
        with patch("core.providers.tts.base.notify_service_error_from_worker") as notify:
            provider._speak_streamed("text", "text", Mock())
            notify.assert_called_once_with(provider.conn, "tts", "old")


if __name__ == "__main__":
    unittest.main()
