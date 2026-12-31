"""Device discovery ordering, session-local instructions, calls and explicit failures."""
import asyncio
import json
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.providers.tools.device_mcp.mcp_client import MCPClient
from core.providers.tools.device_mcp import mcp_handler
from core.providers.tools.device_mcp.mcp_executor import DeviceMCPExecutor
from core.providers.tools.device_mcp.readiness import wait_for_device_tools, with_device_instructions
from plugins_func.register import Action


class DeviceControls(unittest.IsolatedAsyncioTestCase):
    def connection(self):
        client = MCPClient()
        conn = SimpleNamespace(features={'mcp': True}, mcp_client=client, config={})
        sent = []

        async def send(frame):
            sent.append(json.loads(frame))
        conn.websocket = SimpleNamespace(send=send)
        return conn, client, sent

    async def test_readiness_after_cache_refresh_and_immediate_first_turn(self):
        conn, client, _ = self.connection()
        order = []
        conn.func_handler = SimpleNamespace(
            tool_manager=SimpleNamespace(refresh_tools=lambda: order.append('refresh')),
            current_support_functions=lambda: order.append('list'),
        )
        waiter = asyncio.create_task(asyncio.to_thread(wait_for_device_tools, conn, .5))
        await asyncio.sleep(.01)
        self.assertFalse(waiter.done())
        await mcp_handler.handle_mcp_message(conn, client, {'id': 2, 'result': {'tools': [{
            'name': 'self.device.get_status', 'description': 'Read speaker',
            'inputSchema': {'type': 'object', 'properties': {}}
        }]}})
        await waiter
        self.assertEqual(order, ['refresh', 'list'])
        self.assertTrue(client.ready_event.is_set())
        self.assertIn('self_device_get_status', DeviceMCPExecutor(conn).get_tools())

    async def test_rpc_result_and_error_reach_the_waiting_tool(self):
        conn, client, sent = self.connection()
        await client.add_tool({'name': 'self_audio_set_volume', 'description': 'volume', 'inputSchema': {}})
        await client.set_ready(True)
        executor = DeviceMCPExecutor(conn)
        for failure in (False, True):
            task = asyncio.create_task(executor.execute(conn, 'self_audio_set_volume', {'percent': 39}))
            while not sent:
                await asyncio.sleep(.001)
            payload = sent.pop()['payload']
            self.assertGreaterEqual(payload['id'], 3)
            result = {'content': [{'type': 'text', 'text': '{"ok":true,"percent":40}'}]}
            if failure:
                result.update(isError=True, error='Hardware refused')
            await mcp_handler.handle_mcp_message(conn, client, {'id': payload['id'], 'result': result})
            outcome = await task
            self.assertEqual(outcome.action, Action.ERROR if failure else Action.REQLLM)
            if not failure:
                self.assertEqual(json.loads(outcome.result)['percent'], 40)
            self.assertEqual(client.call_results, {})

    async def test_timeout_cleans_pending_call(self):
        conn, client, _ = self.connection()
        await client.add_tool({'name': 'self_device_get_status', 'description': 'status', 'inputSchema': {}})
        await client.set_ready(True)
        with self.assertRaises(TimeoutError):
            await mcp_handler.call_mcp_tool(conn, client, 'self_device_get_status', timeout=.01)
        self.assertFalse(client.call_results)

    async def test_timeout_prompt_is_fresh_and_does_not_replace_persona(self):
        conn, client, _ = self.connection()
        await asyncio.to_thread(wait_for_device_tools, conn, .01)
        original = [{'role': 'system', 'content': 'My persona'}, {'role': 'user', 'content': 'IP?'}]
        pending = with_device_instructions(conn, original)
        self.assertIn('chưa sẵn sàng', pending[0]['content'])
        self.assertTrue(pending[0]['content'].startswith('My persona'))
        await client.set_ready(True)
        ready = with_device_instructions(conn, original)
        self.assertNotIn('chưa sẵn sàng', ready[0]['content'])
        self.assertEqual(original[0]['content'], 'My persona')
        conn.features = {}
        self.assertIs(with_device_instructions(conn, original), original)

    async def test_read_only_bluetooth_instructions_follow_discovered_capabilities(self):
        conn, client, _ = self.connection()
        await client.add_tool({'name': 'self_device_get_status', 'description': 'status', 'inputSchema': {}})
        await client.set_ready(True)
        result = with_device_instructions(conn, [{'role': 'system', 'content': 'Persona'}])
        self.assertIn('không có công cụ thay đổi Bluetooth', result[0]['content'])
        self.assertIn('control_error', result[0]['content'])
        self.assertTrue(result[0]['content'].startswith('Persona'))

    async def test_excluded_tools_stay_excluded(self):
        conn, client, _ = self.connection()
        conn.config['mcp_device_exclude_tools'] = ['self_audio_set_volume']
        await client.add_tool({'name': 'self_audio_set_volume', 'description': 'volume', 'inputSchema': {}})
        self.assertEqual(DeviceMCPExecutor(conn).get_tools(), {})


if __name__ == '__main__':
    unittest.main()
