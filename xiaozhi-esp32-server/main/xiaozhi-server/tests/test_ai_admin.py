import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
import yaml
from core.api.ai_admin import Admin

class AdminTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);(self.root/'data').mkdir()
        self.conf={'selected_module':{'LLM':'Old'},'LLM':{'Old':{'type':'openai','base_url':'http://127.0.0.1:9/v1','model_name':'old','api_key':'private-key'}},'unrelated':42}
        (self.root/'data/.config.yaml').write_text(yaml.safe_dump(self.conf))
        salt=b'1234567890123456';digest=hashlib.scrypt(b'password',salt=salt,n=16384,r=8,p=1)
        (self.root/'data/.ai-admin.json').write_text(json.dumps({'salt':salt.hex(),'hash':digest.hex()}))
        self.admin=Admin(self.conf,SimpleNamespace(config=self.conf,_llm=None));self.admin.root=self.root
        app=web.Application();self.admin.register(app);self.client=TestClient(TestServer(app));await self.client.start_server()
    async def asyncTearDown(self):
        await self.client.close();self.tmp.cleanup()
    async def login(self):
        r=await self.client.post('/admin/ai/api/login',json={'password':'password'});self.assertEqual(r.status,200)
        return {'X-CSRF-Token':(await r.json())['csrf']}
    async def test_access_and_redaction(self):
        r=await self.client.get('/admin/ai/api/config');self.assertEqual(r.status,401)
        await self.login();r=await self.client.get('/admin/ai/api/config');s=await r.text();self.assertNotIn('private-key',s);self.assertIn('key_set',s)
    async def test_csrf_and_save(self):
        headers=await self.login();payload={'providers':[{'id':'existing','base_url':'http://127.0.0.1:9/v1','model_name':'new','api_key':''}]}
        r=await self.client.post('/admin/ai/api/config',json=payload);self.assertEqual(r.status,403)
        r=await self.client.post('/admin/ai/api/config',json=payload,headers=headers);self.assertEqual(r.status,200,await r.text())
        conf=yaml.safe_load((self.root/'data/.config.yaml').read_text());p=conf['LLM']['WebProviders']['providers'][0];self.assertEqual(p['api_key'],'private-key');self.assertEqual(conf['unrelated'],42)
        self.assertEqual((self.root/'data/.config.yaml').stat().st_mode&0o777,0o600)
        self.assertIsNotNone(self.admin.ws._llm)
    async def test_disabled_and_origin(self):
        (self.root/'data/.ai-admin.json').unlink();r=await self.client.post('/admin/ai/api/login',json={'password':'password'});self.assertEqual(r.status,503)
    async def test_bad_login_and_origin(self):
        r=await self.client.post('/admin/ai/api/login',json={'password':'password'},headers={'Origin':'http://evil.invalid'});self.assertEqual(r.status,403)
        for i in range(5):
            r=await self.client.post('/admin/ai/api/login',json={'password':'wrong'});self.assertEqual(r.status,401)
        r=await self.client.post('/admin/ai/api/login',json={'password':'password'});self.assertEqual(r.status,429)
    async def test_model_discovery_and_failure(self):
        from unittest.mock import patch, AsyncMock, Mock
        headers=await self.login()
        payload={'id':'existing','base_url':'http://127.0.0.1:9/v1'}
        response=Mock();response.json.return_value={'data':[{'id':'b'},{'id':'a'},{'id':'b'}]}
        fake=AsyncMock();fake.get.return_value=response
        with patch('core.api.ai_admin.httpx.AsyncClient') as cls:
            cls.return_value.__aenter__.return_value=fake
            r=await self.client.post('/admin/ai/api/models',json=payload,headers=headers)
            self.assertEqual((await r.json())['models'],['a','b'])
            fake.get.side_effect=OSError('private-key')
            r=await self.client.post('/admin/ai/api/models',json=payload,headers=headers)
            self.assertEqual(r.status,400);self.assertNotIn('private-key',await r.text())
