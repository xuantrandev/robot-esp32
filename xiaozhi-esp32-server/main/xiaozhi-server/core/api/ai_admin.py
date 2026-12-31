"""Local-file AI administration. Credentials never leave authenticated POST bodies."""
import asyncio
import copy
import hashlib
import hmac
import json
import secrets
import time
from pathlib import Path
from urllib.parse import urlsplit
import httpx
import yaml
from aiohttp import web
from config.config_loader import get_project_dir

class Admin:
    def __init__(self, config, ws):
        self.config, self.ws = config, ws
        self.root = Path(get_project_dir())
        self.sessions, self.attempts = {}, {}
        self.lock = asyncio.Lock()

    def register(self, app):
        app.router.add_get('/admin/ai', self.page)
        app.router.add_get('/admin/ai/', self.page)
        app.router.add_route('*', '/admin/ai/api/{action}', self.api)

    async def page(self, request):
        return web.FileResponse(self.root / 'core/api/ai_admin.html', headers={'Cache-Control':'no-store', 'Content-Security-Policy': "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'"})

    def saved(self):
        conf = yaml.safe_load((self.root / 'data/.config.yaml').read_text())
        selected = conf['LLM'][conf['selected_module']['LLM']]
        return conf, selected.get('providers') or [dict(selected, id='existing', name='Current provider')]

    def resolve(self, item, previous):
        old = next((p for p in previous if p.get('id') == item.get('id')), {})
        endpoint = str(item.get('base_url', '')).strip().rstrip('/')
        try:
            u = urlsplit(endpoint)
            valid = u.scheme in ('http','https') and u.hostname and not (u.username or u.password or u.query or u.fragment)
        except ValueError:
            valid = False
        if not valid or any(c.isspace() for c in endpoint):
            raise ValueError('Enter a valid HTTP(S) base URL')
        key = item.get('api_key') or old.get('api_key', '')
        if not isinstance(key, str) or any(c.isspace() for c in key):
            raise ValueError('Invalid key')
        return dict(id=old.get('id') or secrets.token_hex(12), name=str(item.get('name') or 'Provider')[:80],
                    type='openai', base_url=endpoint, api_key=key, model_name=str(item.get('model_name','')).strip(),
                    timeout=20, max_tokens=old.get('max_tokens',500), max_retries=0)

    async def api(self, request):
        headers = {'Cache-Control': 'no-store'}
        def result(obj, status=200):
            return web.json_response(obj, status=status, headers=headers)
        action = request.match_info['action']
        try:
            auth = json.loads((self.root / 'data/.ai-admin.json').read_text())
        except (OSError, ValueError):
            return result({'error':'Admin disabled. Run setup/configure-ai-admin.py locally.'}, 503)
        if request.method not in ('GET','POST') or (request.method == 'GET' and action != 'config'):
            return result({'error':'Method not allowed'},405)
        if request.method == 'POST':
            origin = request.headers.get('Origin')
            if origin and origin != f'{request.scheme}://{request.host}':
                return result({'error':'Invalid origin'},403)
            if request.content_type != 'application/json':
                return result({'error':'JSON required'},415)
        if action == 'login':
            now = time.monotonic()
            self.attempts = {k:v for k,v in self.attempts.items() if v[0] > now-300}
            peer = request.remote
            start, count = self.attempts.get(peer,(now,0))
            if count >= 5:
                return result({'error':'Try again in five minutes'},429)
            self.attempts[peer] = (start,count+1)
            body = await request.json()
            password = body.get('password','')
            if not isinstance(password,str) or len(password)>1024:
                return result({'error':'Invalid login'},401)
            digest = await asyncio.to_thread(hashlib.scrypt,password.encode(),salt=bytes.fromhex(auth['salt']),n=16384,r=8,p=1)
            if not hmac.compare_digest(digest.hex(),auth['hash']):
                return result({'error':'Invalid login'},401)
            self.attempts.pop(peer,None)
            self.sessions = {k:v for k,v in self.sessions.items() if v[0]>now}
            token, csrf = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
            self.sessions[token] = (now+3600,csrf)
            response = result({'csrf':csrf})
            response.set_cookie('ai_admin',token,httponly=True,samesite='Strict',secure=request.secure,path='/admin/ai',max_age=3600)
            return response
        session = self.sessions.get(request.cookies.get('ai_admin'))
        if not session or session[0]<time.monotonic():
            return result({'error':'Login required'},401)
        if request.method == 'POST' and not hmac.compare_digest(request.headers.get('X-CSRF-Token',''),session[1]):
            return result({'error':'Invalid CSRF token'},403)
        if action == 'logout':
            self.sessions.pop(request.cookies.get('ai_admin'),None)
            return result({'ok':True})
        async with self.lock:
            try:
                conf, previous = self.saved()
                if action == 'config' and request.method == 'GET':
                    return result({'providers':[{k:v for k,v in p.items() if k in ('id','name','base_url','model_name')} | {'key_set':bool(p.get('api_key'))} for p in previous], 'csrf':session[1]})
                body = await request.json()
                if action in ('models','test'):
                    p = self.resolve(body,previous)
                    async with httpx.AsyncClient(timeout=20,follow_redirects=False) as client:
                        if action == 'models':
                            response = await client.get(p['base_url']+'/models',headers={'Authorization':'Bearer '+p['api_key']})
                            response.raise_for_status()
                            ids = sorted({x['id'] for x in response.json()['data'] if isinstance(x.get('id'),str)})
                            return result({'models':ids})
                    if not p['model_name']:
                        raise ValueError('Select or enter a model')
                    from core.providers.llm.chain import ProviderChain
                    provider = ProviderChain([p])
                    def test():
                        return bool(''.join(provider.response('',[{'role':'user','content':'Say OK briefly.'}])))
                    ok = await asyncio.to_thread(test)
                    return result({'ok':ok})
                if action == 'config' and request.method == 'POST':
                    items = body.get('providers')
                    if not isinstance(items,list) or not 1<=len(items)<=10:
                        raise ValueError('Configure between one and ten providers')
                    providers = [self.resolve(p,previous) for p in items]
                    if any(not p['model_name'] for p in providers) or len({p['id'] for p in providers}) != len(providers):
                        raise ValueError('Each provider needs a model and a unique identity')
                    from core.providers.llm.chain import ProviderChain
                    chain = ProviderChain(providers)
                    updated = copy.deepcopy(conf)
                    updated['selected_module']['LLM'] = 'WebProviders'
                    updated['LLM']['WebProviders'] = {'type':'openai','providers':providers}
                    target = self.root / 'data/.config.yaml'
                    temporary = target.with_name('.config.yaml.'+secrets.token_hex(8))
                    try:
                        import os
                        with os.fdopen(os.open(temporary,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'w') as f:
                            yaml.safe_dump(updated,f,allow_unicode=True,sort_keys=False)
                            f.flush()
                            os.fsync(f.fileno())
                        temporary.replace(target)
                    finally:
                        temporary.unlink(missing_ok=True)
                    self.ws.config['selected_module']['LLM'] = 'WebProviders'
                    self.ws.config['LLM']['WebProviders'] = updated['LLM']['WebProviders']
                    self.ws._llm = chain
                    return result({'ok':True})
                return result({'error':'Unknown operation'},404)
            except ValueError as e:
                return result({'error':str(e) if not isinstance(e,json.JSONDecodeError) else 'Invalid JSON'},400)
            except Exception:
                return result({'error':'Operation failed. Check endpoint, credentials and model.'},400)
