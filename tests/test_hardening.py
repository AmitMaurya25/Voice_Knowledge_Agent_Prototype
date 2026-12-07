import dataclasses
from fastapi.testclient import TestClient
from app.main import create_app
from tests.support import make_settings

def test_production_requires_secret(monkeypatch):
    import pytest
    monkeypatch.delenv('APP_ACCESS_TOKEN', raising=False)
    with pytest.raises(RuntimeError):
        create_app(make_settings(app_env='production'))

def test_protected_deployment(monkeypatch):
    secret='a-long-test-secret-not-for-deployment'
    monkeypatch.setenv('APP_ACCESS_TOKEN',secret)
    with TestClient(create_app(make_settings(app_env='production'))) as c:
        assert c.get('/').status_code==401
        assert c.get('/',auth=('demo',secret)).status_code==200
        assert c.post('/v1/tickets',auth=('demo',secret),json={}).status_code==404
        assert c.get('/healthz').json()['provider_check']['state']=='local'
        assert c.get('/static/dashboard.html',auth=('demo',secret)).status_code==200

def test_failed_gemini_startup_falls_back(monkeypatch):
    async def fail(settings): raise RuntimeError('unavailable')
    monkeypatch.setattr('app.live_session.probe_live',fail)
    # Avoid external embedding requests by supplying a falsey-free dummy embedder through the factory? 
    # SDK is optional; the startup probe is explicitly mocked.
    monkeypatch.setattr('app.main.GeminiEmbedder',lambda *a: None)
    with TestClient(create_app(make_settings(app_env='development',gemini_api_key='fake'))) as c:
        assert c.get('/healthz').json()['mode']=='offline'
        with c.websocket_connect('/ws/session') as ws:
            assert ws.receive_json()['mode']=='offline'
