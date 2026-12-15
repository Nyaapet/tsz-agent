"""Offline provider and authenticated API client for candidate assistant tests."""

import json
from contextlib import asynccontextmanager

import httpx

from tsz_agent.app import create_app
from tsz_agent.supervisor import gateway


@asynccontextmanager
async def chat_client(store, settings, monkeypatch, payload, proposal):
    calls = []

    async def provider(req):
        calls.append(json.loads(req.content))
        if event := getattr(provider, "block", None):
            event[0].set()
            await event[1].wait()
        if replies := getattr(provider, "replies", None):
            content, finish = replies.pop(0)
        elif proposal:
            content, finish = json.dumps(proposal), "stop"
        else:
            return httpx.Response(502)
        return httpx.Response(
            200,
            json={
                "model": "deepseek-flash",
                "choices": [{"finish_reason": finish, "message": {"content": content}}],
                "usage": {"prompt_tokens": 15, "completion_tokens": 8},
            },
        )

    monkeypatch.setattr(
        gateway, "_direct_http", lambda: httpx.AsyncClient(transport=httpx.MockTransport(provider))
    )
    headers = {
        "Authorization": "Bearer " + settings.api_token.get_secret_value(),
        "x-tsz-next-shared-candidates": "v1",
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(create_app(settings, store)),
        headers=headers,
        base_url="http://agent.test",
    ) as client:
        yield client, payload, proposal, calls, provider
