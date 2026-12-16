"""Explicit routing only: never silently send local prompts to a cloud fallback."""
import json
import os
from typing import Callable
from urllib.request import Request, urlopen
from urllib.parse import urlsplit

Planner = Callable[[str, str], dict]


def route(provider: str, endpoint: str, model: str) -> Planner:
    url = urlsplit(endpoint)
    if provider not in {'ollama', 'compatible'} or (url.scheme != 'https' and not
            (url.scheme == 'http' and url.hostname in {'localhost', '127.0.0.1', '::1'})):
        raise ValueError('Expected a supported provider and HTTPS or local endpoint')

    def plan(system: str, goal: str) -> dict:
        body = dict(model=model, messages=[dict(role='system', content=system), dict(role='user', content=goal)])
        headers = {'Content-Type': 'application/json'}
        if provider == 'ollama':
            suffix = '/api/chat'
            body.update(format='json', stream=False)
        else:
            suffix = '/chat/completions'
            if key := os.getenv('MODEL_API_KEY'):
                headers['Authorization'] = 'Bearer ' + key
        request = Request(endpoint.rstrip('/') + suffix, json.dumps(body).encode(), headers)
        from urllib.request import build_opener, HTTPRedirectHandler
        class NoRedirect(HTTPRedirectHandler):
            def redirect_request(self, *args):
                return None
        with build_opener(NoRedirect()).open(request, timeout=60) as response:
            payload = json.loads(response.read(65537))
        msg = payload['message'] if provider == 'ollama' else payload['choices'][0]['message']
        return json.loads(msg['content'])
    return plan
