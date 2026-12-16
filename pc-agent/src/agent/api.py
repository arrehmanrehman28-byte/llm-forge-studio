"""Local HTTP interface for previewing (never executing) an agent plan."""
import argparse
import hmac
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from agent.loop import step
from providers.router import Planner, route


def handler(planner: Planner, root: Path, log: Path, token: str):
    if not token or not token.isascii():
        raise ValueError('Set FORGE_API_TOKEN to a private ASCII token')

    class API(BaseHTTPRequestHandler):
        timeout = 10

        def reply(self, status: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == '/health':
                self.reply(200, {'status': 'ok', 'mode': 'preview-only'})
            else:
                self.reply(404, {'error': 'not found'})

        def do_POST(self):
            if self.path != '/v1/plans':
                return self.reply(404, {'error': 'not found'})
            if not hmac.compare_digest(self.headers.get('Authorization', '').encode(),
                                       f'Bearer {token}'.encode()):
                return self.reply(401, {'error': 'invalid bearer token'})
            if self.headers.get_content_type() != 'application/json':
                return self.reply(415, {'error': 'expected application/json'})
            try:
                length = int(self.headers.get('Content-Length', ''))
                if not 0 < length <= 16384:
                    return self.reply(413, {'error': 'body must be 1-16384 bytes'})
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict) or set(body) != {'goal'} or not isinstance(body['goal'], str) or not body['goal'].strip():
                    raise ValueError
            except (ValueError, RecursionError):
                return self.reply(400, {'error': 'expected JSON object with one nonempty goal string'})
            try:
                result = step(body['goal'], planner, root, log, dry=True)
            except OSError:
                return self.reply(503, {'error': 'provider or local storage unavailable'})
            except (ValueError, KeyError, IndexError, TypeError):
                return self.reply(502, {'error': 'invalid provider response'})
            self.reply(422 if result['status'] == 'error' else 200, result)

    return API


def main() -> None:
    import yaml
    from dotenv import load_dotenv

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--port', default=8765, type=int)
    args = parser.parse_args()
    load_dotenv('.env')
    try:
        cfg = yaml.safe_load(Path(args.config).read_text())
        planner = route(cfg['provider'], cfg['endpoint'], cfg['model'])
        root = Path(cfg.get('workspace', 'workspace')).resolve()
        log = Path('agent-audit.jsonl').resolve()
        if log.is_relative_to(root):
            raise ValueError('Keep audit outside workspace')
        api = handler(planner, root, log, os.getenv('FORGE_API_TOKEN', ''))
        with HTTPServer(('127.0.0.1', args.port), api) as server:
            print(f'Preview API: http://127.0.0.1:{server.server_port}', flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except (ValueError, OSError, KeyError, yaml.YAMLError) as exc:
        parser.exit(1, f'API stopped: {ascii(str(exc))}\n')
