import json
import tempfile
import unittest
from http.client import HTTPConnection
from http.server import HTTPServer
from pathlib import Path
from threading import Thread

from agent.api import handler


class ApiTests(unittest.TestCase):
    def test_preview_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def planner(*_):
                return {'tool': 'write', 'args': {'path': 'target', 'text': 'sample'}}
            with HTTPServer(('127.0.0.1', 0), handler(planner, root, root/'audit', 'secret')) as srv:
                worker = Thread(target=srv.serve_forever)
                worker.start()
                try:
                    for token, body, status in [('bad', {'goal':'write'}, 401),
                                                ('secret', {'goal':'write', 'dry':False}, 400),
                                                ('secret', {'goal':'write'}, 200)]:
                        conn = HTTPConnection(*srv.server_address, timeout=3)
                        conn.request('POST', '/v1/plans', json.dumps(body), {'Content-Type':'application/json', 'Authorization':f'Bearer {token}'})
                        response = conn.getresponse()
                        self.assertEqual(response.status, status)
                        if status == 200:
                            self.assertEqual(json.load(response)['status'], 'dry-run')
                        conn.close()
                    self.assertFalse((root/'target').exists())
                    self.assertEqual(len((root/'audit').read_text().splitlines()), 2)
                finally:
                    srv.shutdown()
                    worker.join()
