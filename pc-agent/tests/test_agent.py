import json
import tempfile
import unittest
from pathlib import Path
from agent.loop import step
from safety.gate import validate
from safety.paths import inside


class GuardTests(unittest.TestCase):
    def test_paths(self):
        for unsafe in ('../secret', '/abs', 'C:secret', 'CON.txt', 'a\\b'):
            with self.assertRaises(ValueError):
                inside(Path.cwd(), unsafe)

    def test_schema(self):
        for plan in ({'tool':'click','args':{'x':True,'y':0}}, {'tool':'list','args':{'extra':1}}):
            with self.assertRaises(ValueError):
                validate(plan)

    def test_guarded_write(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / 'work'
            root.mkdir()
            log = root.parent / 'audit'
            plan = lambda *_: {'tool':'write','args':{'path':'demo','text':'ok'}}
            for dry, answer, status in [(True,'YES','dry-run'),(False,'no','denied'),(False,'YES','returned')]:
                result = step('', plan, root, log, dry, confirm=lambda _: answer)
                self.assertEqual(result['status'], status)
                self.assertEqual((root/'demo').exists(), status == 'returned')
            self.assertEqual(len([json.loads(s) for s in log.read_text().splitlines()]), 6)
