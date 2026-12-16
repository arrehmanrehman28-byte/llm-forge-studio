"""Observe the OS, request one bounded plan, gate its execution, report actual outcome."""
import json
from pathlib import Path
from providers.router import Planner
from safety.gate import SCHEMA, allowed, audit, validate
from safety.paths import inside
from tools import filesystem, gui, launcher, shell, system_info

PROMPT = ('Propose exactly one tool call as JSON: {"tool":"name","args":{...}}. '
          'Do not invent tools. shell supports only python-version. write creates new files only. '
          'search matches top-level filenames. Tools: ' + json.dumps({k: {p: t.__name__ for p,t in s.items()} for k,s in SCHEMA.items()}))


def step(goal: str, planner: Planner, root: Path, log: Path, dry: bool = True,
         desktop: bool = False, confirm=input) -> dict:
    plan = planner(PROMPT, json.dumps({'os': system_info.info(), 'goal': goal}))
    audit(log, {'planned': plan})
    try:
        name, a = validate(plan)
        path = inside(root, a['path']) if 'path' in a else root
        if name in {'click', 'type', 'capture'} and not desktop:
            raise ValueError('Desktop disabled')
        if name == 'shell' and a['command'] != 'python-version':
            raise ValueError('Command blocked')
        if name == 'open':
            launcher.validate(a['url'])
        if not allowed(plan, dry, confirm):
            result = {'status': 'dry-run' if dry else 'denied', 'plan': plan}
        else:
            calls = {'info': system_info.info, 'shell': lambda: shell.run(a['command'], root),
                     'read': lambda: filesystem.read(path), 'write': lambda: filesystem.write(path, a['text']),
                     'list': lambda: filesystem.listing(root), 'search': lambda: filesystem.listing(root, a['query']),
                     'open': lambda: launcher.launch(a['url'])}
            value = calls[name]() if name in calls else gui.execute(name, a, root)
            result = {'status': 'returned', 'value': value}
    except Exception as exc:
        result = {'status': 'error', 'message': str(exc)}
    audit(log, {'result': result})
    return result
