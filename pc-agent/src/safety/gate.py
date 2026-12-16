import json
from pathlib import Path
from typing import Callable

SCHEMA = {'info': {}, 'list': {}, 'search': {'query': str}, 'read': {'path': str},
          'write': {'path': str, 'text': str}, 'shell': {'command': str}, 'open': {'url': str},
          'click': {'x': int, 'y': int}, 'type': {'text': str}, 'capture': {}}


def validate(plan: dict) -> tuple[str, dict]:
    if not isinstance(plan, dict) or set(plan) != {'tool', 'args'}:
        raise ValueError('Expected exactly tool and args')
    name, args = plan['tool'], plan['args']
    schema = SCHEMA.get(name) if isinstance(name, str) else None
    if schema is None or not isinstance(args, dict) or args.keys() != schema.keys():
        raise ValueError('Unknown tool or incorrect arguments')
    for k, typ in schema.items():
        v = args[k]
        if type(v) is not typ or (typ is str and len(v) > 8192):
            raise ValueError('Invalid argument type or size')
    if name == 'type' and (not args['text'].isascii() or not args['text'].isprintable()):
        raise ValueError('Printable ASCII only')
    return name, args


def audit(log: Path, record: dict) -> None:
    with log.open('a', encoding='utf8') as f:
        f.write(json.dumps(record, ensure_ascii=True) + '\n')


def allowed(plan: dict, dry: bool, confirm: Callable[[str], str]) -> bool:
    return not dry and confirm('Execute ' + json.dumps(plan) + '? Type YES: ') == 'YES'
