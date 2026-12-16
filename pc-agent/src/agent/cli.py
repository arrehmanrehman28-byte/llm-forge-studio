import argparse
import json
import os
from pathlib import Path
from agent.loop import step
from providers.router import route


def main() -> None:
    parser = argparse.ArgumentParser(description='One supervised PC action per invocation')
    parser.add_argument('--demo', action='store_true')
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('goal', nargs='?')
    args = parser.parse_args()
    try:
        if args.demo:
            cfg = {}
            planner = lambda *_: {'tool': 'write', 'args': {'path': 'hello.txt', 'text': 'Hello!'}}
        else:
            if not args.goal:
                parser.error('supply a goal or --demo')
            import yaml
            from dotenv import load_dotenv
            load_dotenv('.env')
            cfg = yaml.safe_load(Path(args.config).read_text())
            planner = route(cfg['provider'], cfg['endpoint'], cfg['model'])
        root = Path(cfg.get('workspace', 'workspace')).resolve()
        log = Path('agent-audit.jsonl').resolve()
        if log.is_relative_to(root):
            raise ValueError('Keep audit outside workspace')
        root.mkdir(parents=True, exist_ok=True)
        result = step(args.goal or '', planner, root, log, args.demo or os.getenv('DRY_RUN','true').lower() != 'false', cfg.get('desktop') is True)
        print(json.dumps(result, indent=2))
        if result['status'] == 'error':
            raise SystemExit(1)
    except Exception as exc:
        parser.exit(1, f'Agent stopped: {ascii(str(exc))}\n')


if __name__ == '__main__':
    main()
