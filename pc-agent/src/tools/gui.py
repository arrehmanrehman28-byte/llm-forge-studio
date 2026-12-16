"""Optional interactive desktop adapter. No shortcuts or control characters."""
from pathlib import Path


def execute(action: str, args: dict, root: Path) -> str:
    import pyautogui as gui
    if action == 'capture':
        with (root / 'capture.png').open('xb') as f:
            gui.screenshot().save(f, format='PNG')
        return 'saved capture.png'
    if action == 'type':
        gui.write(args['text'], interval=0.04)
    elif action == 'click' and gui.onScreen(args['x'], args['y']):
        gui.click(args['x'], args['y'])
    else:
        raise ValueError('Invalid desktop action')
    return 'sent to desktop'
