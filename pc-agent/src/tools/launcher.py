import webbrowser
from urllib.parse import urlsplit


def validate(url: str) -> None:
    u = urlsplit(url)
    if u.scheme != 'https' or not u.hostname or u.username or not url.isascii() or any(c.isspace() or ord(c)<32 or c in '\\"\'' for c in url):
        raise ValueError('Expected an HTTPS URL')


def launch(url: str) -> bool:
    validate(url)
    return webbrowser.open_new_tab(url)
