import platform


def info() -> dict:
    return dict(os=platform.system(), architecture=platform.machine())
