import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REVISION = 'c164ec4303cc20ddcfbd1b57de366a481811d1e5'
UPSTREAM = 'https://github.com/THUwangcy/ReChorus.git'


def framework_root():
    for path in (ROOT.parent / 'ReChorus-master', ROOT / 'ReChorus-master'):
        if (path / 'src' / 'helpers' / 'BaseRunner.py').is_file():
            return path
    raise FileNotFoundError('找不到 ReChorus。请先运行 python framework.py。')


def use_framework():
    src = str(framework_root() / 'src')
    if src not in sys.path:
        sys.path.insert(0, src)


if __name__ == '__main__':
    try:
        path = framework_root()
    except FileNotFoundError:
        path = ROOT / 'ReChorus-master'
        if not path.exists():
            subprocess.run(['git', 'clone', '--no-checkout', UPSTREAM, str(path)], check=True)
        subprocess.run(['git', '-C', str(path), 'checkout', '--detach', REVISION], check=True)
    print(path)
