import json
import os
import tempfile
from pathlib import Path


def commit(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(obj, allow_nan=False, indent=2)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False, encoding='utf8') as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def allowed(config, sides, sig, price):
    if sig.symbol in sides or len(sides) >= config.max_open_positions:
        return False
    if list(sides.values()).count(sig.side) >= config.max_same_side:
        return False
    if sig.side not in ('long', 'short') or not sig.stop_loss or not sig.take_profit:
        return False
    lo,hi = (sig.stop_loss,sig.take_profit) if sig.side=='long' else (sig.take_profit,sig.stop_loss)
    return 0 < lo < price < hi < float('inf')

from contextlib import contextmanager


@contextmanager
def exclusive(path):
    """OS releases the lock on process exit, including a crash."""
    with open(path, 'a+b') as f:
        f.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f.fileno(),fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
