"""Save trained model state for later inspection: every array and plain-Python attribute of the given modules."""

import os
import pickle

import mlx.core as mx
import numpy as np

_PLAIN = (bool, int, float, str, dict, list, tuple, set, type(None), np.generic)


def save_modules(path: str, modules: dict, **extra) -> list[str]:
    """Write `modules` ({name: object}) and `extra` arrays to a compressed .npz; returns attributes that were skipped.

    Arrays are stored as "<module>.<attr>"; plain attributes are pickled together under "_plain".
    """
    arrays, plain, skipped = {k: np.asarray(v) for k, v in extra.items()}, {}, []
    for mod, obj in modules.items():
        for attr, v in vars(obj).items():
            key = f"{mod}.{attr}"
            if isinstance(v, (np.ndarray, mx.array)):
                arrays[key] = np.array(v)
            elif isinstance(v, _PLAIN):
                try:
                    pickle.dumps(v)
                    plain[key] = v
                except Exception:
                    skipped.append(key)
            else:
                skipped.append(key)
    arrays["_plain"] = np.frombuffer(pickle.dumps(plain), dtype=np.uint8)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)
    return skipped


def load_state(path: str) -> dict:
    """{"<module>.<attr>": value}. Only open files you created yourself: plain attributes are unpickled."""
    with np.load(path) as z:
        out = {k: z[k] for k in z.files if k != "_plain"}
        out.update(pickle.loads(z["_plain"].tobytes()))
    return out
