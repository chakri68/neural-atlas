import importlib.util
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "python" / "scripts" / "make_colour_golden.py"
COMMITTED = ROOT / "examples" / "fixtures" / "colour-golden.json"


def _load():
    spec = importlib.util.spec_from_file_location("make_colour_golden", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _assert_close(a, b, path="$"):
    if isinstance(a, dict):
        assert isinstance(b, dict)
        assert a.keys() == b.keys(), path
        for k in a:
            _assert_close(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert isinstance(b, list)
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            _assert_close(x, y, f"{path}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        assert math.isclose(a, b, rel_tol=0, abs_tol=1e-12), path
    else:
        assert a == b, path


def test_committed_colour_golden_is_up_to_date():
    committed = json.loads(COMMITTED.read_text(encoding="utf-8"))
    fresh = json.loads(_load().render())
    _assert_close(committed, fresh)
