import importlib.util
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


def test_committed_colour_golden_is_up_to_date():
    assert COMMITTED.read_text(encoding="utf-8") == _load().render()
