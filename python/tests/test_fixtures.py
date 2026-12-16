import json
import subprocess
import sys
from pathlib import Path

import pytest

from neural_atlas.natlas.validate import validate_natlas

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "python" / "scripts" / "make_fixtures.py"
COMMITTED = ROOT / "examples" / "fixtures"
NAMES = [
    "tiny-valid.natlas",
    "tiny-bad-checksum.natlas",
    "tiny-bad-path.natlas",
    "tiny-bad-version.natlas",
    "tiny-bad-shape.natlas",
    "expected.json",
]


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    out = tmp_path_factory.mktemp("fixtures")
    subprocess.run(
        [sys.executable, str(SCRIPT), "--out", str(out), "--deterministic"],
        check=True,
        cwd=ROOT / "python",
    )
    return out


def test_generated_fixtures_validate_as_expected(generated):
    assert validate_natlas(generated / "tiny-valid.natlas") == []
    for name, text in (
        ("tiny-bad-checksum.natlas", "checksum"),
        ("tiny-bad-path.natlas", "path"),
        ("tiny-bad-version.natlas", "schema_version"),
        ("tiny-bad-shape.natlas", "shape"),
    ):
        problems = validate_natlas(generated / name)
        assert any(text in p for p in problems), (name, problems)


def test_fixtures_are_small_and_synthetic(generated):
    import zipfile

    for name in NAMES:
        assert (generated / name).stat().st_size <= 200_000, name
    with zipfile.ZipFile(generated / "tiny-valid.natlas") as z:
        assert json.loads(z.read("manifest.json"))["provenance"] == "synthetic"


def test_expected_json_shape(generated):
    exp = json.loads((generated / "expected.json").read_text())
    assert len(exp["layer0_values"]) == 3 and len(exp["layer0_values"][0]) == 8
    assert exp["tokens"]
    assert "layer0_percentiles_all" in exp["stats_headline"]


def test_deterministic_and_matches_committed(generated):
    for name in NAMES:
        assert (COMMITTED / name).read_bytes() == (generated / name).read_bytes(), name
