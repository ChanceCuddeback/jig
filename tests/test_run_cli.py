"""jig-run: load a part or study from a file, run it, write and record the results."""
from pathlib import Path

import pytest

import jig
from jig.run import load_target, main

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_load_target_from_a_script_passes_the_voxel():
    study = load_target(EXAMPLES / "bracket" / "bracket.py", voxel=6.0)
    assert isinstance(study, jig.Study) and study.domain.voxel == 6.0


def test_load_target_from_json_overrides_voxel_without_mutating(tmp_path):
    from bracket_generative import build_part
    part = build_part(5.0)
    path = tmp_path / "part.json"
    path.write_text(part.to_json())
    loaded = load_target(path, voxel=10.0)
    assert isinstance(loaded, jig.Part) and loaded.domain.voxel == 10.0
    assert load_target(path).domain.voxel == 5.0


def test_load_target_runs_a_script_that_defines_a_dataclass(tmp_path):
    """dataclasses look the class's module up in sys.modules, so the script
    must be registered there while it runs, as an import would be."""
    path = tmp_path / "with_dataclass.py"
    path.write_text(
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n"
        "from bracket_generative import build_part as _build\n\n"
        "@dataclass(frozen=True)\n"
        "class Options:\n"
        "    voxel: float = 5.0\n\n"
        "def build_part(voxel=None):\n"
        "    return _build(voxel or Options().voxel)\n")
    part = load_target(path, voxel=10.0)
    assert isinstance(part, jig.Part) and part.domain.voxel == 10.0


def test_load_target_rejects_a_script_without_a_builder(tmp_path):
    path = tmp_path / "nothing.py"
    path.write_text("x = 1\n")
    with pytest.raises(ValueError, match="build_part"):
        load_target(path)


def test_missing_file_is_an_error_not_a_traceback(tmp_path, capsys):
    assert main([str(tmp_path / "nope.json")]) == 1
    assert "no such file" in capsys.readouterr().err


@pytest.mark.parametrize("target, design", [
    ("bracket/bracket.py", "values.json"),
    ("bracket_generative/bracket_generative.py", "shape.json"),
])
def test_run_writes_results_and_records_the_run(tmp_path, target, design):
    out = tmp_path / "out"
    assert main([str(EXAMPLES / target), "--voxel", "8", "--maxiter", "2",
                 "--backend", "numpy", "--no-validate", "--out", str(out)]) == 0
    assert (out / design).exists() and (out / "result.json").exists()
    assert list(out.glob("*.stl"))
    runs = jig.list_runs(out / "runs")
    assert len(runs) == 1 and runs[0]["status"] in ("converged", "stopped")
