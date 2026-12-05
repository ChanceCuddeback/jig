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
                 "--backend", "numpy", "--out", str(out)]) == 0
    assert (out / design).exists() and (out / "result.json").exists()
    assert list(out.glob("*.stl"))
    runs = jig.list_runs(out / "runs")
    assert len(runs) == 1 and runs[0]["status"] in ("converged", "stopped")
