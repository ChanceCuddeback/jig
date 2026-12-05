"""The PyVista viewer (jig-view), drawn off screen."""

import queue
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

pv = pytest.importorskip("pyvista", reason="the viewer needs the view extra")

import jig  # noqa: E402
from jig import view as V  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bracket import build_study  # noqa: E402
from test_events import stress_part  # noqa: E402


def ball_grid(mirror=None):
    g = {"id": "g", "role": "analysis", "shape": [12, 12, 12], "origin": [0.0, 0.0, 0.0],
         "h": 1.0, "mirror": mirror}
    c = jig.events.element_centers(g)
    rho = (np.linalg.norm(c - 6.0, axis=1) < 4.0).astype(float)
    return g, rho, c


def test_surface_of_a_ball_is_closed_and_in_place():
    g, rho, _ = ball_grid()
    s = V.surface(g, rho)
    assert s.n_points > 0 and s.n_open_edges == 0
    np.testing.assert_allclose(s.center, [6, 6, 6], atol=0.1)
    lo, hi = np.array(s.bounds[::2]), np.array(s.bounds[1::2])
    assert np.all(np.abs((hi - lo) / 2 - 4.0) < 1.0)          # radius 4, to a voxel


def test_surface_closes_where_material_meets_the_domain_boundary():
    g = {"shape": [4, 4, 4], "origin": [0, 0, 0], "h": 1.0, "mirror": None}
    s = V.surface(g, np.ones(64))
    assert s.n_open_edges == 0
    np.testing.assert_allclose(s.bounds, [0, 4, 0, 4, 0, 4], atol=0.51)


def test_mirrored_grid_is_reflected_about_its_low_face():
    g, rho, c = ball_grid(mirror="y")          # the half y >= 0 of a ball centred at y = 6
    s = V.surface(g, rho)
    assert s.bounds[2] == pytest.approx(-s.bounds[3], abs=1e-6)
    assert s.n_open_edges == 0


def test_void_stress_never_colours_the_surface():
    g, rho, c = ball_grid()
    vm = np.where(rho > 0, 50.0, 1e6)            # void elements carry meaningless stress
    s = V.surface(g, rho, vm)
    assert s["von_mises"].max() == pytest.approx(50.0)


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    root = tmp_path_factory.mktemp("runs")
    jig.generate(stress_part(), maxiter=8, beta_every=4, check_voxel=2.5, check_rounds=1,
                 refine_iters=3, verbose=False, on_event=jig.Recorder(root, fields_every=3))
    jig.optimize(build_study(voxel=8.0), rounds=1, maxiter=2, verbose=False,
                 on_event=jig.Recorder(root))
    runs = jig.list_runs(root)
    return root, {r["kind"]: Path(r["path"]) for r in runs}


def view_of(path) -> V.RunView:
    v = V.RunView(off_screen=True, window_size=(900, 360))
    for ev in jig.RunReader(path).events():
        v.feed(ev)
    v.draw()
    return v


def test_generate_view_draws_model_check_and_history(recorded):
    _, runs = recorded
    v = view_of(runs["generate"])
    assert set(v.views) == {"model", "check", "chart"}
    names = {n for r in v.plotter.renderers for n in r.actors}
    assert {"model", "check"} <= names
    chosen = v.finished.data["result"]["chosen_round"]
    assert v.check.data["round"] == chosen                     # the design generate returned
    assert v.fields is v.finished                              # its final density last
    n = len(v.x)
    assert all(len(ys) == n for ys in v.series.values())
    assert "generate" in v.chart.title and v.finished.data["status"] in v.chart.title
    img = v.plotter.screenshot(return_img=True)
    assert img.std() > 10                                       # something was drawn


def test_thinned_evaluations_keep_the_last_drawable_frame(recorded):
    _, runs = recorded
    v = V.RunView(off_screen=True)
    for ev in jig.RunReader(runs["generate"]).events():
        v.feed(ev)
        if ev.type == "evaluation" and ev.data["index"] == 4:   # fields_every=3: 3 had arrays
            break
    assert v.evaluation.data["index"] == 4 and v.fields.data["index"] == 3
    v.draw()


def test_optimize_view_has_no_check_panel(recorded):
    _, runs = recorded
    v = view_of(runs["optimize"])
    assert set(v.views) == {"model", "chart"}


def test_drain_shows_reader_errors_instead_of_raising(recorded):
    _, runs = recorded
    q = queue.Queue()
    for ev in jig.RunReader(runs["optimize"]).events():
        q.put(ev)
    q.put(TimeoutError("no event for 60 s"))
    v = V.RunView(off_screen=True)
    assert v.drain(q) and not v.drain(q)
    v.draw()
    assert "no event for 60 s" in v.chart.title


def test_find_run_picks_the_newest_or_waits_for_the_next(recorded, tmp_path):
    root, runs = recorded
    assert V.find_run(runs["generate"]) == runs["generate"]
    assert V.find_run(root) == runs["optimize"]                 # started last
    with pytest.raises(TimeoutError):
        V.find_run(root, next_run=True, poll=0.05, timeout=0.3)
    found = {}
    t = threading.Thread(target=lambda: found.setdefault(
        "path", V.find_run(tmp_path, poll=0.05, timeout=60)))
    t.start()
    jig.optimize(build_study(voxel=8.0), rounds=1, maxiter=1, verbose=False,
                 on_event=jig.Recorder(tmp_path), run_id="late")
    t.join()
    assert found["path"].name == "late"


def test_cli_saves_a_screenshot(recorded, tmp_path):
    _, runs = recorded
    out = tmp_path / "view.png"
    assert V.main([str(runs["generate"]), "--screenshot", str(out)]) == 0
    assert out.stat().st_size > 10_000
