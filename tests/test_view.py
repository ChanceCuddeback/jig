"""The PyVista viewer (jig-view), drawn off screen.

The live-window test opens a real window; it runs only with
JIG_TEST_WINDOWS=1."""

import os
import queue
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

pv = pytest.importorskip("pyvista", reason="PyVista is not installed")

import jig  # noqa: E402
from jig import view as V  # noqa: E402
from jig.events import Event  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bracket import build_study  # noqa: E402
from test_events import heat_part, stress_part  # noqa: E402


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
    jig.generate(stress_part(), maxiter=8, beta_every=4, check_voxel=2.5, shape_stage=False, check_rounds=1,
                 refine_iters=3, verbose=False, on_event=jig.Recorder(root, fields_every=3), validate=False)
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


def test_optimize_with_a_check_draws_the_check(tmp_path):
    jig.optimize(build_study(voxel=8.0), rounds=1, maxiter=2, check_voxel=4.0, check_rounds=0,
                 verbose=False, on_event=jig.Recorder(tmp_path))
    v = view_of(Path(jig.list_runs(tmp_path)[0]["path"]))
    assert set(v.views) == {"model", "check", "chart"}
    assert "check" in {n for r in v.plotter.renderers for n in r.actors}
    assert v.check.data["round"] == 0 and v._check_title().startswith("Check 0, the returned")


def test_a_body_fitted_check_takes_the_check_panel(tmp_path):
    """1.5: the validation event's surface replaces the voxel check in the
    check panel, and its constraint values are marked on the chart."""
    pytest.importorskip("pytetwild", reason="the body-fitted check needs pytetwild")
    part = stress_part()
    jig.generate(part, maxiter=4, check_voxel=2.5, shape_stage=False, check_rounds=0, validate=2.0,
                 verbose=False, on_event=jig.Recorder(tmp_path))
    v = view_of(Path(jig.list_runs(tmp_path)[0]["path"]))
    d = v.validation.data
    s = v.validation_surface()
    assert s.n_points == len(v.validation.arrays["vertices"]) and s.n_open_edges == 0
    assert s.n_cells == len(v.validation.arrays["triangles"])
    assert "check" in {n for r in v.plotter.renderers for n in r.actors}
    title = v._validation_title()
    assert title.startswith(f"Body-fitted check of the returned shape ({d['size']:g} mm, "
                            f"{d['mesh']['elements']:,} tetrahedra)")
    assert ("meets the limits" if d["feasible"] else "VIOLATES a limit") in title.splitlines()[0]
    assert f"shape check {v.check.data['round']}" in title     # the voxel check beside it
    c = v.start["constraints"][0]
    xs, ys = v.validation_points[c["label"]]
    assert xs == [d["iterations"] - 1]
    assert ys[0] == pytest.approx(d["responses"][c["label"]] / c["limit"])
    assert ("validation", c["label"]) in v._scatters
    assert v.plotter.screenshot(return_img=True).std() > 10


def test_a_heat_run_is_coloured_by_temperature(tmp_path):
    """1.7: a study without elasticity has no stress to show."""
    pytest.importorskip("pytetwild", reason="the body-fitted check needs pytetwild")
    jig.generate(heat_part(), maxiter=4, check_voxel=1.5, shape_stage=False, check_rounds=0, validate=2.0,
                 verbose=False, on_event=jig.Recorder(tmp_path))
    v = view_of(Path(jig.list_runs(tmp_path)[0]["path"]))
    grid = v.grids["analysis"]
    s = V.surface(grid, v.fields.arrays["rho"], v.fields.arrays["temperature"], name="temperature")
    assert s.point_data["temperature"].min() >= 20.0 - 1e-3       # void never colours it
    assert "temperature" in v.validation_surface().point_data
    assert v.coloured_by() == "temperature"
    assert v.plotter.screenshot(return_img=True).std() > 10


def fake_view(responses, constraints, arrays, version="1.9", **kw) -> V.RunView:
    """A view that has seen one evaluation with ``arrays``; nothing is drawn."""
    v = V.RunView(off_screen=True, **kw)
    v.feed(Event("run.started", "r", 0, 0.0, {
        "version": version, "kind": "optimize", "responses": responses,
        "constraints": constraints, "objective": {"label": "mass", "sense": "min"}}))
    v.feed(Event("evaluation", "r", 1, 0.0, {"index": 0, "responses": {}}, arrays))
    return v


def response(label, kind, unit, **kw):
    return {"label": label, "kind": kind, "unit": unit, "internal": False, **kw}


def limit(label, value, unit, sense="<="):
    return {"label": label, "sense": sense, "limit": value, "unit": unit}


STRESS = response("s", "MaxVonMises", "MPa", field="von_mises")
DROP = response("drop", "PressureDrop", "MPa")
HOT = response("hot", "MaxTemperature", "degC", field="temperature")
FIELDS = {"rho": np.ones(4), "von_mises": np.array([1.0, 2.0, 3.0, 40.0]),
          "temperature": np.array([20.0, 30.0, 40.0, 50.0])}


def test_only_a_limit_on_the_field_ends_its_scale():
    """A 0.1 MPa pressure drop once became the stress limit, and the cooled
    nozzle was drawn all red."""
    v = fake_view([STRESS, DROP], [limit("drop", 0.1, "MPa")], FIELDS)
    assert v.coloured_by() == "von_mises" and v.field_limit("von_mises") is None
    assert v._colour_range("von_mises", FIELDS["von_mises"]) == ((0.0, 40.0), False)
    v = fake_view([STRESS, DROP], [limit("drop", 0.1, "MPa"), limit("s", 30.0, "MPa"),
                                   limit("s", 5.0, "MPa", ">=")], FIELDS)
    assert v._colour_range("von_mises", FIELDS["von_mises"]) == ((0.0, 30.0), True)


def test_the_view_prefers_a_field_with_a_limit():
    v = fake_view([STRESS, HOT], [limit("hot", 45.0, "degC")], FIELDS)
    assert v.coloured_by() == "temperature"
    assert v._colour_range("temperature", FIELDS["temperature"]) == ((20.0, 45.0), True)
    v = fake_view([STRESS, HOT], [limit("hot", 10.0, "degC")], FIELDS)      # all of it over
    (low, top), limited = v._colour_range("temperature", FIELDS["temperature"])
    assert low < top == 10.0 and limited
    assert fake_view([STRESS, HOT], [limit("hot", 45.0, "degC")], FIELDS,
                     field="von_mises").coloured_by() == "von_mises"


def test_recordings_from_before_the_field_was_named_go_by_the_kind():
    old = [{k: r[k] for k in r if k != "field"} for r in (STRESS, HOT)]
    limits = [limit("s", 30.0, "MPa"), limit("hot", 45.0, "degC")]
    v = fake_view(old, limits, FIELDS, version="1.8")
    assert v.field_limit("von_mises") == 30.0 and v.field_limit("temperature") == 45.0
    v = fake_view(old, limits, FIELDS)              # 1.9 without ``field``: a region's peak
    assert v.field_limit("von_mises") is None


def test_a_plugin_field_is_shown_by_name_with_its_limit():
    arrays = {"rho": np.ones(4), "current": np.ones((4, 3)), "potential": np.array([0, 1, 2, np.nan])}
    peak = response("peak", "mine.Peak", "V", field="potential")
    v = fake_view([peak], [limit("peak", 1.5, "V")], arrays)
    assert V.field_names(arrays) == ["potential"]            # a vector has no one colour
    assert v.coloured_by() == "potential" and v._title_of("potential") == "potential (V)"
    assert v._colour_range("potential", arrays["potential"]) == ((0.0, 1.5), True)
    assert fake_view([], [], arrays)._title_of("potential") == "potential"


def test_a_fixed_range_has_nothing_in_red():
    v = fake_view([STRESS], [limit("s", 30.0, "MPa")], FIELDS, clim=(5.0, 10.0))
    assert v._colour_range("von_mises", FIELDS["von_mises"]) == ((5.0, 10.0), False)
    with pytest.raises(ValueError, match="must rise"):
        V.RunView(clim=(2.0, 2.0))


def test_an_unknown_field_is_named_with_what_there_is(recorded, tmp_path, capsys):
    v = fake_view([STRESS], [], FIELDS, field="stress")
    assert v.coloured_by() == "von_mises"
    assert v.unknown_field() == "the run has no field 'stress'; it has von_mises, temperature"
    _, runs = recorded
    out = tmp_path / "x.png"
    assert V.main([str(runs["optimize"]), "--screenshot", str(out), "--field", "stress"]) == 1
    assert "no field 'stress'" in capsys.readouterr().err and not out.exists()
    assert V.main([str(runs["optimize"]), "--screenshot", str(out), "--field", "von_mises",
                   "--range", "0", "20"]) == 0


def test_an_unread_constraint_is_not_called_over():
    view = V.RunView.__new__(V.RunView)
    view.start = {"objective": {"label": "mass", "sense": "min"}, "responses": [],
                  "constraints": [{"label": "voltage", "limit": 1.0, "sense": "<=", "unit": "V"}]}
    assert view._response_lines({"mass": 1.0})[1].endswith("not checked")
    assert view._response_lines({"mass": 1.0, "voltage": 2.0})[1].endswith("over")


@pytest.mark.parametrize("how", ["generate", "refine"])
def test_shape_stage_view_draws_the_stage_on_its_grid(tmp_path, how):
    """1.4: a shape stage's frames are drawn on the "shape" grid, inside
    generate's stream or in a refine run of its own (which has no
    "analysis" grid)."""
    if how == "generate":
        jig.generate(stress_part(), maxiter=3, check_voxel=2.5, check_rounds=0, shape_stage=True,
                     shape_iters=2, shape_voxel=2.5, verbose=False, on_event=jig.Recorder(tmp_path), validate=False)
    else:
        res = jig.generate(stress_part(), maxiter=3, verbose=False, validate=False)
        jig.refine(res, iters=2, voxel=2.5, check_voxel=2.5, check_rounds=0, verbose=False,
                   on_event=jig.Recorder(tmp_path))
    v = view_of(Path(jig.list_runs(tmp_path)[0]["path"]))
    assert set(v.views) == {"model", "check", "chart"}
    assert v._model_grid(v.fields) == "shape" and v._model_title().startswith("Final shape stage")
    assert v._check_title().startswith("Shape check 0")
    assert {"model", "check"} <= {n for r in v.plotter.renderers for n in r.actors}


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


def test_next_counts_a_run_that_started_before_the_viewer_first_looked(tmp_path):
    """The race that hid runs: viewer and run launched together, the run's
    folder appears while the viewer is still loading.  --next goes by start
    time, so the run still counts."""
    jig.optimize(build_study(voxel=8.0), rounds=1, maxiter=1, verbose=False,
                 on_event=jig.Recorder(tmp_path), run_id="before")
    launched = datetime.now(timezone.utc)
    jig.optimize(build_study(voxel=8.0), rounds=1, maxiter=1, verbose=False,
                 on_event=jig.Recorder(tmp_path), run_id="together")
    jig.optimize(build_study(voxel=8.0), rounds=1, maxiter=1, verbose=False,
                 on_event=jig.Recorder(tmp_path), run_id="after")
    # Both runs' folders exist before find_run first looks.
    assert V.find_run(tmp_path, next_run=True, since=launched, timeout=1).name == "together"


def test_importing_the_viewer_does_not_load_pyvista():
    code = "import sys, jig.view; print('pyvista' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


class _Recorder:
    """Stands in for a plotter and its interactor; logs the calls made on them."""

    def __init__(self, log, name):
        self._log, self._name = log, name

    def __getattr__(self, attr):
        if attr == "iren":
            return _Recorder(self._log, "iren")
        return lambda *a, **k: self._log.append(f"{self._name}.{attr}")


def test_the_timer_is_added_after_the_interactor_is_initialized():
    log = []
    V.add_ticker(_Recorder(log, "plotter"), lambda step: None)
    assert log == ["iren.initialize", "plotter.add_timer_event"]


@pytest.mark.skipif(not os.environ.get("JIG_TEST_WINDOWS"),
                    reason="opens a window; set JIG_TEST_WINDOWS=1 to run")
def test_live_window_updates_as_events_arrive(recorded):
    """A real window, in a subprocess: if the timer never fires, show() never
    returns, and the timeout turns that hang into a failure."""
    _, runs = recorded
    try:
        out = subprocess.run([sys.executable, "-c", LIVE_SCRIPT, str(runs["generate"])],
                             capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        pytest.fail("the live window never updated: its timer did not fire")
    assert out.returncode == 0, out.stderr
    ticks, drawn, evals, total, std = map(float, out.stdout.split()[-5:])
    assert ticks >= 20 and drawn >= 1
    assert evals == total                  # every evaluation reached the view
    assert std > 10                        # and the window shows something


LIVE_SCRIPT = """
import queue, sys
import jig
from jig import view as V
evs = jig.RunReader(sys.argv[1]).events()
view = V.RunView(window_size=(900, 360))
for ev in evs[:3]:                          # run.started, grid, round.started: builds the window
    view.feed(ev)
view.draw()
q = queue.Queue()
for ev in evs[3:]:
    q.put(ev)
state = {"ticks": 0, "drawn": 0}
n_drawn = [0]
draw = view.draw
def counting_draw():
    n_drawn[0] += 1
    draw()
view.draw = counting_draw
def on_tick(step):
    state["ticks"] += 1
    if state["ticks"] == 20:
        img = view.plotter.screenshot(return_img=True)
        total = sum(e.type == "evaluation" for e in evs)
        print(state["ticks"], n_drawn[0], len(view.x), total, float(img.std()))
        view.plotter.close()
V.show_live(view, q, interval_ms=50, on_tick=on_tick)
"""


def test_cli_saves_a_screenshot(recorded, tmp_path):
    _, runs = recorded
    out = tmp_path / "view.png"
    assert V.main([str(runs["generate"]), "--screenshot", str(out)]) == 0
    assert out.stat().st_size > 10_000
