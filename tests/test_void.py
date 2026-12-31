"""What a shape's analysis leaves out (theory manual §5.4): elements without
material, and partials that nobody asked for."""

import numpy as np
import pytest

import jig
from jig import geometry as G
from test_events import stress_part


def bar(thickness=10.0, load_at=None):
    """A cantilever that fills a third of its domain."""
    box = G.box_between((0, 0, 0), (40, 10, thickness))
    dom = jig.Domain((0, 0, 0), (40, 10, 30), voxel=2.5)
    tip = jig.Region("tip", load_at or G.box_between((39, -1, -1), (41, 11, thickness + 0.1)))
    root = jig.Region("root", G.box_between((-1, -1, -1), (0.1, 11, 31)))
    return jig.Study(box, jig.materials.PLA_FFF, dom, [jig.Fixed(root)], [jig.Force(tip, (0, 0, -10.0))],
                     jig.Minimize(jig.Mass()),
                     monitor=[jig.Displacement(tip, (0, 0, -1), name="sag"), jig.MaxVonMises(name="s"),
                              jig.Compliance()])


def analysed(study, **kw):
    an = study.analysis("numpy")
    return an, an.run({}, **kw)


def test_the_empty_elements_leave_the_system():
    an, ev = analysed(bar(), gradients=False)
    assert an.fem.active.sum() == 5 * 16 * 4       # of 12 layers: the bar's 4, and one its ramp reaches
    assert ev.responses["sag"] > 0


def test_leaving_them_out_changes_nothing_but_round_off(monkeypatch):
    from jig.backends import numpy_backend
    lean = analysed(bar(9.0), gradients=False)[1]
    monkeypatch.setattr(numpy_backend, "NO_MATERIAL", -1.0)
    full = analysed(bar(9.0), gradients=False)[1]
    for k in ("sag", "compliance", "mass"):
        assert lean.responses[k] == pytest.approx(full.responses[k], rel=1e-4)
    assert lean.peaks["s"] == pytest.approx(full.peaks["s"], rel=1e-4)


def test_a_load_on_nothing_still_shows():
    """Its elements stay, soft as they are: it must not vanish."""
    up = G.box_between((39, -1, 24), (41, 11, 31))
    ev = analysed(bar(load_at=up), gradients=False)[1]
    assert ev.responses["sag"] > 1e3
    assert ev.discretization.unsupported_loads(ev.fields["rho"]) > 0


def test_a_run_without_gradients_reads_the_same():
    study = stress_part().to_study(G.box_between((0, 0, 0), (100, 100, 6)))
    an = study.analysis("numpy")
    a, b = an.run({}, gradients=True), an.run({}, gradients=False)
    assert a.responses == b.responses and a.peaks == b.peaks
