"""Stress responses that read no element, and the check that keeps numbers
that are not finite away from the optimizers.

``generate`` splits a whole-part stress limit into regions.  A region that
``ignore_near_bcs`` covers entirely has no sample: its aggregate was 0/0, MMA
returned the design unchanged, and the run reported a nearly solid block as
converged (theory manual §8.6)."""

import dataclasses

import numpy as np
import pytest

import jig
from jig import geometry as G
from jig.physics.discretize import Discretization
from jig.responses import Response
from jig.topology import regional_boxes, split_stress

from test_generative import small_part

needs_jax = pytest.mark.skipif(not jig.JaxBackend.is_available(), reason="jax not installed")
BACKENDS = ["numpy", pytest.param("jax", marks=needs_jax)]
EMPTY = {"max_von_mises[0]", "max_von_mises[2]"}      # the bolts' corners of ``bracket``


def bracket(ignore=12.0):
    """Two bolts on a wall and a load at the far top edge, on a 4 mm grid.
    With ``ignore=12`` two of the eight stress regions are ignored whole."""
    bolts = [jig.BoltHole(f"b{i}", at=(0, 10, z), axis="-x", size="M4", depth=5, boss=3)
             for i, z in enumerate((8, 32))]
    pad = jig.LoadPad("pad", at=(45, 10, 40), normal="+z", size=(8, 10), force=(0, 0, -300))
    return jig.Part(domain=jig.Domain((0, 0, 0), (50, 20, 40), 4.0),
                    material=jig.materials.ALSI10MG_AM, interfaces=[*bolts, pad],
                    objective=jig.Minimize(jig.Mass()),
                    constraints=[jig.MaxVonMises(ignore_near_bcs=ignore) <= 100.0,
                                 jig.Displacement(pad.region, (0, 0, -1), name="d") <= 0.5],
                    process=jig.Process(min_feature=8.0))


# -- regions that read nothing ---------------------------------------------------------

@pytest.fixture(scope="module")
def generated():
    events = []
    return jig.generate(bracket(), maxiter=60, backend="numpy", verbose=False,
                        on_event=events.append, validate=False), events


def finite(history):
    return all(np.isfinite(v) for row in history for v in row.values() if isinstance(v, float))


def test_a_region_without_elements_no_longer_stops_the_run(generated):
    """Before: 85.7 g, "converged" after 7 iterations.  One global constraint
    instead of eight gives 11.2 g."""
    res, _ = generated
    assert finite(res.history)
    assert res.final.responses["mass"] < 0.020
    assert res.final.peaks["max_von_mises"] <= 102.0
    assert res.final.responses["d"] <= 0.51


def test_dropped_regions_are_neither_constrained_nor_reported(generated):
    res, events = generated
    kept = [f"max_von_mises[{j}]" for j in (1, 3, 4, 5, 6, 7)]     # the others keep their labels
    assert res.internal == kept
    assert not EMPTY & set(res.final.responses) and not EMPTY & set(res.history[0])
    start = events[0].data
    assert start["design"]["internal"] == kept
    assert [r["label"] for r in start["responses"] if r["internal"]] == kept
    assert "max_von_mises" in res.final.responses                   # the limit as written


@needs_jax
def test_the_same_regions_are_dropped_on_jax(generated):
    res = jig.generate(bracket(), maxiter=6, backend="jax", verbose=False, validate=False)
    assert finite(res.history) and res.internal == generated[0].internal
    assert res.history[-1]["mass"] < 0.8 * res.history[0]["mass"]
    for a, b in zip(res.history, generated[0].history):
        assert a["mass"] == pytest.approx(b["mass"], rel=1e-6)


def test_refine_tests_the_regions_on_its_own_grid(generated):
    """The boxes come from the 4 mm density grid; which of them are empty is
    asked of the grid the stage analyses."""
    res, _ = generated
    out = jig.refine(res, iters=2, voxel=2.5, verbose=False)
    assert finite(out.history)
    an = _refine_study(res.part, 2.5)
    keep = an.stress_mask(12.0) > 0
    dm = res.design_map
    boxes = regional_boxes(dm.centers[~dm.void], dm.grid.h, 8)
    reads = {f"max_von_mises[{j}]" for j, b in enumerate(boxes)
             if (b.evaluate(an.centers[keep]) <= 0).any()}
    assert set(out.internal) <= reads and out.internal
    assert set(out.internal) == {k for k in out.final.responses if "[" in k}


def _refine_study(part, voxel):
    study = part.to_study()
    study.domain = dataclasses.replace(study.domain, voxel=voxel)
    return Discretization(study)


def test_a_region_the_design_left_empty_does_not_stop_the_shape_stage():
    """A region that can hold material but holds none has a recovered peak of
    0.  Its scale became 0, and the next step divided by it.  It is read
    again once the design grows into it (here with volume to spare)."""
    part = small_part()
    res = jig.generate(part, maxiter=30, verbose=False, validate=False)
    corner = jig.MaxVonMises(within=G.box_between((38, 0, 0), (40, 10, 5)), name="corner")
    part = dataclasses.replace(part, constraints=[jig.Volume() <= 3000.0, corner <= 1000.0])
    out = jig.refine(dataclasses.replace(res, part=part), iters=10, voxel=2.5, move=0.3, verbose=False)
    read = [row["corner"] for row in out.history[-10:]]
    assert read[:2] == [0.0, 0.0] and read[-1] > 1.0
    assert out.final.responses["corner"] == pytest.approx(out.final.peaks["corner"])


def test_splits_with_something_in_every_region_are_unchanged():
    part = dataclasses.replace(small_part(), constraints=[
        jig.Mass() <= 1.0, jig.MaxVonMises(ignore_near_bcs=2.5) <= 100.0])
    study = part.to_study()
    disc = Discretization(study)
    room = np.ones(len(disc.centers), bool)
    internal, hidden = split_stress(part, study, disc.centers, disc.grid.h, 4, disc, room)
    boxes = regional_boxes(disc.centers, disc.grid.h, 4)
    assert hidden == [f"max_von_mises[{j}]" for j in range(4)]
    assert [i for i, _, _ in internal] == [0, 1, 1, 1, 1]
    assert [r.within.to_dict() for _, r, _ in internal[1:]] == [b.to_dict() for b in boxes]
    assert [c.limit for c in study.constraints] == [1.0] + [100.0] * 4


def test_all_regions_empty_is_the_same_error():
    """Every element left after ``ignore_near_bcs`` is one that can hold no
    material (a bore, a keep-out)."""
    part = dataclasses.replace(small_part(), constraints=[jig.MaxVonMises(ignore_near_bcs=2.5) <= 100.0])
    study = part.to_study()
    disc = Discretization(study)
    room = disc.stress_mask(2.5) == 0
    with pytest.raises(jig.ModelError, match="'max_von_mises' reads no element.*ignore_near_bcs"):
        split_stress(part, study, disc.centers, disc.grid.h, 4, disc, room)


# -- responses that read nothing at all --------------------------------------------------

def stress(**kw):
    return jig.MaxVonMises(name="s", **kw)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("response, symmetry, match", [
    (stress(ignore_near_bcs=100.0), None, "ignore_near_bcs = 100 mm.*[Ll]ower ignore_near_bcs"),
    (stress(within=G.Sphere((200, 0, 0), 3.0)), None, "`within` holds no element centre"),
    (stress(within=G.box_between((18, 0, 0), (22, 4, 10))), "y", "mirrored side"),
    (stress(within=G.box_between((0, 0, 0), (4, 10, 10)), ignore_near_bcs=8.0), None,
     "inside `within`.*ignore_near_bcs = 8 mm"),
], ids=["ignored", "outside", "mirrored", "both"])
def test_a_response_that_reads_no_element_is_refused(backend, response, symmetry, match):
    """When the analysis is prepared: constrained or monitored, for a shape
    and for a density field alike."""
    part = dataclasses.replace(small_part(symmetry), monitor=[response])
    with pytest.raises(jig.ModelError, match=f"(?s)'s' reads no element.*{match}"):
        part.to_study().analysis(backend)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("regions", [1, 8])
def test_generate_refuses_a_limit_that_ignores_the_whole_part(backend, regions):
    with pytest.raises(jig.ModelError, match="'max_von_mises' reads no element"):
        jig.generate(bracket(ignore=100.0), backend=backend, stress_regions=regions, verbose=False,
                     validate=False)


# -- numbers that are not finite -----------------------------------------------------------

@dataclasses.dataclass(eq=False)
class Broken(Response):
    """The volume, until analysis number ``after``; then its value (or, with
    ``where="gradient"``, one entry of its gradient) is NaN."""

    name: str = "broken"
    after: int = 1
    where: str = "value"


@pytest.fixture
def broken():
    """``Broken`` on the NumPy backend, for one test."""
    calls = []

    @jig.NumpyBackend.implements(Broken)
    def _broken(an, r):
        calls.append(an.model.kind)
        g = np.full(an.model.vol.shape, 1.0)
        bad = len(calls) >= r.after
        if bad and r.where == "gradient":
            g[len(g) // 2] = np.nan
        return (np.nan if bad and r.where == "value" else an.model.vol.sum()), {"vol": g}, None

    yield calls
    del jig.NumpyBackend._impls[Broken]


def failed(events):
    last = events[-1]
    return last.type == "run.finished" and last.data["status"] == "failed" and "broken" in last.data["message"]


@pytest.mark.parametrize("where", ["value", "gradient"])
def test_generate_stops_on_a_response_that_is_not_finite(broken, where):
    part = dataclasses.replace(small_part(), constraints=[Broken(after=3, where=where) <= 1e9])
    events = []
    with pytest.raises(jig.SolverError, match="'broken'"):
        jig.generate(part, maxiter=9, backend="numpy", verbose=False, on_event=events.append, validate=False)
    assert len(broken) == 3 and failed(events)
    assert sum(e.type == "evaluation" for e in events) == 2


def test_generate_stops_when_the_optimizers_probe_is_not_finite(broken):
    part = dataclasses.replace(small_part(), constraints=[Broken(after=2) <= 1e9])
    events = []
    with pytest.raises(jig.SolverError, match="'broken'"):
        jig.generate(part, maxiter=9, backend="numpy", optimizer="gcmma", verbose=False,
                     on_event=events.append, validate=False)
    assert len(broken) == 2 and failed(events)        # analysis 2 is the first step's probe
    assert not any(e.type == "evaluation" for e in events)


@pytest.mark.parametrize("where", ["value", "gradient"])
def test_refine_stops_on_a_response_that_is_not_finite(broken, where):
    part = small_part()
    res = jig.generate(part, maxiter=2, backend="numpy", verbose=False, validate=False)
    part = dataclasses.replace(part, constraints=[*part.constraints, Broken(after=2, where=where) <= 1e9])
    events = []
    with pytest.raises(jig.SolverError, match="'broken'"):
        jig.refine(dataclasses.replace(res, part=part), iters=5, voxel=2.5, backend="numpy",
                   verbose=False, on_event=events.append)
    assert len(broken) == 2 and failed(events)


@pytest.mark.parametrize("where, after", [("value", 1), ("value", 3), ("gradient", 3)])
def test_optimize_stops_on_a_response_that_is_not_finite(broken, where, after):
    left = jig.Region("left", G.box_between((-0.1, 0, 0), (0.1, 10, 12)))
    right = jig.Region("right", G.box_between((39.9, 0, 0), (40.1, 10, 4)))
    t = jig.Param("t", 8.0, bounds=(4.0, 12.0))
    study = jig.Study(geometry=G.box_between((0, 0, 0), (40, 10, t)), material=jig.materials.AL6061_T6,
                      domain=jig.Domain((0, 0, 0), (40, 10, 12), voxel=4.0),
                      supports=[jig.Fixed(left)], loads=[jig.Force(right, (0, 0, -100))],
                      objective=jig.Minimize(jig.Mass()),
                      constraints=[jig.Displacement(right, (0, 0, -1), name="d") <= 0.2,
                                   Broken(after=after, where=where) <= 1e9])
    events = []
    with pytest.raises(jig.SolverError, match="'broken'"):
        jig.optimize(study, backend="numpy", verbose=False, on_event=events.append)
    assert len(broken) == after and failed(events)


def test_a_monitored_response_may_be_undefined(broken):
    """Only what the optimizer reads stops the run."""
    part = dataclasses.replace(small_part(), monitor=[Broken(after=1)])
    res = jig.generate(part, maxiter=2, backend="numpy", verbose=False, validate=False)
    assert np.isnan(res.final.responses["broken"])
