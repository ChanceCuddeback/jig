"""The check-and-correct loop (theory manual §12): which check steers which
round, and which design comes out."""

import dataclasses

import numpy as np
import pytest

import jig
from jig import geometry as G
from jig.body_fitted import Validation
from jig.correct import INSIDE, Design, Loop

STRESS = jig.MaxVonMises(name="s") <= 100.0
SAG = jig.Displacement(jig.Region("tip", G.Sphere((0, 0, 0), 1)), (0, 0, -1), name="sag") <= 1.0


@dataclasses.dataclass
class Fake:
    """A part whose model reaches its stress target exactly; the voxel check
    reads ``voxel(round)`` times that, the body-fitted one ``body(round)``."""
    voxel: object = lambda k: 1.0
    body: object = lambda k: 1.0
    factor: float = 5.0
    refused: tuple = ()
    sag: object = lambda k: 0.95
    error: object = None
    constraints: tuple = (STRESS, SAG)

    def run(self, check_rounds=3, validate_rounds=2):
        self.rows, self.targets, self.meshed, self.told = [], [100.0, 1.0], [], []
        self.started = []
        loop = Loop(list(self.constraints), lambda v: v["mass"], self.targets, [100.0, 1.0], 0.02,
                    again=self.again, check=self.check, validate=self.validate,
                    announce=lambda k, moved, body: self.told.append((k, moved, body)), rows=self.rows)
        self.out = loop.run(self.made(), check_rounds, validate_rounds)
        return self

    def again(self, d, k):
        self.started.append(d.round)
        return self.made()

    def made(self):
        return Design(np.zeros(1), 1.0, self.targets[0], None, False, "")

    def check(self, d):
        k, s = len(self.rows), d.final * self.voxel(len(self.rows))
        values = {"s": s, "sag": self.sag(k), "mass": 100.0 / d.final}      # less stress costs mass
        e = self.error(k) if self.error else 0.0
        self.rows.append({"model": {"s": d.final, "sag": 0.95}, "check": values, "unsupported_loads": 0,
                          "error": {"s": e}, "targets": list(self.targets),
                          "feasible": s + e <= 102.0 and self.sag(k) <= 1.02})

    def validate(self, d):
        self.meshed.append(d.round)
        if d.round in self.refused:
            return None, "a load reaches no support"
        s = d.final * self.body(d.round)
        return Validation({}, [], {"s": s, "sag": self.sag(d.round)}, {}, buckling={"": self.factor}), None

    def body_read(self):
        return [round(r["body_fitted"]["s"], 6) if r.get("body_fitted") else None for r in self.rows]


def test_a_design_that_passes_both_checks_is_left_alone():
    r = Fake().run()
    assert len(r.rows) == 1 and r.meshed == [0] and r.out.passed and r.told == []


def test_the_body_fitted_check_corrects_what_the_voxel_check_passed():
    """It reads 20% more: the next round is aimed ``INSIDE`` the limit."""
    r = Fake(body=lambda k: 1.2).run()
    assert r.meshed == [0, 1] and r.out.round == 1 and r.out.passed
    assert r.targets[0] == pytest.approx(100.0 * (1 - INSIDE) / 1.2)
    assert r.body_read() == [120.0, pytest.approx(90.0)]
    (k, moved, told), = r.told
    assert (k, moved) == (1, [0]) and told == {"s": 120.0, "sag": 0.95}


def test_only_a_stress_is_aimed_inside_its_limit():
    """The mesh scatters stress, not a deflection."""
    r, sag = Fake(), iter([1.1, 1.0])
    r.validate = lambda d: (Validation({}, [], {"s": 50.0, "sag": next(sag)}, {}), None)
    r.run()
    assert r.targets[1] == pytest.approx(0.95 / 1.1) and r.targets[0] == 100.0


def test_no_design_passes_and_the_closest_is_returned():
    body = [1.5, 1.8, 2.2, 1.0]
    r = Fake(body=lambda k: body[k]).run()
    assert r.meshed == [0, 1, 2] and not r.out.passed
    read = r.body_read()
    assert r.out.round == int(np.argmin(read)) != 0


def test_a_worse_voxel_round_is_undone_and_the_next_goes_half_as_far():
    """Round 1 reads worse than round 0, so round 2 starts from round 0's
    design and targets with half the step."""
    r = Fake(voxel=lambda k: [1.4, 3.0, 1.0][k]).run(check_rounds=2, validate_rounds=0)
    zero, one, two = (row["targets"][0] for row in r.rows)
    assert (zero, one) == (100.0, pytest.approx(100.0 / 1.4))
    assert two == pytest.approx(0.5 * (zero + one))
    assert r.started == [0, 0] and r.out.round == 2 and r.out.passed


def test_the_voxel_rounds_give_up_when_the_step_is_small():
    r = Fake(voxel=lambda k: 1.4 + k).run(check_rounds=9, validate_rounds=0)
    assert len(r.rows) == 4 and r.out.round == 0         # full, half and quarter steps


def test_no_slack_is_given_back_while_another_limit_fails():
    """The nylon bracket's stress swung because its slack was given back
    while the sag still failed."""
    r = Fake(voxel=lambda k: 0.8, sag=lambda k: [1.1, 1.0][k]).run(check_rounds=1, validate_rounds=0)
    assert r.rows[1]["targets"] == [100.0, pytest.approx(0.95 / 1.1)]


def test_a_check_is_judged_with_its_error():
    """95 of 100 is no pass if it may be 10 off: aimed so that the two
    together meet the limit."""
    r = Fake(voxel=lambda k: 0.95, error=lambda k: 10.0).run(validate_rounds=0)
    assert not r.rows[0]["feasible"] and r.rows[1]["targets"][0] == pytest.approx(100.0 / 1.05)


@pytest.mark.parametrize("strength, rounds_mass", [(0.7, "lighter"), (1.2, "heavier")])
def test_the_surface_lands_on_the_limit(strength, rounds_mass):
    """Stress and mass follow the level alone: no optimizing."""
    r = Fake()
    r.rows, r.told, r.targets = [], [], [100.0, 1.0]

    def check(d):
        s = 100.0 * strength * (1 + 10 * (d.level - 0.5))
        r.rows.append({"model": {"s": 100.0, "sag": 0.9}, "unsupported_loads": 0, "targets": list(r.targets),
                       "check": {"s": s, "sag": 0.9, "mass": 60.0 - 40.0 * d.level}, "feasible": s <= 102.0})
    loop = Loop([STRESS, SAG], lambda v: v["mass"], r.targets, [100.0, 1.0], 0.02, again=None, check=check,
                validate=None, announce=lambda *a: None, rows=r.rows,
                at_level=lambda d, level: dataclasses.replace(d, level=level))
    first = r.made()
    first.level = 0.5
    loop._check(first)
    best = loop.land(first)
    read = r.rows[best.round]["check"]
    assert best.passed and best.over <= 0 and 85.0 < read["s"] <= 100.0
    assert (read["mass"] < 40.0) == (rounds_mass == "lighter")
    assert len(r.rows) <= 5


@pytest.mark.parametrize("fake, meshed", [
    (Fake(factor=0.5), [0]),                          # it buckles: no constraint to re-aim
    (Fake(refused=(0,)), [0]),                        # a load reaches no support
    (Fake(body=lambda k: 1.2, refused=(1,)), [0, 1]),
])
def test_what_no_target_can_mend_stops_the_loop(fake, meshed):
    r = fake.run()
    assert r.meshed == meshed and not r.out.passed and r.out.round == 0


def test_no_validate_rounds_only_judge():
    r = Fake(body=lambda k: 1.2).run(validate_rounds=0)
    assert r.meshed == [0] and len(r.rows) == 1 and not r.out.passed


def test_generate_goes_on_from_what_the_body_fitted_check_read(monkeypatch):
    """End to end, with a body-fitted check that reads the voxel check's
    stress 40% higher: the result, its rows, its report and its events."""
    from test_events import check_stream, stress_part
    from jig import body_fitted
    from jig.optimize import verify

    def fake(study, values, size):
        ev = verify(study, values, 2.5)
        read = {k: ev.peaks.get(k, v) for k, v in ev.responses.items()}
        read["s"] *= 1.4
        return Validation({}, [], read, {}, states=dict(ev.states), mesh_info={
            "size": size, "elements": 1, "unknowns": 1, "surface_error_max": 0.0}, buckling={"": 9.0})
    monkeypatch.setattr(body_fitted, "validate", fake)
    monkeypatch.setattr(Validation, "surface_fields", lambda self: (np.zeros((0, 3)), np.zeros((0, 3), int), {}))
    part, seen = stress_part(), []
    part.constraints[0] = jig.MaxVonMises(name="s") <= 20.0
    r = jig.generate(part, maxiter=30, beta_every=6, check_voxel=2.5, check_rounds=1, refine_iters=8, shape_stage=False,
                     validate=2.0, validate_rounds=2, verbose=False, on_event=seen.append)
    check_stream(seen, r.history)
    body = [row for row in r.checks if "body_fitted" in row]
    assert len(body) >= 2 and body[0]["body_fitted"]["s"] > 20.4
    assert body[1]["targets"][0] < body[0]["targets"][0]
    assert r.validated["s"] == r.checks[r.chosen_round]["body_fitted"]["s"] < body[0]["body_fitted"]["s"]
    assert " / body-fitted " in r.report()
    types = [e.type for e in seen]
    assert types.count("validation") == 1 and types[-2] == "validation"
    told = [e.data for e in seen if e.type == "round.started" and "body_fitted" in e.data]
    assert len(told) == len(body) - 1 and told[0]["body_fitted"]["s"] == body[0]["body_fitted"]["s"]
    assert seen[0].data["settings"]["validate_rounds"] == 2


def test_refining_a_validated_design_drops_its_verdict():
    """It is another shape: the old one's check says nothing about it."""
    from test_events import stress_part
    r = jig.generate(stress_part(), maxiter=2, validate=False, verbose=False)
    r.validation = Validation({}, [], {}, {})
    assert jig.refine(r, iters=1, voxel=2.5, verbose=False).validation is None


def test_a_body_fitted_check_frees_its_factor():
    """Hundreds of MB on a real part, in a reference cycle: several checks in
    a run must not wait for Python's collector to notice."""
    pytest.importorskip("pytetwild", reason="the body-fitted check needs pytetwild")
    import gc
    from jig.physics.tet import TetElastic
    from jig.topology import body_fitted_check
    block = jig.Part(jig.Domain((0, 0, 0), (12, 6, 6), 2.0), jig.materials.PLA_FFF,
                     [jig.LoadPad("pad", at=(12, 3, 3), normal="+x", size=(6, 6), force=(0, 0, -1.0)),
                      jig.BoltHole("b", at=(0, 3, 3), axis="-x", size="M3")], jig.Minimize(jig.Mass()))
    gc.collect()
    gc.disable()
    try:
        v, why = body_fitted_check(block, G.box_between((0, 0, 0), (12, 6, 6)), 3.0, np.ones(1), 2.0)
        assert why is None and v.responses["mass"] > 0
        assert not [o for o in gc.get_objects() if isinstance(o, TetElastic)]
    finally:
        gc.enable()


def test_a_part_in_two_pieces_fails_though_each_is_held():
    """Two screws' bosses that nothing joins: every number is met, and the
    print comes off the plate in two."""
    pytest.importorskip("pytetwild", reason="the body-fitted check needs pytetwild")
    from jig.sweep import judge
    from jig.topology import body_fitted_check
    r = jig.generate(two_blocks(), maxiter=1, verbose=False, validate=False)
    two = G.union(G.box_between((0, 0, 0), (16, 6, 6)), G.box_between((0, 10, 0), (6, 16, 6)))
    for shape, pieces in ((two, 2), (G.box_between((0, 0, 0), (16, 16, 6)), 1)):
        r.shape = shape
        r.validation, _ = body_fitted_check(r.part, shape, 3.0, np.ones(1), 2.0)
        assert r.validation.mesh_info["pieces"] == pieces and r.validation.mesh_info["loose_pieces"] == 0
        assert r.validation.one_piece == (pieces == 1) == r.validation_data()["feasible"]
        assert ("[VIOLATED] one piece" in r.report()) == (pieces == 2)
        assert judge(r.part, r)["feasible"] == (pieces == 1)
    f = Fake()
    f.validate = lambda d: (Validation({}, [], {"s": 50.0, "sag": 0.5}, {}, mesh_info={"pieces": 2}), None)
    assert not f.run().out.passed


def two_blocks():
    bolts = [jig.BoltHole(n, at=(0, y, 3), axis="-x", size="M3", boss=0.5, depth=4) for n, y in (("a", 3), ("b", 13))]
    return jig.Part(jig.Domain((0, 0, 0), (16, 16, 6), 2.0), jig.materials.PLA_FFF,
                    [*bolts, jig.LoadPad("pad", at=(16, 3, 3), normal="+x", size=(6, 6), force=(0, 0, -1.0))],
                    jig.Minimize(jig.Mass()), constraints=[jig.Compliance() <= 1e6])
