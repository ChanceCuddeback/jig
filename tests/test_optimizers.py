"""The optimizer protocol of jig.generate (jig.optimizers): hooks, registry, and MMA through it."""

import numpy as np
import pytest

import jig
from jig import optimizers as O
from test_generative import small_part


def stress_part():
    p = small_part()
    p.objective = jig.Minimize(jig.Mass())
    p.constraints = [jig.MaxVonMises(name="s") <= 60.0, jig.Compliance() <= 200.0]
    return p


RUN = dict(maxiter=7, beta_every=2, verbose=False, validate=False)


def same_run(a, b):
    return a.history == b.history and np.array_equal(a.rho, b.rho) and a.message == b.message


def test_mma_by_name_by_instance_and_by_move_shorthand_agree():
    by_name = jig.generate(small_part(), move=0.1, **RUN)
    by_instance = jig.generate(small_part(), optimizer=jig.MMAOptimizer(move=0.1), **RUN)
    assert same_run(by_name, by_instance)
    default = jig.generate(small_part(), **RUN)
    assert same_run(default, jig.generate(small_part(), optimizer="mma", **RUN))
    assert not same_run(default, by_name)            # move does reach MMA


def test_the_instance_you_pass_is_not_changed():
    mine = jig.MMAOptimizer()
    jig.generate(stress_part(), optimizer=mine, **RUN)
    assert mine.move is None and mine._mma is None   # the run resolved a copy (move 0.05)


def test_bad_optimizer_specs_are_refused():
    with pytest.raises(TypeError, match="give move to the optimizer instance"):
        jig.generate(small_part(), optimizer=jig.MMAOptimizer(), move=0.1, **RUN)
    with pytest.raises(jig.ModelError, match="unknown optimizer"):
        jig.generate(small_part(), optimizer="nope", **RUN)
    with pytest.raises(TypeError):
        jig.get_optimizer(jig.MMAOptimizer(), move=0.1)
    assert "mma" in jig.available_optimizers()


class Spy(O.Optimizer):
    """Projected gradient descent with a backtracking line search on a penalty,
    using every hook: what a GCMMA or line-search optimizer would need."""

    name = "spy"

    def __init__(self, step_size=0.05):
        self.step_size = step_size
        self.calls = []

    def supports(self, problem):
        return None if problem.m >= 1 else "needs a constraint"

    def setup(self, problem):
        super().setup(problem)
        self.calls.append(("setup", problem.n, problem.m))

    def step(self, z, f0, df0, g, dg, probe=None):
        # The problem is frozen inside a step: probing the current design
        # reproduces what generate handed over.
        pf0, pg = probe(z)
        assert pf0 == pytest.approx(f0, rel=1e-10) and np.allclose(pg, g, rtol=1e-10, atol=1e-12)
        merit = lambda f, gg: f + 10 * np.maximum(gg, 0).sum()  # noqa: E731
        d = -(df0 + 10 * (dg[g > 0].sum(0) if np.any(g > 0) else 0))
        t, probes = self.step_size / max(np.abs(d).max(), 1e-12), 1
        while True:
            trial = np.clip(z + t * d, self.problem.lo, self.problem.hi)
            probes += 1
            if merit(*probe(trial)) <= merit(f0, g) or probes >= 4:
                break
            t /= 2
        self.calls.append(("step", probes))
        return trial

    def phase(self, change):
        self.calls.append(("phase", change.reason, change.beta, change.round))

    def info(self):
        return {"step_size": self.step_size}

    def options(self):
        return {"step_size": self.step_size}


def optimized_rounds(res):
    """The correction rounds that optimized: the last may only move the surface."""
    return len({c["iterations"] for c in res.checks}) - 1


def test_a_new_optimizer_plugs_in_through_the_hooks(monkeypatch):
    monkeypatch.setitem(O._OPTIMIZERS, "spy", Spy)
    seen = []
    res = jig.generate(stress_part(), optimizer="spy", shape_stage=False, maxiter=5, beta_every=2, check_voxel=2.5,
                       check_rounds=1, refine_iters=2, verbose=False, on_event=seen.append, validate=False)
    start = seen[0].data
    assert start["settings"]["optimizer"] == {"name": "spy", "step_size": 0.05}
    assert start["settings"]["move"] is None
    evals = [e for e in seen if e.type == "evaluation"]
    assert len(evals) == len(res.history) == 5 + 2 * optimized_rounds(res)
    assert all(e.data["optimizer"]["step_size"] == 0.05 for e in evals)
    # every probe the optimizer made is counted on its step's event
    assert all(e.data["optimizer"]["probes"] >= 2 for e in evals)


def test_hooks_are_called_in_order_with_the_problem(monkeypatch):
    made = []

    class Recording(Spy):
        def __init__(self, **kw):
            super().__init__(**kw)
            made.append(self)

    monkeypatch.setitem(O._OPTIMIZERS, "spy", Recording)
    part = stress_part()
    part.constraints[0] = jig.MaxVonMises(name="s") <= 20.0    # fails a check: forces a round
    res = jig.generate(part, optimizer="spy", shape_stage=False, maxiter=5, beta_every=2, check_voxel=2.5,
                       check_rounds=1, refine_iters=2, verbose=False, validate=False)
    calls = made[0].calls
    assert calls[0][0] == "setup" and calls[0][1] == res.design_map.n
    assert calls[0][2] == 8 + 1                       # 8 regional stress rows + compliance
    phases = [c[1:] for c in calls if c[0] == "phase"]
    betas = [p for p in phases if p[0] == "beta"]
    # doubling every 2 iterations from beta 1, refinement rounds included, up to beta_max
    assert [b[1] for b in betas] == [2.0, 4.0, 8.0, 16.0][:len(betas)] and len(betas) >= 2
    rounds = [p for p in phases if p[0] == "round"]
    assert len(rounds) == optimized_rounds(res) >= 1    # one per check that re-aimed targets
    assert [r[2] for r in rounds] == list(range(1, len(rounds) + 1))
    assert sum(1 for c in calls if c[0] == "step") == len(res.history)


def test_an_optimizer_can_refuse_a_problem(monkeypatch):
    monkeypatch.setitem(O._OPTIMIZERS, "spy", Spy)
    p = small_part()
    p.constraints = []
    with pytest.raises(ValueError, match="cannot solve this problem: needs a constraint"):
        jig.generate(p, optimizer="spy", **RUN)


# -- GCMMA ---------------------------------------------------------------------

def svanberg_toy(x):
    """Svanberg (2007)'s test problem: min |x|^2 s.t. two spheres of radius 3."""
    c1, c2 = np.array([5, 2, 1]), np.array([3, 4, 3])
    f = np.array([((x - c1) ** 2).sum() - 9, ((x - c2) ** 2).sum() - 9])
    return (x ** 2).sum(), f, 2 * x, np.array([2 * (x - c1), 2 * (x - c2)])


def test_gcmma_solves_svanbergs_toy_problem_with_conservative_steps():
    from jig.mma import GCMMA
    opt = GCMMA(3, 2, 0.0, 5.0, move=1.0)
    x = np.array([4.0, 3.0, 2.0])
    inner = 0
    for _ in range(30):
        f0, f, df0, df = svanberg_toy(x)
        x = opt.step(x, f0, df0, f, df, lambda y: svanberg_toy(y)[:2])
        inner += opt.inner
    np.testing.assert_allclose(x, [2.0175, 1.7800, 1.2375], atol=2e-4)   # as MMA
    assert inner >= 30                                 # every step checked its candidate
    f0, f, df0, df = svanberg_toy(x)
    with pytest.raises(ValueError, match="evaluate"):
        opt.step(x, f0, df0, f, df)                    # no way to check a candidate


def test_gcmma_raises_rho_until_the_approximation_is_conservative():
    from jig.mma import GCMMA
    # a strongly curved objective that MMA's first approximation underestimates
    f = lambda x: float(np.sum(np.exp(4 * x)))         # noqa: E731
    df = lambda x: 4 * np.exp(4 * x)                   # noqa: E731
    opt = GCMMA(4, 1, -1.0, 1.0, move=1.0)
    x = np.full(4, 0.5)
    seen = []

    def evaluate(y):
        seen.append(y.copy())
        return f(y), np.array([-1.0])

    x_new = opt.step(x, f(x), df(x), np.array([-1.0]), np.zeros((1, 4)), evaluate)
    assert opt.inner == len(seen) >= 2                 # at least one candidate was refused
    assert f(x_new) < f(x)                             # and the accepted one descends


def test_gcmma_through_generate_counts_its_inner_analyses():
    seen = []
    res = jig.generate(stress_part(), optimizer="gcmma", on_event=seen.append, **RUN)
    evals = [e for e in seen if e.type == "evaluation"]
    assert len(evals) == len(res.history)
    for e in evals:
        o = e.data["optimizer"]
        assert o["probes"] == o["inner"] >= 1 and o["move"] == pytest.approx(0.05 * min(1, 4 / e.data["beta"]))
    assert seen[0].data["settings"]["optimizer"]["name"] == "gcmma"


# -- Optimality criteria -----------------------------------------------------------

def test_oc_lowers_compliance_and_keeps_the_volume_limit():
    seen = []
    res = jig.generate(small_part(), optimizer="oc", maxiter=30, beta_every=8, verbose=False,
                       on_event=seen.append, validate=False)
    assert res.final.responses["volume"] <= 1200.0 * 1.005
    assert res.final.responses["compliance"] < 0.5 * res.history[0]["compliance"]
    assert all(e.data["optimizer"]["probes"] == 0 for e in seen if e.type == "evaluation")


@pytest.mark.parametrize("make, reason", [
    (stress_part, "compliance only"),
    (lambda: _with(small_part(), constraints=[]), "exactly one constraint"),
    (lambda: _with(small_part(), constraints=[jig.Volume() >= 100.0]), "exactly one constraint"),
])
def test_oc_refuses_problems_it_cannot_solve(make, reason):
    with pytest.raises(ValueError, match=reason):
        jig.generate(make(), optimizer="oc", **RUN)


def _with(part, **kw):
    for k, v in kw.items():
        setattr(part, k, v)
    return part


def test_problem_describes_the_constraints():
    p = O.Problem(n=3, lo=0.0, hi=1.0, objective="mass", objective_kind="Mass", maximize=False,
                  constraints=(O.ConstraintInfo("s[0]", "MaxVonMises", "<=", 0),
                               O.ConstraintInfo("volume", "Volume", "<=", 1)))
    assert p.m == 2 and p.has_stress_limit
    mma = jig.get_optimizer("mma")
    mma.setup(p)
    assert mma.move == 0.05 and mma.info() == {"move": 0.05}
    mma.phase(O.Phase("beta", 16.0, 0))
    assert mma.info() == {"move": pytest.approx(0.0125)}
    mma.phase(O.Phase("round", 16.0, 1))              # a round keeps the move, resets history
    assert mma.info() == {"move": pytest.approx(0.0125)} and mma._mma._hist == []


@pytest.mark.parametrize("kind,stress", [("MaxVonMises", True), ("MaxFailureIndex", True),
                                         ("Compliance", False), ("NotAResponse", False)])
def test_every_stress_response_counts_as_a_stress_limit(kind, stress):
    """Any StressResponse gets the small stress move limit, whatever its measure."""
    p = O.Problem(n=3, lo=0.0, hi=1.0, objective="volume", objective_kind="Volume",
                  maximize=False, constraints=(O.ConstraintInfo("s", kind, "<=", 0),))
    assert p.has_stress_limit is stress
