"""Physics, conditions and responses defined outside jig.

``examples/custom_physics`` is the plugin under test (electrical conduction);
``Creep`` below is a second one, which reads a state of jig's own."""

import dataclasses
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

import jig
from jig import geometry as G
from jig.physics.autodiff import AutodiffSolver

import custom_physics as ohmic
from test_heat import MAT, bracket, end
from test_load_cases import cantilever

needs_jax = pytest.mark.skipif(not jig.JaxBackend.is_available(), reason="JAX not installed")
BACKENDS = ["numpy", pytest.param("jax", marks=needs_jax)]


@dataclass(eq=False)
class Creep(jig.Physics, kind="tests.Creep"):
    """A creep rate at each node, an Arrhenius law of the temperature: no
    solve, so JAX differentiates it."""

    provides: ClassVar[tuple] = ("creep_rate",)
    reads: ClassVar[tuple] = ("temperature",)
    activation: float = 4000.0      # K

    def prepare(self, disc):
        return CreepSolver(self, disc)


class CreepSolver(AutodiffSolver):
    def __init__(self, physics, disc):
        self.physics, self.disc = physics, disc

    def shapes(self):
        return {"creep_rate": (len(self.disc.cases), self.disc.grid.n_nodes)}

    def trace(self, kind, fields, states):
        import jax.numpy as jnp
        T = states["temperature"] + 273.15
        return {"creep_rate": jnp.exp(self.physics.activation * (1 / 293.15 - 1 / T))}


@dataclass(eq=False)
class MeanCreep(jig.Response, kind="tests.MeanCreep"):
    """Creep rate averaged over the material: depends on a state and on ``vol``."""

    reads: ClassVar[tuple] = ("creep_rate",)
    name: str = "creep"

    def evaluate(self, view):
        rate = view.states["creep_rate"].mean(0)
        w, _ = view.node_fill()
        mean = w @ rate / w.sum()
        d_rate = np.broadcast_to(w / w.sum() / len(view.states["creep_rate"]),
                                 view.states["creep_rate"].shape)
        return mean, {"creep_rate": d_rate, "vol": view.node_fill_vjp((rate - mean) / w.sum())}, None


@dataclass(eq=False)
class StiffStress(jig.MaxVonMises, kind="tests.StiffStress"):
    """A subclass of a response of jig's, with another default."""

    P: float = 12.0


def creeping(**kw):
    study = bracket(**kw)
    study.physics = [Creep()]
    study.monitor = study.monitor + [MeanCreep(), StiffStress(name="stiff")]
    return study


# -- results -------------------------------------------------------------------------------------

@pytest.mark.parametrize("backend", BACKENDS)
def test_a_bar_obeys_ohms_law(backend):
    L, A, sigma, amperes = 40.0, 64.0, 25e6, 300.0
    cold, hot = end(0, 0, "cold"), end(L, 0, "hot")
    study = jig.Study(G.box_between((0, 0, 0), (L, 8, 8)), MAT, jig.Domain((0, -2, -2), (L, 10, 10), 1.0),
                      [], [], jig.Minimize(jig.Mass()), monitor=[ohmic.Voltage(hot)],
                      physics=[ohmic.Ohmic(sigma)],
                      conditions=[ohmic.Ground(cold), ohmic.Current(hot, amperes)])
    ev = study.analysis(backend).run(gradients=False)
    assert ev.responses["voltage"] == pytest.approx(amperes * L / (1e-3 * sigma * A), rel=0.015)
    assert set(ev.states) == {"potential"} and "potential" in ev.fields


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("build", [lambda: ohmic.build_study(4.0), pytest.param(creeping, marks=needs_jax),
                                   pytest.param(lambda: creeping(cases=True), marks=needs_jax)],
                         ids=["ohmic", "creep", "creep-cases"])
def test_gradients_match_finite_differences(build, backend):
    """Through the plugin's own solve, through jig's conduction to a state
    the plugin reads, and through a field the response reads directly."""
    an = build().analysis(backend)
    x = {p.name: p.value + 0.0137 * (p.bounds[1] - p.bounds[0]) for p in an.study.design_params()}
    ev = an.run(x)
    for j, p in enumerate(an.study.design_params()):
        eps = 1e-5 * (p.bounds[1] - p.bounds[0])
        hi = an.run({**x, p.name: x[p.name] + eps}, gradients=False).responses
        lo = an.run({**x, p.name: x[p.name] - eps}, gradients=False).responses
        for label, g in ev.gradients.items():
            fd = (hi[label] - lo[label]) / (2 * eps)
            assert g[j] == pytest.approx(fd, rel=2e-3, abs=1e-6 * abs(ev.responses[label])), (label, p.name)
    rng = np.random.default_rng(1)
    rho = rng.uniform(0.3, 0.9, an.discretization.grid.n_elements)
    v = rng.standard_normal(rho.size)
    ev = an.run_density(rho)
    hi, lo = (an.run_density(rho + s * 1e-5 * v, gradients=False).responses for s in (1, -1))
    for label, g in ev.gradients.items():
        assert g @ v == pytest.approx((hi[label] - lo[label]) / 2e-5, rel=1e-4,
                                      abs=1e-7 * abs(ev.responses[label])), label


@needs_jax
def test_a_subclassed_response_keeps_its_parents_implementation():
    study = bracket()
    study.monitor = [StiffStress(name="a"), jig.MaxVonMises(P=12.0, name="b")]
    for backend in ("numpy", "jax"):
        ev = study.analysis(backend).run()
        assert ev.responses["a"] == ev.responses["b"]


def test_optimize_limits_a_plugins_response():
    study = ohmic.build_study(4.0)
    study.constraints = study.constraints[:1]
    result = jig.optimize(study, verbose=False)
    assert result.final.responses["voltage"] == pytest.approx(8e-3, rel=0.01)


def test_a_shape_that_cuts_the_current_off_fails_its_load_path():
    study = ohmic.build_study(4.0)
    d = study.analysis("numpy").discretization
    rho = np.ones(d.grid.n_elements)
    assert d.unsupported_loads(rho) == 0
    rho[np.abs(d.centers[:, 0] - 50.0) < 5] = 0.0
    assert d.unsupported_loads(rho) > 0


# -- what the body-fitted check may say --------------------------------------------------------------

def test_validate_never_passes_what_it_cannot_check():
    """The plugin gives no body-fitted model: the stress is checked, the
    voltage is reported as not checked."""
    v = jig.validate(ohmic.build_study(4.0), size=5.0)
    assert set(v.responses) == {"mass", "max_von_mises"}
    assert v.not_checked == {"voltage": "ohmic.Ohmic has no body-fitted model"}
    assert "NOT CHECKED: ohmic.Ohmic" in v.summary()
    assert v.to_dict()["not_checked"] == v.not_checked


def test_a_generated_part_falls_back_to_the_voxel_check():
    """Judged on the body-fitted check where it has a reading, on the voxel
    check where it has none; with neither, the part is not feasible."""
    part = cantilever((0.0, 0.0, -100.0))
    study = part.to_study()
    wall, tip = study.supports[0].region, study.loads[0].region
    part = dataclasses.replace(
        part, physics=[ohmic.Ohmic(25e6)], conditions=[ohmic.Ground(wall), ohmic.Current(tip, 100.0)],
        constraints=[jig.Volume() <= 1200.0, ohmic.Voltage(tip) <= 20e-3])
    result = jig.generate(part, maxiter=12, check_voxel=2.0, check_rounds=1, validate=3.0, verbose=False)
    assert set(result.validation.not_checked) == {"voltage"}
    values, _ = result.judged()
    assert values["voltage"] == result.checked["voltage"]
    assert "not checked body-fitted: ohmic.Ohmic has no body-fitted model" in result.report()
    json.dumps(result.to_dict())
    result.checks.clear()
    assert "[NOT CHECKED] voltage" in result.report()
    assert result.validation_data()["feasible"] is False


# -- declarations --------------------------------------------------------------------------------------

def test_a_plugins_nodes_round_trip_through_json():
    study = ohmic.build_study(4.0)
    again = jig.from_dict(json.loads(study.to_json()))
    assert again.to_dict() == study.to_dict() and isinstance(again.conditions[0], ohmic.Ground)
    assert again.evaluate(gradients=False).responses == study.evaluate(gradients=False).responses


def test_jig_run_finds_an_installed_plugin(tmp_path):
    """A process that never imports the plugin loads its study from JSON
    through the ``jig.plugins`` entry point."""
    site = tmp_path / "site"
    info = site / "ohmic-1.0.dist-info"
    info.mkdir(parents=True)
    (site / "ohmic_plugin.py").write_text(Path(ohmic.__file__).read_text(encoding="utf-8"), encoding="utf-8")
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: ohmic\nVersion: 1.0\n")
    (info / "entry_points.txt").write_text("[jig.plugins]\nohmic = ohmic_plugin\n")
    path = ohmic.build_study(4.0).save(tmp_path / "study.json")
    code = f"import jig; print(jig.load(r'{path}').evaluate(gradients=False).responses['voltage'])"
    run = lambda env: subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    clean = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    bad = run(clean)
    assert bad.returncode != 0 and "ohmic." in bad.stderr
    good = run({**clean, "PYTHONPATH": str(site)})
    assert good.returncode == 0, good.stderr
    want = ohmic.build_study(4.0).evaluate(gradients=False).responses["voltage"]
    assert float(good.stdout) == pytest.approx(want, rel=1e-9)


def test_names_of_jigs_own_nodes_are_taken():
    with pytest.raises(jig.ModelError, match="already has a node called 'HeatSource'"):
        type("HeatSource", (jig.Condition,), {})
    assert jig.from_dict(jig.Volume().to_dict()).kind == "Volume"


def test_physics_that_do_not_fit_together_are_refused():
    def analyse(**kw):
        return dataclasses.replace(creeping(), **kw).analysis("numpy")

    @dataclass(eq=False)
    class Forwards(jig.Physics, kind="tests.Forwards"):
        provides: ClassVar[tuple] = ("a",)
        reads: ClassVar[tuple] = ("b",)

    @dataclass(eq=False)
    class Backwards(jig.Physics, kind="tests.Backwards"):
        provides: ClassVar[tuple] = ("b",)
        reads: ClassVar[tuple] = ("a",)

    with pytest.raises(jig.ModelError, match="one physics per state"):
        analyse(physics=[Creep(), Creep()])
    with pytest.raises(jig.ModelError, match="Two-way coupling has to be one physics"):
        analyse(physics=[Creep(), Forwards(), Backwards()])
    with pytest.raises(jig.ModelError, match=r"tests.Forwards reads \['b'\]"):
        analyse(physics=[Creep(), Forwards()])
    with pytest.raises(jig.ModelError, match="which no physics of the study provides"):
        analyse(physics=[])
    study = ohmic.build_study(4.0)
    with pytest.raises(jig.ModelError, match="add it to Study.physics"):
        dataclasses.replace(study, physics=[]).analysis("numpy")
