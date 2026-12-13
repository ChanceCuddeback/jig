"""Surface extraction (jig.backends.contour) and the benchmark that compares the methods."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import jig
from jig.backends.contour import METHODS, project_to_surface, sdf_gradient
from jig.backends.mesh import TriMesh, mesh_topology, realize_mesh
from jig.geometry import Box, Cylinder, SampledField, Sphere

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import surfaces as S  # noqa: E402
from harness import markdown_table, observed_order  # noqa: E402

CENTER = (0.31, 0.17, -0.11)
DOMAIN = SimpleNamespace(lo=(-12, -12, -12), hi=(12, 12, 12))
SPHERE = Sphere(CENTER, 8.0)


@pytest.mark.parametrize("method", METHODS)
def test_every_method_gives_a_closed_outward_mesh(method):
    mesh = realize_mesh(SPHERE, {}, DOMAIN, 1.0, method)
    top = mesh_topology(mesh)
    assert top["closed"] and top["components"] == 1 and top["genus"] == 0
    exact = 4 / 3 * np.pi * 8.0**3
    assert mesh.volume() == pytest.approx(exact, rel=0.02)          # positive: outward
    assert np.abs(SPHERE.evaluate(mesh.vertices)).max() < 0.1


def test_realize_takes_the_method_and_rejects_unknown_ones():
    mesh = jig.realize(SPHERE, {}, DOMAIN, resolution=2.0, method="dual-contouring")
    assert isinstance(mesh, TriMesh) and len(mesh.faces) > 0
    with pytest.raises(ValueError, match="method must be one of"):
        jig.realize(SPHERE, {}, DOMAIN, resolution=2.0, method="nope")


def test_a_hole_shows_up_as_genus_and_a_missing_face_as_boundary():
    plate = Box(CENTER, (20, 16, 4)) - Cylinder(CENTER, 3.0, 8.0)
    mesh = realize_mesh(plate, {}, DOMAIN, 0.5, "mc")
    top = mesh_topology(mesh)
    assert top["closed"] and top["genus"] == 1
    holed = mesh_topology(TriMesh(mesh.vertices, mesh.faces[1:]))
    assert not holed["closed"] and holed["boundary_edges"] == 3
    flipped = mesh.faces.copy()
    flipped[0] = flipped[0, ::-1]
    assert mesh_topology(TriMesh(mesh.vertices, flipped))["misoriented_edges"] == 3


def test_dual_contouring_keeps_the_corners_marching_cubes_cuts():
    case = S.cases()["box"]                      # turned off the grid axes
    dist = {m: np.median(S.distance_to_mesh(
        case["features"], realize_mesh(case["shape"], {}, case["domain"], 1.0, m)))
        for m in ("mc", "dual-contouring")}
    # the worst corner is not much better: a corner whose cell sees only two
    # of its three faces cannot be placed (measured 0.6 h against 0.78 h)
    assert dist["dual-contouring"] < 0.3 * dist["mc"]


def test_gradient_is_the_normal_also_on_a_sampled_field():
    rng = np.random.default_rng(0)
    d = rng.normal(size=(50, 3))
    p = np.asarray(CENTER) + 8.0 * d / np.linalg.norm(d, axis=1, keepdims=True)
    radial = (p - CENTER) / 8.0
    np.testing.assert_allclose(sdf_gradient(SPHERE, {}, p, 1e-3), radial, atol=1e-6)
    # a generated design is a SampledField, which dual numbers cannot differentiate
    h = 0.5
    ax = np.arange(-12, 12 + h, h)
    X = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1)
    field = SampledField((-12, -12, -12), h, SPHERE.evaluate(X))
    g = sdf_gradient(field, {}, p, 1e-2)
    cos = np.einsum("ij,ij->i", g, radial) / np.linalg.norm(g, axis=1)
    assert cos.min() > 0.99


def test_projection_puts_vertices_on_the_surface():
    mesh = realize_mesh(SPHERE, {}, DOMAIN, 2.0, "mc")
    moved = project_to_surface(SPHERE, {}, mesh.vertices, 2.0)
    assert np.abs(SPHERE.evaluate(moved)).max() < 1e-6 < np.abs(SPHERE.evaluate(mesh.vertices)).max()


def test_closest_point_on_triangles_matches_brute_force():
    rng = np.random.default_rng(1)
    a, b, c, p = (rng.normal(size=(200, 3)) for _ in range(4))
    q = S.closest_on_triangles(p, a, b, c)
    s, t = np.meshgrid(np.linspace(0, 1, 301), np.linspace(0, 1, 301))
    keep = s + t <= 1
    s, t = s[keep], t[keep]
    for i in range(len(p)):
        pts = a[i] + np.outer(s, b[i] - a[i]) + np.outer(t, c[i] - a[i])
        brute = np.linalg.norm(pts - p[i], axis=1).min()
        assert np.linalg.norm(q[i] - p[i]) == pytest.approx(brute, abs=5e-3)
        assert np.linalg.norm(q[i] - p[i]) <= brute + 1e-12


def test_observed_order_and_tables():
    h = [2.0, 1.0, 0.5]
    assert observed_order(h, [3 * x**2 for x in h]) == pytest.approx(2.0)
    assert observed_order([1.0], [1.0]) is None
    table = markdown_table([{"a": 1.23456, "b": None, "c": True}],
                           [("A", "a", ".2f"), ("B", "b"), ("C", "c")])
    assert table.splitlines()[-1] == "| 1.23 | — | yes |"


def test_benchmark_writes_its_report(tmp_path):
    out = S.main(["--cases", "sphere", "box", "--h", "2", "1",
                  "--methods", "mc", "dual-contouring", "--repeats", "1", "--out", str(tmp_path)])
    data = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert len(data["rows"]) == 2 * 2 * 2 and data["environment"]["commit"]
    sphere = [r for r in data["rows"] if r["case"] == "sphere"]
    assert all(r["topology_ok"] and abs(r["vol_err"]) < 0.05 for r in sphere)
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "## Observed order of convergence" in report and "## box" in report
    (out / "report.md").unlink()
    assert S.main(["--report-from", str(out)]) == out
    assert (out / "report.md").read_text(encoding="utf-8") == report
    assert json.loads((out / "results.json").read_text(encoding="utf-8"))["rows"] == data["rows"]
