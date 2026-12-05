"""Compare the surface-extraction methods of ``jig.realize`` (mesh backend).

    uv run benchmarks/surfaces.py                    # every case, h = 2, 1, 0.5, 0.25 mm
    uv run benchmarks/surfaces.py --quick            # h = 2, 1; no bracket
    uv run benchmarks/surfaces.py --cases box plate --methods mc dual-contouring
    uv run benchmarks/surfaces.py --out <dir>        # default: reports/benchmarks/surfaces-<time>/

Every method meshes the same sampled SDF, on shapes whose volume, area and
sharp edges are known exactly, turned off the grid axes (plus the parametric bracket, which has no
exact answer).  For each case, method and grid spacing h it measures:

accuracy     ``vol_err``, ``area_err``: relative to the exact values.
             ``d_mesh``: max distance from the mesh (vertices and points
             inside every triangle) to the true surface, as |phi|; ``d_mean``
             its mean.  ``d_surf``: max distance from points on the true
             surface to the mesh.  ``hausdorff`` = max of the two.
             ``feature``, ``feature_median``: max and median distance from
             points on the sharp edges and corners to the mesh.  Distances are in units of h.
             ``normal_mean``, ``normal_p95``: angle (deg) between each face's
             normal and the SDF gradient at its centroid.
             Zero-area faces are left out (they have no normal).
validity     ``closed`` (no boundary, non-manifold or misoriented edges) and
             ``topology_ok`` (expected components and genus).
quality      ``min_angle`` over all triangles, ``slivers``: share of
             triangles with a smallest angle under 10 deg; ``faces``;
             ``degenerate``: faces of zero area.
cost         ``time_ms`` (best of --repeats), ``sample_ms`` (the SDF
             sampling every method shares), ``mem_mb`` (peak traced
             allocation), ``sdf_evals`` (points at which the SDF was evaluated).

Distances use |phi| for mesh-to-surface, which is exact inside the shapes
here and a lower bound outside a Boolean; surface-to-mesh uses exact
point-triangle distances to the 12 triangles with the nearest centroids.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from jig.backends.contour import METHODS, project_to_surface, sdf_gradient
from jig.backends.mesh import mesh_topology, realize_mesh, sample_sdf
from jig.geometry import Box, Cylinder, Shape, Sphere

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import Report, best_time, markdown_table, observed_order, peak_memory  # noqa: E402

H_ALL = (2.0, 1.0, 0.5, 0.25)
H_QUICK = (2.0, 1.0)
TITLE = "Surface extraction: methods compared"


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------

# Centres off the grid, so no face lies exactly on a sample plane.
C = np.array([0.31, 0.17, -0.11])


def _box_features(center, size, per_edge: int = 9) -> np.ndarray:
    c, s = np.asarray(center, float), np.asarray(size, float) / 2
    signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    pts = [c + signs * s]
    t = np.linspace(-1, 1, per_edge + 2)[1:-1]
    for a in range(3):
        b, d = [i for i in range(3) if i != a]
        for sb in (-1, 1):
            for sd in (-1, 1):
                p = np.tile(c, (len(t), 1))
                p[:, a] += t * s[a]
                p[:, b] += sb * s[b]
                p[:, d] += sd * s[d]
                pts.append(p)
    return np.concatenate(pts)


def _rims(center, radius, zs, n: int = 64) -> np.ndarray:
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.concatenate([np.stack([center[0] + radius * np.cos(a), center[1] + radius * np.sin(a),
                                     np.full(n, center[2] + z)], 1) for z in zs])


def _domain(lo, hi):
    return SimpleNamespace(lo=tuple(lo), hi=tuple(hi))


def _rotation(angles_deg) -> np.ndarray:
    ax, ay, az = np.radians(angles_deg)
    rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
    ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
    rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    return rz @ ry @ rx


# Sharp edges at an angle to every grid axis: an axis-aligned box is a
# special case in which dual contouring is exact and marching cubes is not.
R = _rotation((17.0, 29.0, 41.0))


class Rotated(Shape):
    """``inner`` turned by ``rot`` about ``center``: phi(x) = inner(c + R^T (x - c)).
    For the benchmark only (jig has no rotation node yet)."""

    def __init__(self, inner, rot, center):
        self.inner, self.rot, self.center = inner, np.asarray(rot), np.asarray(center, float)

    def sdf(self, ctx, p):
        d = [p[i] - self.center[i] for i in range(3)]
        q = tuple(self.center[j] + sum(self.rot[i, j] * d[i] for i in range(3))
                  for j in range(3))
        return self.inner.sdf(ctx, q)


def _turn(points) -> np.ndarray:
    """Where points of the unrotated shape go under ``Rotated(.., R, C)``."""
    return C + (np.asarray(points) - C) @ R.T


def _around(half) -> SimpleNamespace:
    """A cube around C big enough for anything of half-diagonal ``half``, any rotation."""
    return _domain(C - half, C + half)


def cases() -> dict:
    """name -> case.  ``volume``/``area`` exact (None if unknown), ``features``
    points on sharp edges, ``components``/``genus`` expected."""
    r = 10.0
    sphere = dict(shape=Sphere(tuple(C), r), domain=_domain(C - 12, C + 12),
                  volume=4 / 3 * np.pi * r**3, area=4 * np.pi * r**2, features=None)

    size = np.array([20.0, 14.0, 10.0])
    box = dict(shape=Rotated(Box(tuple(C), tuple(size)), R, C),
               domain=_around(np.linalg.norm(size) / 2 + 2),
               volume=float(np.prod(size)),
               area=2 * float(size[0] * size[1] + size[1] * size[2] + size[0] * size[2]),
               features=_turn(_box_features(C, size)))

    rc, hc = 6.0, 16.0
    cyl = dict(shape=Cylinder(tuple(C), rc, hc), domain=_domain(C - 10, C + 10),
               volume=np.pi * rc**2 * hc, area=2 * np.pi * rc**2 + 2 * np.pi * rc * hc,
               features=_rims(C, rc, (-hc / 2, hc / 2)))

    ps, rh = np.array([40.0, 30.0, 6.0]), 5.0
    plate_shape = Rotated(Box(tuple(C), tuple(ps)) - Cylinder(tuple(C), rh, ps[2] + 4), R, C)
    plate = dict(shape=plate_shape, domain=_around(np.linalg.norm(ps) / 2 + 2),
                 volume=float(np.prod(ps)) - np.pi * rh**2 * ps[2],
                 area=2 * (ps[0] * ps[1] - np.pi * rh**2) + 2 * (ps[0] + ps[1]) * ps[2]
                 + 2 * np.pi * rh * ps[2],
                 features=_turn(np.concatenate([_box_features(C, ps), _rims(C, rh, (-3, 3))])),
                 genus=1)

    tw = np.array([30.0, 30.0, 1.5])
    thin = dict(shape=Rotated(Box(tuple(C), tuple(tw)), R, C),
                domain=_around(np.linalg.norm(tw) / 2 + 2),
                volume=float(np.prod(tw)),
                area=2 * float(tw[0] * tw[1] + tw[1] * tw[2] + tw[0] * tw[2]),
                features=_turn(_box_features(C, tw)))

    out = {"sphere": sphere, "box": box, "cylinder": cyl, "plate": plate, "thin-wall": thin}
    for c in out.values():
        c.setdefault("components", 1)
        c.setdefault("genus", 0)
        c.setdefault("values", {})
    return out


def bracket_case() -> dict:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "bracket"))
    from bracket import build_study

    study = build_study()
    return dict(shape=study.geometry, values=study.initial_values(), domain=study.domain,
                volume=None, area=None, features=None, components=1, genus=None)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def closest_on_triangles(p, a, b, c):
    """Closest points to ``p`` on triangles ``(a, b, c)``, all (N, 3), row by row
    (Ericson, Real-Time Collision Detection, §5.1.5)."""
    ab, ac, ap = b - a, c - a, p - a
    dot = lambda u, v: np.einsum("ij,ij->i", u, v)  # noqa: E731
    d1, d2 = dot(ab, ap), dot(ac, ap)
    bp = p - b
    d3, d4 = dot(ab, bp), dot(ac, bp)
    cp = p - c
    d5, d6 = dot(ab, cp), dot(ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        den = va + vb + vc
        out = a + ab * (vb / den)[:, None] + ac * (vc / den)[:, None]            # face
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        sel = (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0)                        # edge bc
        out[sel] = (b + (c - b) * w[:, None])[sel]
        w = d2 / (d2 - d6)
        sel = (vb <= 0) & (d2 >= 0) & (d6 <= 0)                                   # edge ac
        out[sel] = (a + ac * w[:, None])[sel]
        sel = (d6 >= 0) & (d5 <= d6)                                              # vertex c
        out[sel] = c[sel]
        v = d1 / (d1 - d3)
        sel = (vc <= 0) & (d1 >= 0) & (d3 <= 0)                                   # edge ab
        out[sel] = (a + ab * v[:, None])[sel]
        sel = (d3 >= 0) & (d4 <= d3)                                              # vertex b
        out[sel] = b[sel]
        sel = (d1 <= 0) & (d2 <= 0)                                               # vertex a
        out[sel] = a[sel]
    bad = ~np.isfinite(out).all(1)        # zero-area triangle: fall back to its vertices
    if bad.any():
        cand = np.stack([a[bad], b[bad], c[bad]], 1)
        k = np.argmin(np.linalg.norm(cand - p[bad][:, None], axis=2), 1)
        out[bad] = cand[np.arange(len(k)), k]
    return out


def distance_to_mesh(points: np.ndarray, mesh, k: int = 12) -> np.ndarray:
    """Distance from each point to the mesh, over the ``k`` triangles whose
    centroids are nearest (exact when the nearest triangle is among them)."""
    tri = mesh.vertices[mesh.faces]
    k = min(k, len(tri))
    _, idx = cKDTree(tri.mean(1)).query(points, k=k)
    idx = idx.reshape(len(points), k)
    p = np.repeat(points, k, axis=0)
    t = tri[idx.ravel()]
    q = closest_on_triangles(p, t[:, 0], t[:, 1], t[:, 2])
    return np.linalg.norm(q - p, axis=1).reshape(len(points), k).min(1)


# Barycentric points inside each triangle where |phi| is checked: the
# centroid and the three points halfway from it to the vertices.
_BARY = np.array([[1 / 3, 1 / 3, 1 / 3], [2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6],
                  [1 / 6, 1 / 6, 2 / 3]])


def triangle_angles(tri: np.ndarray) -> np.ndarray:
    """Smallest interior angle (deg) of each triangle (F, 3, 3)."""
    e = [tri[:, (i + 1) % 3] - tri[:, i] for i in range(3)]
    angs = []
    for i in range(3):
        u, v = e[i], -e[(i + 2) % 3]
        cos = np.einsum("ij,ij->i", u, v) / np.maximum(
            np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-300)
        angs.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    return np.min(angs, axis=0)


def surface_points(case: dict, h: float) -> np.ndarray:
    """Points on the true surface about ``h`` apart: a marching-cubes mesh at
    ``h``, its vertices projected onto the zero level set."""
    mesh = realize_mesh(case["shape"], case["values"], case["domain"], h, "mc")
    return project_to_surface(case["shape"], case["values"], mesh.vertices, h, iters=4)


class CountingShape:
    """Forwards ``evaluate`` and counts the points evaluated."""

    def __init__(self, shape):
        self.shape, self.points = shape, 0

    def evaluate(self, points, values=None):
        self.points += int(np.asarray(points).size // 3)
        return self.shape.evaluate(points, values)


def measure(name: str, case: dict, method: str, h: float, ref_pts: np.ndarray | None,
            repeats: int) -> dict:
    shape, values, domain = case["shape"], case["values"], case["domain"]
    run = lambda: realize_mesh(shape, values, domain, h, method)  # noqa: E731
    mesh, t_best, _ = best_time(run, repeats)
    counter = CountingShape(shape)
    realize_mesh(counter, values, domain, h, method)
    mem = peak_memory(run)
    _, t_sample, _ = best_time(lambda: sample_sdf(shape, values, np.array(domain.lo) - 2 * h,
                                                  np.array(domain.hi) + 2 * h, h), repeats)
    row = {"case": name, "method": method, "h": h, "time_ms": 1e3 * t_best,
           "sample_ms": 1e3 * t_sample, "mem_mb": mem, "sdf_evals": counter.points}

    top = mesh_topology(mesh)
    row.update({k: top[k] for k in ("faces", "components", "genus", "closed",
                                    "boundary_edges", "nonmanifold_edges")})
    row["topology_ok"] = (top["closed"] and top["components"] == case["components"]
                          and (case["genus"] is None or top["genus"] == case["genus"]))

    vol, area = mesh.volume(), mesh.area()
    row["volume"], row["area"] = vol, area
    row["vol_err"] = vol / case["volume"] - 1 if case["volume"] else None
    row["area_err"] = area / case["area"] - 1 if case["area"] else None

    tri = mesh.vertices[mesh.faces]
    inner = np.einsum("bk,fkj->fbj", _BARY, tri).reshape(-1, 3)
    d = np.abs(shape.evaluate(np.concatenate([mesh.vertices, inner]), values))
    row["d_mesh"], row["d_mean"] = d.max() / h, d.mean() / h
    if ref_pts is not None:
        row["d_surf"] = distance_to_mesh(ref_pts, mesh).max() / h
        row["hausdorff"] = max(row["d_mesh"], row["d_surf"])
    if case["features"] is not None:
        fd = distance_to_mesh(case["features"], mesh) / h
        row["feature"], row["feature_median"] = fd.max(), float(np.median(fd))

    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area2 = np.linalg.norm(n, axis=1)
    real = area2 > 1e-10 * h * h          # zero-area faces have no normal
    row["degenerate"] = int(np.count_nonzero(~real))
    n, tri_r = n[real] / area2[real, None], tri[real]
    g = sdf_gradient(shape, values, tri_r.mean(1), 1e-3 * h)
    g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-300)
    ang = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", n, g), -1, 1)))
    row["normal_mean"], row["normal_p95"] = ang.mean(), np.percentile(ang, 95)

    mins = triangle_angles(tri)
    row["min_angle"], row["slivers"] = mins.min(), float(np.mean(mins < 10.0))
    return row


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

ACCURACY = [("method", "method"), ("h", "h", "g"), ("vol err %", "vol_pct", "+.3f"),
            ("area err %", "area_pct", "+.3f"), ("Hausdorff/h", "hausdorff", ".3f"),
            ("mean dist/h", "d_mean", ".4f"), ("edge max/h", "feature", ".3f"),
            ("edge median/h", "feature_median", ".3f"),
            ("normal mean°", "normal_mean", ".2f"), ("normal p95°", "normal_p95", ".1f")]
VALIDITY = [("method", "method"), ("h", "h", "g"), ("faces", "faces"),
            ("closed", "closed"), ("non-manifold edges", "nonmanifold_edges"),
            ("topology", "topology_ok"), ("genus", "genus", "g"), ("zero-area", "degenerate"),
            ("min angle°", "min_angle", ".2f"), ("slivers %", "sliver_pct", ".2f"),
            ("time ms", "time_ms", ".1f"), ("sample ms", "sample_ms", ".1f"),
            ("memory MB", "mem_mb", ".1f"), ("SDF evals", "sdf_evals")]
ORDERS = [("vol_err", "volume"), ("hausdorff", "Hausdorff"), ("feature_median", "edge median"),
          ("normal_mean", "normal mean")]
FLOORS = {"vol_err": 1e-5, "hausdorff": 1e-3, "feature_median": 1e-3, "normal_mean": 1e-2}


def write_report(report: Report, case_names, methods, hs) -> None:
    rows = report.rows
    for r in rows:
        r["vol_pct"] = None if r.get("vol_err") is None else 100 * r["vol_err"]
        r["area_pct"] = None if r.get("area_err") is None else 100 * r["area_err"]
        r["sliver_pct"] = 100 * r["slivers"]

    # Orders: errors in mm (the */h columns times h) against h.
    order_rows = []
    for name in case_names:
        for m in methods:
            rs = sorted((r for r in rows if r["case"] == name and r["method"] == m),
                        key=lambda r: -r["h"])
            o = {"case": name, "method": m}
            for key, label in ORDERS:
                vals = [r.get(key) for r in rs]
                if key in ("hausdorff", "feature_median"):
                    vals = [None if v is None else v * r["h"] for v, r in zip(vals, rs)]
                elif key == "vol_err":
                    vals = [None if v is None else abs(v) for v in vals]
                o[label] = observed_order([r["h"] for r in rs], vals, floor=FLOORS[key])
            order_rows.append(o)

    # Summary: mean over the cases with exact answers, at each h.
    exact = [n for n in case_names if n != "bracket"]
    summary = []
    for h in hs:
        for m in methods:
            rs = [r for r in rows if r["method"] == m and r["h"] == h and r["case"] in exact]
            if not rs:
                continue
            mean = lambda k: float(np.mean([abs(r[k]) for r in rs if r.get(k) is not None]))  # noqa: E731
            summary.append({"h": h, "method": m, "vol": 100 * mean("vol_err"),
                            "haus": mean("hausdorff"), "feat": mean("feature"),
                            "feat_med": mean("feature_median"),
                            "normal": mean("normal_mean"), "sliv": 100 * mean("slivers"),
                            "ok": all(r["topology_ok"] for r in rs),
                            "time": float(np.sum([r["time_ms"] for r in rs]))})

    report.section("## Summary\n\nMeans over the cases with exact answers "
                   f"({', '.join(exact)}); |errors|, distances in units of h; "
                   "time is the total over those cases.\n\n" + markdown_table(summary, [
                       ("h", "h", "g"), ("method", "method"), ("abs vol err %", "vol", ".3f"),
                       ("Hausdorff/h", "haus", ".3f"), ("edge max/h", "feat", ".3f"),
                       ("edge median/h", "feat_med", ".3f"),
                       ("normal mean°", "normal", ".2f"), ("slivers %", "sliv", ".2f"),
                       ("all valid", "ok"), ("time ms", "time", ".0f")]))
    if len(hs) > 1:
        report.section("## Observed order of convergence\n\nSlope of log(error) against "
                       "log(h) over " + ", ".join(f"{h:g}" for h in hs) + " mm "
                       "(errors in mm; 2 is second order). Errors already at round-off "
                       "(1e-5 relative volume, 1e-3 mm, 0.01°) are left out.\n\n" + markdown_table(
                           order_rows, [("case", "case"), ("method", "method"),
                                        *[(lab, lab, ".2f") for _, lab in ORDERS]]))
    for name in case_names:
        rs = [r for r in rows if r["case"] == name]
        report.section(f"## {name}\n\n### Accuracy\n\n" + markdown_table(rs, ACCURACY)
                       + "\n\n### Validity, quality and cost\n\n" + markdown_table(rs, VALIDITY))


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true", help=f"h = {H_QUICK}, no bracket")
    ap.add_argument("--h", type=float, nargs="+", help="grid spacings (mm)")
    ap.add_argument("--cases", nargs="+", help="subset of: " + ", ".join([*cases(), "bracket"]))
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", help="output folder")
    ap.add_argument("--report-from", metavar="DIR",
                    help="measure nothing: rebuild DIR/report.md from DIR/results.json")
    args = ap.parse_args(argv)

    if args.report_from:
        report = Report.load(args.report_from)
        c = report.config
        write_report(report, c["cases"], c["methods"], tuple(c["h"]))
        return report.write(TITLE)

    hs = tuple(args.h or (H_QUICK if args.quick else H_ALL))
    all_cases = cases()
    names = args.cases or [*all_cases, *([] if args.quick else ["bracket"])]
    if "bracket" in names:
        all_cases["bracket"] = bracket_case()
    unknown = set(names) - set(all_cases)
    if unknown:
        ap.error(f"unknown cases: {sorted(unknown)}")

    report = Report("surfaces", args.out, config={
        "h": hs, "cases": names, "methods": args.methods, "repeats": args.repeats})
    for name in names:
        case = all_cases[name]
        # the bracket is large: its finest grid is left out
        case_hs = [h for h in hs if name != "bracket" or h >= 0.5]
        ref = (surface_points(case, max(min(case_hs) / 2, 0.125))
               if case["volume"] is not None else None)
        for h in case_hs:
            for m in args.methods:
                row = report.add(measure(name, case, m, h, ref, args.repeats))
                print(f"{name:9} {m:16} h={h:<5g} vol {row['vol_err'] or 0:+.4%} "
                      f"Hausdorff/h {row.get('hausdorff', float('nan')):.3f} "
                      f"{'closed' if row['closed'] else 'OPEN'} {row['time_ms']:.0f} ms",
                      flush=True)
    write_report(report, names, args.methods, hs)
    path = report.write(TITLE)
    print(f"wrote {path}")
    return path


if __name__ == "__main__":
    main()
