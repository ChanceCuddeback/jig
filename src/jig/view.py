"""Watch a recorded run in 3D (PyVista).

``jig-view`` follows a run directory written by ``jig.Recorder`` while the
run is still going, or replays one that has finished::

    uv run examples/bracket_generative/bracket_generative.py --record runs     # one terminal
    uv run jig-view runs                                     # another

The window shows the current design as a surface coloured by one of the run's
fields (von Mises stress, failure index, temperature, or a field of a user's
own physics; ``--field``), the latest shape check (``generate``), and each response against its
limit over the iterations.  When the run ends with a body-fitted check
(``generate(validate=...)``), the check panel shows that instead: the
surface of the tetrahedral mesh, coloured by the same field.  It reads only
the run directory (``docs/icd.md``), so it works on a run in another process or copied from
another machine.

Draws with PyVista, a core dependency, imported on first use.
"""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .events import as_volume
from .limits import reference
from .recorder import MANIFEST, RunReader, list_runs


def _pyvista():
    """PyVista, imported on first use.  It takes seconds to load, and the
    viewer must note when it was launched before that (``find_run``)."""
    try:
        import pyvista
    except ImportError as e:  # pragma: no cover
        raise ImportError("the viewer needs PyVista, a core dependency: uv sync") from e
    return pyvista


AXES = {"x": 0, "y": 1, "z": 2}
# Okabe-Ito: distinguishable with the common colour-vision deficiencies.
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]
OVER_LIMIT = "#d62728"
UNCOLOURED = "#cbd2d9"
# jig's own fields (docs/icd.md §5.3) with the title of their scale, in the
# order the viewer prefers them.  Any other field is titled by its name.
TITLES = {"von_mises": "von Mises (MPa)", "failure_index": "failure index",
          "temperature": "temperature (degC)"}
FROM_ZERO = ("von_mises", "failure_index")     # no stress is zero; other scales start at the data
# The field a response's limit applies to, for recordings from before schema
# 1.9, which do not say.
PEAK_OF = {"MaxVonMises": "von_mises", "MaxFailureIndex": "failure_index",
           "MaxTemperature": "temperature"}


def field_names(arrays) -> list[str]:
    """The names of the scalar fields an event carries besides the density,
    jig's own first: one value per element, or per vertex of a validation."""
    n = len(arrays["rho"] if "rho" in arrays else arrays["vertices"])
    found = [k for k, a in arrays.items() if k != "rho" and np.shape(a) == (n,)]
    return [k for k in TITLES if k in found] + [k for k in found if k not in TITLES]


# ---------------------------------------------------------------------------
# Fields -> surfaces
# ---------------------------------------------------------------------------

def whole_volume(grid: dict, values) -> tuple[np.ndarray, np.ndarray]:
    """A field as an (nx, ny, nz) array over the whole part, and its minimum
    corner.  A mirrored grid (``docs/icd.md`` §5.2) is reflected."""
    vol = as_volume(grid, np.asarray(values, float))
    origin = np.array(grid["origin"], float)
    if grid.get("mirror"):
        a = AXES[grid["mirror"]]
        vol = np.concatenate([np.flip(vol, a), vol], axis=a)
        origin[a] -= grid["shape"][a] * grid["h"]
    return vol, origin


def _to_nodes(cells: np.ndarray, reduce) -> np.ndarray:
    """Cell values (with one empty layer added around them) to the nodes of
    that padded grid: ``reduce`` over the eight cells around each node."""
    q = np.pad(cells, 2)
    n = np.array(cells.shape) + 3
    views = [q[i:i + n[0], j:j + n[1], k:k + n[2]]
             for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    return reduce(np.stack(views), axis=0)


def surface(grid: dict, rho, values=None, level: float = 0.5, solid: float = 0.5,
            name: str = "von_mises"):
    """The ``rho = level`` surface of a field as a ``pyvista.PolyData``.

    Element values are averaged to the nodes and contoured; an empty layer
    around the grid closes the surface where material reaches the domain
    boundary.  With ``values``, the field ``name``, each surface point carries
    the largest value of the elements around it with ``rho >= solid``, so
    void elements (whose stress means nothing, ``docs/icd.md`` §5.3) never
    colour the surface."""
    h = float(grid["h"])
    r, origin = whole_volume(grid, rho)
    img = _pyvista().ImageData(dimensions=np.array(r.shape) + 3, spacing=(h, h, h),
                       origin=tuple(origin - h))
    img.point_data["rho"] = _to_nodes(r, np.mean).ravel(order="F")
    if values is not None:
        v, _ = whole_volume(grid, values)
        kept = (r >= solid) & np.isfinite(v)
        # What void adds to the maximum: no stress, or the lowest value in material.
        low = 0.0 if name in FROM_ZERO or not kept.any() else float(v[kept].min())
        img.point_data[name] = low + _to_nodes(np.where(kept, v - low, 0.0), np.max).ravel(order="F")
    return img.contour([level], scalars="rho")


def domain_outline(grid: dict):
    r, origin = whole_volume(grid, np.zeros(int(np.prod(grid["shape"]))))
    hi = origin + grid["h"] * np.array(r.shape)
    return _pyvista().Box(bounds=(origin[0], hi[0], origin[1], hi[1], origin[2], hi[2])).outline()


# ---------------------------------------------------------------------------
# The view
# ---------------------------------------------------------------------------

class RunView:
    """A run's events drawn in a PyVista window.

    ``feed`` takes events in order and only updates state; ``draw`` brings
    the window up to date with the latest of them.  Feeding many events and
    drawing once is how the viewer keeps up with a fast run.

    ``field`` is the field that colours the surfaces; by default the first
    of ``field_names`` that a constraint limits, else the first.  ``clim``,
    (low, high), fixes the colour scale; by default it ends at the field's
    limit, with what is above it in red, or at the largest value."""

    def __init__(self, off_screen: bool = False, window_size=(1600, 650),
                 field: str | None = None, clim: tuple[float, float] | None = None):
        if clim is not None and not clim[0] < clim[1]:
            raise ValueError(f"the colour range must rise, got {clim[0]:g} to {clim[1]:g}")
        self.field, self.clim = field, clim
        self.off_screen = off_screen
        self.window_size = window_size
        self.plotter = None
        self.start: dict | None = None
        self.grids: dict = {}
        self.targets: dict = {}
        self.evaluation = None         # latest evaluation (or the run's final state)
        self.fields = None             # latest of those that carries fields to draw
        self.check = None
        self.checks: dict = {}         # round -> check event
        self.validation = None         # the body-fitted check, which outranks the checks
        self.finished = None
        self.error: str | None = None
        self.x: list = []
        self.series: dict = {}         # curve (``_curves``) -> list of values as drawn (``_drawn``)
        self.check_points: dict = {}   # curve -> ([iterations], [shape values as drawn])
        self.validation_points: dict = {}  # curve -> ([iterations], [values as drawn])
        self._dirty = set()
        self._lines: dict = {}
        self._scatters: dict = {}
        self._framed: set = set()
        self._first: dict = {}         # label -> first value, if it is a scale (``_drawn``)

    # -- state -----------------------------------------------------------------
    def feed(self, ev) -> None:
        d = ev.data
        if ev.type == "run.started":
            self.start = d
        elif ev.type == "grid":
            self.grids[d["id"]] = d
        elif ev.type == "round.started" and "targets" in d:
            self.targets = d["targets"]
        elif ev.type == "evaluation":
            self.evaluation = ev
            if "rho" in ev.arrays:     # a Recorder with fields_every > 1 thins them
                self.fields = ev
            self.x.append(d["index"])
            for name, (label, limit) in self._curves().items():
                v = d["responses"].get(label)
                if label not in self._first:
                    self._first[label] = abs(v or 1.0) if limit is None else reference(0.0, v or 0.0)
                self.series.setdefault(name, []).append(self._drawn(label, limit, v))
            self._dirty |= {"model", "chart"}
        elif ev.type == "check":
            self.check = self.checks[d["round"]] = ev
            for name, (label, limit) in self._curves().items():
                if limit is None:
                    continue
                xs, ys = self.check_points.setdefault(name, ([], []))
                xs.append(d["iterations"] - 1)
                ys.append(self._drawn(label, limit, d["shape"].get(label)))
            self._dirty |= {"check", "chart"}
        elif ev.type == "validation":
            self.validation = ev
            for name, (label, limit) in self._curves().items():
                if limit is not None:
                    self.validation_points[name] = (
                        [d["iterations"] - 1], [self._drawn(label, limit, d["responses"].get(label))])
            self._dirty |= {"check", "chart"}
        elif ev.type == "run.finished":
            self.finished = ev
            if "rho" in ev.arrays:   # the final design, as the last frame of the model view
                self.evaluation = self.fields = ev
            chosen = (d.get("result") or {}).get("chosen_round")
            if chosen in self.checks:  # the check of the design generate returned
                self.check = self.checks[chosen]
            self._dirty |= {"model", "check", "status"}

    def drain(self, events: queue.Queue) -> bool:
        """Feed every event waiting in ``events``; True if there were any.
        An exception in the queue (from the reader thread) is shown, not raised."""
        got = False
        while True:
            try:
                ev = events.get_nowait()
            except queue.Empty:
                return got
            got = True
            if isinstance(ev, Exception):
                self.error = str(ev)
                self._dirty.add("status")
            else:
                self.feed(ev)

    def _curves(self) -> dict:
        """The chart's curves, name -> (response label, limit): one per
        constraint, named after its response, or like ``"sag <= 0.1"`` where
        a response has several limits; and the objective (no limit)."""
        cons = self.start["constraints"]
        labels = [c["label"] for c in cons]
        out = {c["label"] if labels.count(c["label"]) == 1 else
               f"{c['label']} {c['sense']} {c['limit']:g}": (c["label"], c["limit"]) for c in cons}
        obj = self.start["objective"]["label"]
        if obj not in labels:
            out[obj] = (obj, None)
        return out

    def _drawn(self, label: str, limit, value) -> float:
        """A response as the chart draws it: over its limit, so that every
        limit is the line at 1 (a negative one too: both signs cancel); for
        a limit of 0, which cannot divide, 1 + value / first value.  The
        objective is drawn over its first value."""
        if value is None:
            return np.nan
        if limit:
            return value / limit
        return value / self._first.get(label, 1.0) + (0.0 if limit is None else 1.0)

    @property
    def kind(self) -> str:
        return self.start["kind"]

    def _responses_of(self, name: str) -> dict:
        """The responses (label -> catalogue entry) that are the largest value
        of the field ``name``, so that a limit on one holds for the field."""
        old = int(self.start["version"].split(".")[1]) < 9
        return {r["label"]: r for r in self.start["responses"]
                if (PEAK_OF.get(r["kind"]) if old else r.get("field")) == name}

    def field_limit(self, name: str) -> float | None:
        """The lowest upper limit on the field ``name``, if it has one."""
        peaks = self._responses_of(name)
        return min((c["limit"] for c in self.start["constraints"]
                    if c["sense"] == "<=" and c["label"] in peaks), default=None)

    def coloured_by(self) -> str | None:
        """The field that colours the surfaces."""
        names = field_names(self.fields.arrays) if self.fields is not None else []
        if self.field in names:
            return self.field
        return next((k for k in names if self.field_limit(k) is not None),
                    names[0] if names else None)

    def unknown_field(self) -> str | None:
        """What is wrong with the ``field`` asked for, once the run shows it."""
        if self.field is None or self.fields is None:
            return None
        names = field_names(self.fields.arrays)
        return None if self.field in names else \
            f"the run has no field {self.field!r}; it has {', '.join(names) or 'none'}"

    def _title_of(self, name: str) -> str:
        unit = next((r["unit"] for r in self._responses_of(name).values() if r["unit"]), "")
        return TITLES.get(name) or (f"{name} ({unit})" if unit else name)

    def _colour_range(self, name: str, values) -> tuple[tuple[float, float], bool]:
        """The colour scale for ``values`` of the field ``name``, and whether
        it ends at a limit."""
        if self.clim is not None:
            return self.clim, False
        seen = values[np.isfinite(values)]
        low, top = (float(seen.min()), float(seen.max())) if len(seen) else (0.0, 1.0)
        limit = self.field_limit(name)
        if limit is not None:
            top = limit
        if name in FROM_ZERO:
            low = 0.0
        if low >= top:               # one value everywhere, or all of it over the limit
            low = top - (abs(top) or 1.0)
        return (low, top), limit is not None

    # -- drawing -----------------------------------------------------------------
    def _build(self):
        # A check panel for generate, and for optimize runs with a check grid.
        checked = self.kind in ("generate", "refine") or             bool(self.start.get("settings", {}).get("check_voxel"))
        pv = _pyvista()
        p = pv.Plotter(shape=(1, 3) if checked else (1, 2), off_screen=self.off_screen,
                       window_size=self.window_size, border=False)
        p.set_background("white")
        self.views = {"model": (0, 0), "check": (0, 1), "chart": (0, 2)} if checked else \
            {"model": (0, 0), "chart": (0, 1)}
        outline = domain_outline(self.grids[self._model_grid()])
        for name in ("model", "check"):
            if name in self.views:
                p.subplot(*self.views[name])
                p.add_mesh(outline, color="#9aa5b1", name="outline")
        if checked:
            p.link_views([0, 1])
        p.subplot(*self.views["chart"])
        chart = pv.Chart2D(x_label="evaluation", y_label="value / limit")
        self._limit_line = chart.line([0, 1], [1, 1], color="#7b8794", style="--", label="limit")
        chart.legend_visible = True
        p.add_chart(chart)
        self.chart = chart
        self.plotter = p
        self._dirty |= {"model", "check", "chart", "status"}

    def _mesh(self, view: str, ev, grid_id: str, solid: float, title: str):
        grid = self.grids[grid_id]
        name = self.coloured_by()
        self._show(view, surface(grid, ev.arrays["rho"], ev.arrays.get(name), solid=solid,
                                 name=name), title)

    def validation_surface(self):
        """The body-fitted check's surface (``docs/icd.md`` §4.7) as a
        ``pyvista.PolyData``: the whole part in mm, on no grid."""
        a = self.validation.arrays
        tri = np.asarray(a["triangles"], np.int64)
        faces = np.hstack([np.full((len(tri), 1), 3), tri]).ravel()
        mesh = _pyvista().PolyData(np.asarray(a["vertices"], float), faces)
        for name in field_names(a):
            mesh.point_data[name] = np.asarray(a[name], float)
        return mesh

    def _show(self, view: str, mesh, title: str):
        p = self.plotter
        p.subplot(*self.views[view])
        if mesh.n_points == 0:
            p.remove_actor(view)
        else:
            name = self.coloured_by()
            if name in mesh.point_data:
                clim, limited = self._colour_range(name, mesh.point_data[name])
                # NaN (a validation's vertices that only an inclusion holds) is grey.
                how = dict(scalars=name, cmap="viridis" if name != "temperature" else "inferno",
                           clim=clim, above_color=OVER_LIMIT if limited else None,
                           nan_color=UNCOLOURED,
                           scalar_bar_args={"title": self._title_of(name), "vertical": False,
                                            "n_labels": 3, "fmt": "%.4g", "color": "black"})
            else:                    # this check does not carry the field
                how = dict(color=UNCOLOURED, scalars=None)
            p.add_mesh(mesh, name=view, smooth_shading=True, reset_camera=False, **how)
            if view not in self._framed and not (view == "check" and "model" in self._framed):
                p.view_isometric()
                p.reset_camera()
                self._framed.add(view)
        p.add_text(title, position="upper_left", font_size=9, color="black", name=f"{view}-text")

    def _response_lines(self, values: dict, limits: bool = True) -> list[str]:
        s = self.start
        units = {r["label"]: r["unit"] for r in s["responses"]}
        rows = []
        obj = s["objective"]["label"]
        rows.append(f"{s['objective']['sense']} {obj} = {_fmt(values.get(obj))} {units.get(obj, '')}")
        for c in s["constraints"]:
            v = values.get(c["label"])
            ok = v is not None and (v <= c["limit"] if c["sense"] == "<=" else v >= c["limit"])
            tag = "" if not limits else "  not checked" if v is None else "  ok" if ok else "  over"
            rows.append(f"{c['label']} = {_fmt(v)} {c['unit']}  ({c['sense']} {c['limit']:.4g}){tag}")
        return rows

    def _model_grid(self, ev=None) -> str:
        """Grid of an event's fields: its own ``grid``, else the run's first
        optimization grid (``"analysis"``, or ``"shape"`` for ``refine``)."""
        if ev is not None and ev.data.get("grid") in self.grids:
            return ev.data["grid"]
        return "analysis" if "analysis" in self.grids else "shape"

    def _model_title(self) -> str:
        ev = self.evaluation
        d = ev.data
        g = self.grids[self._model_grid(ev)]
        if ev.type == "run.finished":
            what = ("Final shape stage" if self._model_grid(ev) == "shape" else
                    "Final density model" if self.kind == "generate" else "Final design")
            head = f"{what} ({g['h']:.3g} mm grid)"
            values = d["result"]["final_responses"]
        elif d.get("stage") == "shape":
            head = f"Shape stage ({g['h']:.3g} mm)  iteration {d['index']}  round {d['round']}"
            values = d["responses"]
        elif self.kind == "generate":
            head = (f"Density model ({g['h']:.3g} mm)  iteration {d['index']}  "
                    f"beta {d['beta']:g}  round {d['round']}")
            values = d["responses"]
        else:
            head = f"Design ({g['h']:.3g} mm)  evaluation {d['index'] + 1}  round {d['round'] + 1}"
            values = d["responses"]
        rows = [head] + self._response_lines(values, limits=self.kind != "generate")
        if self.targets and ev.type != "run.finished":
            rows.append("targets: " + ", ".join(f"{k} {_fmt(v)}" for k, v in self.targets.items()))
        return "\n".join(rows)

    def _check_verdict(self, d: dict) -> str:
        if d["feasible"]:
            return "meets the limits"
        tol = self.start["settings"].get("check_tol", 0.02)
        met = all((d["shape"][c["label"]] - c["limit"]) * (1 if c["sense"] == "<=" else -1)
                  <= tol * (abs(c["limit"]) or 1.0) for c in self.start["constraints"])
        return "too close to a limit to be sure" if met and not d.get("unsupported_loads") else "VIOLATES a limit"

    def _check_title(self) -> str:
        d = self.check.data
        verdict = self._check_verdict(d)
        chosen = (self.finished.data.get("result") or {}).get("chosen_round") \
            if self.finished is not None else None
        returned = ", the returned design" if chosen == d["round"] else ""
        what = "Shape check" if self.kind != "optimize" else "Check"
        return "\n".join([f"{what} {d['round']}{returned} ({d['voxel']:g} mm): {verdict}"]
                         + self._response_lines(d["shape"]))

    def _validation_title(self) -> str:
        d = self.validation.data
        m = d["mesh"]
        verdict = "meets the limits" if d["feasible"] else "VIOLATES a limit"
        rows = [f"Body-fitted check of the returned shape ({d['size']:g} mm, "
                f"{m['elements']:,} tetrahedra): {verdict}"] + self._response_lines(d["responses"])
        for case, f in d.get("buckling", {}).get("factors", {}).items():
            if f is not None:
                rows.append(f"buckling factor{f' [{case}]' if case else ''} {f:.4g} "
                            f"(>= {d['buckling']['min']:g})")
        rows += [f"buckling{f' [{case}]' if case else ''}: NOT CHECKED"
                 for case in d.get("buckling", {}).get("not_checked", {})]
        if m.get("loose_pieces"):
            rows.append(f"LOOSE: {m['loose_pieces']} piece(s), {m['loose_volume']:.4g} mm^3 "
                        "touch no support (held still)")
        if self.check is not None:
            c = self.check.data
            rows.append(f"shape check {c['round']} ({c['voxel']:g} mm): "
                        + self._check_verdict(c))
        return "\n".join(rows)

    def _update_chart(self):
        x = np.asarray(self.x, float)
        for i, (label, ys) in enumerate(self.series.items()):
            limit = self._curves()[label][1]
            name = f"{label} / initial" if limit is None else f"{label} / limit" if limit else \
                f"1 + {label} / initial"
            y = np.asarray(ys, float)
            if label not in self._lines:
                self._lines[label] = self.chart.line(x, y, color=PALETTE[i % len(PALETTE)],
                                                     width=2.0, label=name)
            else:
                self._lines[label].update(x, y)
        for i, (label, (xs, ys)) in enumerate(self.check_points.items()):
            color = self._lines[label].color if label in self._lines else PALETTE[-1]
            if label not in self._scatters:
                self._scatters[label] = self.chart.scatter(xs, ys, color=color, size=9, style="o",
                                                           label=f"{label}: shape check")
            else:
                self._scatters[label].update(xs, ys)
        for label, (xs, ys) in self.validation_points.items():
            color = self._lines[label].color if label in self._lines else PALETTE[-1]
            key = ("validation", label)
            if key not in self._scatters:
                self._scatters[key] = self.chart.scatter(xs, ys, color=color, size=11, style="d",
                                                         label=f"{label}: body-fitted check")
            else:
                self._scatters[key].update(xs, ys)
        if len(x):
            self.chart.x_range = [0, max(float(x[-1]), 1.0) * 1.03]
            self._limit_line.update(self.chart.x_range, [1, 1])
            ys = np.concatenate([np.asarray(v, float) for v in self.series.values()] +
                                [np.asarray(v[1], float) for v in self.check_points.values()] +
                                [np.asarray(v[1], float) for v in self.validation_points.values()] +
                                [np.ones(1)])
            ys = ys[np.isfinite(ys)]
            self.chart.y_range = [min(max(float(np.min(ys)), -4.0) * 1.05, 0.0),
                                  float(min(np.max(ys), 4.0)) * 1.05]

    def _status(self) -> str:
        s = self.start
        head = f"{s['name']} ({s['kind']}, {s['backend']})"
        error = self.error or self.unknown_field()
        if error:
            return f"{head}: viewer error: {error}"
        if self.finished is None:
            return f"{head}: running"
        f = self.finished.data
        return f"{head}: {f['status']} after {f['seconds']:.0f} s"

    def draw(self) -> None:
        if self.start is None or not ({"analysis", "shape"} & set(self.grids)):
            return
        if self.plotter is None:
            self._build()
        if "model" in self._dirty and self.fields is not None:
            grid = self._model_grid(self.fields)
            density = self.kind == "generate" and grid == "analysis"
            self._mesh("model", self.fields, grid, 0.5 if density else 0.05, self._model_title())
        if "check" in self._dirty and self.validation is not None:   # the final verdict
            self._show("check", self.validation_surface(), self._validation_title())
        elif "check" in self._dirty and self.check is not None:
            self._mesh("check", self.check, self.check.data["grid"], 0.05, self._check_title())
        if "chart" in self._dirty:
            self._update_chart()
        self.chart.title = self._status()
        self._dirty.clear()
        self.plotter.render()


def _fmt(v) -> str:
    return "n/a" if v is None else f"{v:.4g}"


# ---------------------------------------------------------------------------
# Following a run
# ---------------------------------------------------------------------------

def find_run(path, next_run: bool = False, poll: float = 0.25, timeout: float | None = None,
             since: datetime | None = None) -> Path:
    """The run directory to show.  ``path`` is a run directory, or a
    directory of runs: then its newest run, or with ``next_run`` the first
    run whose ``started_at`` is at or after ``since`` (default: now).  Waits
    for one if there is none yet.

    ``next_run`` goes by start time, not by which folders already exist: a
    run launched together with the viewer can create its folder before the
    viewer first looks, and must still count as the next run."""
    path = Path(path)
    if (path / MANIFEST).exists() and not next_run:
        return path
    since = since or datetime.now(timezone.utc)

    def wanted(r):
        if not next_run:
            return True
        started = r.get("started_at")
        return started is not None and datetime.fromisoformat(started) >= since

    t0, said = time.monotonic(), False
    while True:
        runs = [r for r in list_runs(path) if wanted(r)]
        if runs:
            return Path((runs[0] if next_run else runs[-1])["path"])
        if not said:
            print(f"waiting for a run in {path} ...", flush=True)
            said = True
        if timeout is not None and time.monotonic() - t0 > timeout:
            raise TimeoutError(f"no run appeared in {path} within {timeout:g} s")
        time.sleep(poll)


def add_ticker(plotter, callback, interval_ms: int = 100) -> None:
    """Call ``callback(step)`` every ``interval_ms`` while ``plotter`` is shown.

    The interactor is initialized first.  On Windows a VTK timer attaches to
    the window's handle, and one created before the window exists silently
    never fires: the window then stays on its first frame."""
    plotter.iren.initialize()
    plotter.add_timer_event(max_steps=2 ** 31 - 1, duration=interval_ms, callback=callback)


def show_live(view: RunView, events: queue.Queue, title: str = "jig", interval_ms: int = 100,
              on_tick=None) -> None:
    """Show ``view`` in a window, feeding it what arrives in ``events``,
    until the window is closed.  ``on_tick(step)`` runs after each update
    check (tests use it to close the window)."""
    def tick(step):
        if view.drain(events):
            view.draw()
        if on_tick is not None:
            on_tick(step)

    add_ticker(view.plotter, tick, interval_ms)
    view.plotter.show(title=title)


def watch(path, next_run: bool = False, delay: float = 0.0, poll: float = 0.25,
          screenshot=None, timeout: float | None = None,
          since: datetime | None = None, field: str | None = None,
          clim: tuple[float, float] | None = None) -> RunView:
    """Show a run, following it until it finishes, coloured as ``RunView``
    describes for ``field`` and ``clim``.

    With ``screenshot`` nothing is shown on screen: the run is read to its
    end and the final view saved to that file (PNG)."""
    run = find_run(path, next_run, poll, timeout, since)
    reader = RunReader(run)

    if screenshot is not None:
        view = RunView(off_screen=True, field=field, clim=clim)
        for ev in reader.follow(poll=poll, timeout=timeout):
            view.feed(ev)
        if view.unknown_field():
            raise ValueError(view.unknown_field())
        view.draw()
        view.plotter.screenshot(str(screenshot))
        return view

    events: queue.Queue = queue.Queue()

    def pump():
        try:
            for ev in reader.follow(poll=poll, timeout=timeout):
                events.put(ev)
                if delay and ev.type == "evaluation":
                    time.sleep(delay)
        except Exception as e:   # shown in the window; the viewer stays open
            events.put(e)

    threading.Thread(target=pump, daemon=True).start()
    view = RunView(field=field, clim=clim)
    while view.plotter is None:          # the layout depends on run.started and the grid
        ev = events.get()
        if isinstance(ev, Exception):
            raise ev
        view.feed(ev)
        view.draw()

    show_live(view, events, title=f"jig: {view.start['name']} ({run.name})")
    return view


def main(argv=None) -> int:
    launched = datetime.now(timezone.utc)     # before PyVista loads: --next counts from here
    ap = argparse.ArgumentParser(prog="jig-view", description=(
        "Watch a run recorded by jig.Recorder: a run directory, or a directory of runs "
        "(shows the newest)."))
    ap.add_argument("path", help="run directory, or a directory of runs")
    ap.add_argument("--next", action="store_true",
                    help="show the first run to start in PATH after jig-view was launched, "
                         "instead of the newest one (start them in either order)")
    ap.add_argument("--delay", type=float, default=0.0, metavar="S",
                    help="seconds between evaluations, to replay a finished run slowly")
    ap.add_argument("--poll", type=float, default=0.25, metavar="S",
                    help="how often to look for new events")
    ap.add_argument("--screenshot", metavar="FILE",
                    help="save the final view to FILE (PNG) instead of opening a window")
    ap.add_argument("--field", metavar="NAME",
                    help="the field that colours the surfaces, such as von_mises, failure_index, "
                         "temperature or one of your own physics (default: one with a limit)")
    ap.add_argument("--range", type=float, nargs=2, metavar=("LOW", "HIGH"),
                    help="fix the colour scale, with nothing in red (default: up to the field's "
                         "limit, with what is above it in red, or to its largest value)")
    args = ap.parse_args(argv)
    try:
        watch(args.path, next_run=args.next, delay=args.delay, poll=args.poll,
              screenshot=args.screenshot, since=launched, field=args.field,
              clim=tuple(args.range) if args.range else None)
    except (FileNotFoundError, TimeoutError, ValueError) as e:
        print(f"jig-view: {e}", file=sys.stderr)
        return 1
    if args.screenshot:
        print(f"saved {args.screenshot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
