"""Run events: what ``optimize`` and ``generate`` report while they run.

This module is the reference implementation of the run-event interface
specified in ``docs/icd.md``.  The drivers emit a stream of ``Event``
records; anything that watches a run (the console, a ``Recorder`` writing a
run directory, a viewer, a web service) is a *listener*: a callable that
takes one ``Event``::

    def show(event):
        if event.type == "evaluation":
            print(event.data["index"], event.data["responses"])

    jig.generate(part, on_event=[show, jig.Recorder("runs")])

Events are plain data: a type, an envelope (run id, sequence number, time)
and a JSON-compatible ``data`` dict, plus optional NumPy ``arrays`` (per-
element fields on a declared grid).  ``encode``/``decode`` turn an event into
one self-contained binary message and back, for sockets and queues; the
``Recorder`` writes the same headers to a JSON-lines file.

Listeners run synchronously on the optimizer's thread.  Raise ``CancelRun``
from a listener to stop the run; any other exception from a listener fails
the run.
"""

from __future__ import annotations

import json
import math
import struct
import sys
import time
import uuid
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TextIO

import numpy as np

SCHEMA = "jig.events"
SCHEMA_VERSION = "1.17"

#: Every event type of schema 1.x.  Consumers must ignore types they do not know.
EVENT_TYPES = ("run.started", "grid", "round.started", "evaluation", "check", "validation",
               "note", "run.finished")

#: Terminal states of a run (``run.finished`` ``data["status"]``).
STATUSES = ("converged", "stopped", "failed", "cancelled")

#: Array dtypes allowed on the wire (NumPy ``dtype.str``, little-endian).
WIRE_DTYPES = ("<f4", "<f8", "<i4", "<i8", "<u4", "|u1")

FRAME_MAGIC = b"JIG1"   # binary message format, version 1
_ALIGN = 8

Listener = Callable[["Event"], None]


class CancelRun(Exception):
    """Raise from a listener to stop the run.

    The driver emits ``run.finished`` with status ``"cancelled"`` and then
    re-raises this exception to its caller."""


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Event:
    """One record of a run.  See ``docs/icd.md`` §4 for every type's fields.

    ``arrays`` hold read-only copies in a wire dtype; listeners may keep
    them.  ``data`` must not be modified."""

    type: str
    run: str
    seq: int
    t: float
    data: dict
    arrays: Mapping[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "arrays", {k: wire_array(v) for k, v in self.arrays.items()})

    def header(self, refs: dict | None = None) -> dict:
        """The JSON part of the event; ``refs`` describes where each array's
        bytes are (``array_ref``)."""
        return {"type": self.type, "run": self.run, "seq": self.seq, "t": self.t,
                "data": self.data, "arrays": refs or {}}


def wire_array(a) -> np.ndarray:
    """A read-only, C-contiguous, little-endian copy of ``a`` in a wire dtype.
    Booleans become ``|u1``; other kinds keep their width."""
    a = np.asarray(a)
    if a.dtype == bool:
        a = a.astype(np.uint8)
    dt = a.dtype.newbyteorder("<") if a.dtype.byteorder == ">" else a.dtype
    if dt.str not in WIRE_DTYPES:
        raise TypeError(f"array dtype {a.dtype} is not a wire dtype {WIRE_DTYPES}")
    out = np.array(a, dtype=dt, order="C", copy=True)
    out.setflags(write=False)
    return out


def array_ref(a: np.ndarray, offset: int) -> dict:
    return {"dtype": a.dtype.str, "shape": list(a.shape), "offset": int(offset),
            "nbytes": int(a.nbytes)}


def array_from(buf, ref: dict) -> np.ndarray:
    """The array that ``ref`` points to inside ``buf`` (bytes or memoryview)."""
    count = int(np.prod(ref["shape"], dtype=np.int64))
    a = np.frombuffer(buf, dtype=np.dtype(ref["dtype"]), count=count, offset=ref["offset"])
    return a.reshape(ref["shape"])


def jsonable(x):
    """``x`` as plain JSON values: NumPy scalars and arrays to Python, tuples
    to lists, and non-finite floats to ``None`` (JSON has no NaN)."""
    if isinstance(x, Mapping):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return x if math.isfinite(x) else None
    if x is None or isinstance(x, str):
        return x
    raise TypeError(f"{type(x).__name__} is not JSON data")


def _pad(n: int) -> int:
    return (-n) % _ALIGN


def encode(event: Event) -> bytes:
    """One self-contained binary message (``docs/icd.md`` §7.2)::

        "JIG1" | u32 header length | header JSON (UTF-8) | pad to 8 | arrays

    Array offsets in the header count from the start of the array section;
    each array starts on an 8-byte boundary."""
    refs, chunks, pos = {}, [], 0
    for name, a in event.arrays.items():
        refs[name] = array_ref(a, pos)
        chunks += [a.tobytes(), b"\0" * _pad(a.nbytes)]
        pos += a.nbytes + _pad(a.nbytes)
    head = json.dumps(event.header(refs), allow_nan=False, separators=(",", ":")).encode()
    lead = FRAME_MAGIC + struct.pack("<I", len(head)) + head
    return b"".join([lead, b"\0" * _pad(len(lead)), *chunks])


def decode(message: bytes) -> Event:
    """Inverse of ``encode``.  Arrays are read-only copies."""
    if message[:4] != FRAME_MAGIC:
        raise ValueError("not a jig event message")
    (n,) = struct.unpack_from("<I", message, 4)
    head = json.loads(message[8:8 + n])
    start = 8 + n + _pad(8 + n)
    body = memoryview(message)[start:]
    return event_from_header(head, body)


def event_from_header(head: dict, buf=None) -> Event:
    arrays = {k: array_from(buf, ref) for k, ref in head.get("arrays", {}).items()} if buf is not None else {}
    return Event(head["type"], head["run"], head["seq"], head["t"], head["data"], arrays)


# ---------------------------------------------------------------------------
# Grids
# ---------------------------------------------------------------------------

def grid_data(grid_id: str, grid, role: str, mirror: str | None) -> dict:
    """``grid`` event data for a ``VoxelGrid`` (``docs/icd.md`` §5)."""
    return {"id": grid_id, "role": role, "shape": [int(n) for n in grid.shape],
            "origin": [float(v) for v in grid.origin], "h": float(grid.h), "mirror": mirror}


def element_centers(grid: Mapping) -> np.ndarray:
    """Element centres (mm) of a ``grid`` event's data, in element order
    e = i + nx (j + ny k)."""
    nx, ny, nz = grid["shape"]
    e = np.arange(nx * ny * nz)
    ijk = np.stack([e % nx, (e // nx) % ny, e // (nx * ny)], 1)
    return np.asarray(grid["origin"]) + grid["h"] * (ijk + 0.5)


def as_volume(grid: Mapping, values: np.ndarray) -> np.ndarray:
    """Per-element values of a field as a (nx, ny, nz) array."""
    return np.asarray(values).reshape(grid["shape"], order="F")


# ---------------------------------------------------------------------------
# Emitting
# ---------------------------------------------------------------------------

def listeners_from(on_event, verbose: bool) -> list:
    if on_event is None:
        out = []
    elif callable(on_event):
        out = [on_event]
    elif isinstance(on_event, Iterable):
        out = list(on_event)
        if not all(callable(f) for f in out):
            raise TypeError("on_event must be a callable or an iterable of callables")
    else:
        raise TypeError("on_event must be a callable or an iterable of callables")
    return ([ConsoleListener()] if verbose else []) + out


class Emitter:
    """Numbers events and hands them to listeners.  Used by the drivers.

    With no listeners, ``emit`` returns at once, so a silent run pays nothing
    for building arrays only if the caller checks ``active`` first."""

    def __init__(self, listeners: list, run_id: str | None = None):
        self.run = run_id or uuid.uuid4().hex
        self.listeners = listeners
        self.seq = 0
        self.t0 = time.perf_counter()
        self.grids: set = set()
        self.started = self.finished = False

    @property
    def active(self) -> bool:
        return bool(self.listeners)

    def emit(self, type: str, data: dict, arrays: Mapping | None = None,
             best_effort: bool = False) -> None:
        if not self.listeners:
            return
        ev = Event(type, self.run, self.seq, time.perf_counter() - self.t0, jsonable(data),
                   arrays or {})
        self.seq += 1
        for f in self.listeners:
            if best_effort:
                try:
                    f(ev)
                except Exception:   # the run is already failing; report what can be reported
                    pass
            else:
                f(ev)

    def grid(self, grid_id: str, grid, role: str, mirror: str | None, arrays=None) -> str:
        """Declare a grid once; return its id."""
        if grid_id not in self.grids:
            self.grids.add(grid_id)
            self.emit("grid", grid_data(grid_id, grid, role, mirror), arrays)
        return grid_id

    def start(self, kind: str, data: dict) -> None:
        from . import __version__
        self.started = True
        self.emit("run.started", {"schema": SCHEMA, "version": SCHEMA_VERSION, "kind": kind,
                                  "jig": __version__,
                                  "started_at": datetime.now(timezone.utc).isoformat(),
                                  **data})

    def finish(self, status: str, message: str, data: dict | None = None,
               arrays: Mapping | None = None, best_effort: bool = False) -> None:
        if self.finished:
            return
        self.finished = True
        self.emit("run.finished", {"status": status, "message": message,
                                   "seconds": time.perf_counter() - self.t0, **(data or {})},
                  arrays, best_effort=best_effort)

    def fail(self, exc: BaseException) -> None:
        """Report an exception that is ending the run; the caller re-raises it.
        Before ``run.started`` there is no run to end, so nothing is sent."""
        if not self.started:
            return
        if isinstance(exc, (CancelRun, KeyboardInterrupt)):
            self.finish("cancelled", str(exc) or type(exc).__name__, best_effort=True)
        else:
            self.finish("failed", f"{type(exc).__name__}: {exc}", best_effort=True)


def fields_of(ev) -> dict:
    """The per-element fields of an ``Evaluation`` that events carry."""
    return dict(ev.fields)


def response_catalog(study, internal=()) -> list:
    """``run.started``'s ``responses``.  ``field`` is left out for a response
    that reads only part of the part (``within``): its limit does not hold for
    the rest of the field."""
    return [{"label": r.label, "kind": r.kind, "unit": r.unit,
             "internal": r.label in internal,
             **({"field": r.peak_of} if r.peak_of and getattr(r, "within", None) is None else {})}
            for r in study.responses()]


def constraint_data(constraints) -> list:
    return [{"label": c.response.label, "sense": c.sense, "limit": c.limit,
             "unit": c.response.unit} for c in constraints]


# ---------------------------------------------------------------------------
# Console
# ---------------------------------------------------------------------------

class ConsoleListener:
    """Prints a run's progress, one line per evaluation.  ``verbose=True``
    on ``optimize`` and ``generate`` adds one."""

    def __init__(self, stream: TextIO | None = None):
        self.stream = stream
        self.start: dict = {}

    def _print(self, text: str):
        print(text, file=self.stream or sys.stdout, flush=True)

    def __call__(self, ev: Event) -> None:
        d = ev.data
        if ev.type == "run.started":
            self.start = d
            return
        kind = self.start.get("kind")
        obj = self.start.get("objective", {}).get("label")
        cons = self.start.get("constraints", [])
        if ev.type == "round.started":
            if d.get("body_fitted"):
                self._print("body-fitted check of that shape: " + ", ".join(
                    f"{c['label']} {_g(d['body_fitted'].get(c['label']), '.4g')} (limit {c['limit']:g})"
                    for c in cons if c["label"] in d["retargeted"]))
            if d.get("retargeted"):
                tg = d["targets"]
                what = ("the shape stage" if d.get("stage") == "shape" else
                        "the density model" if kind == "generate" else "the optimization grid")
                self._print(f"  new targets for {what}: " + ", ".join(
                    f"{lab} {tg[lab]:.4g}" for lab in d["retargeted"]))
            if kind == "optimize":   # rounds counts one pass; corrections add passes
                k, n = d["round"], d["rounds"]
                self._print(f"round {k + 1}/{n}" if k < n else
                            f"round {k % n + 1}/{n} after check {k // n - 1}")
        elif ev.type == "evaluation":
            r = d["responses"]
            line = "  ".join(f"{c['label']}={_g(r.get(c['label']), '.4g')}" for c in cons)
            if kind == "optimize":
                self._print(f"  eval {d['index'] + 1:3d}  {obj}={_g(r.get(obj), '.5g')}  {line}")
            elif d.get("stage") == "shape":
                self._print(f"  it {d['index']:3d}  shape     {obj}={_g(r.get(obj), '.5g')}  {line}  "
                            f"change {d['change']:.3f} mm")
            else:
                self._print(f"  it {d['index']:3d}  beta {d['beta']:4.0f}  "
                            f"{obj}={_g(r.get(obj), '.5g')}  {line}  change {d['change']:.3f}")
        elif ev.type == "check":
            s = d["shape"]   # the design on the check grid, for both drivers
            e = d.get("error", {})
            desc = ", ".join(f"{c['label']} {_g(s.get(c['label']), '.4g')}"
                             + (f" +- {_g(e[c['label']], '.2g')}" if c["label"] in e else "")
                             + f" (limit {c['limit']:g})" for c in cons)
            self._print(f"check {d['round']} {'on the shape ' if kind != 'optimize' else ''}"
                        f"at {d['voxel']:g} mm: {desc}")
            for w in d.get("warnings", []):
                self._print(f"  outside its range: {w}")
        elif ev.type == "validation":
            s, m = d["responses"], d["mesh"]
            desc = ", ".join(f"{c['label']} {_g(s.get(c['label']), '.4g')} (limit {c['limit']:g})"
                             for c in cons)
            self._print(f"body-fitted check at {d['size']:g} mm ({m['elements']} tetrahedra, "
                        f"{_g(d['seconds'], '.0f')} s): {desc}")
            for case, f in d.get("buckling", {}).get("factors", {}).items():
                if f is not None:
                    self._print(f"  buckling factor {f:.4g}{f' in {case}' if case else ''} "
                                f"(limit {d['buckling']['min']:g})")
        elif ev.type == "note":
            self._print(d["text"])


def _g(v, spec):
    return "nan" if v is None else format(v, spec)


__all__ = ["SCHEMA", "SCHEMA_VERSION", "EVENT_TYPES", "STATUSES", "WIRE_DTYPES", "Event",
           "Listener", "CancelRun", "ConsoleListener", "Emitter", "encode", "decode",
           "element_centers", "as_volume", "wire_array", "jsonable"]
