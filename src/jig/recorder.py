"""Run directories: record a run's events to disk, and read them back.

A ``Recorder`` is a listener that writes each run it sees to
``<root>/<run id>/`` (``docs/icd.md`` §7.3)::

    run.json       manifest: schema, run id, kind, status, times
    events.jsonl   one event header (JSON) per line, in sequence order
    arrays.bin     the events' array bytes; headers give offsets into it

``RunReader`` reads a run directory, either finished or while its run is
still writing it (``follow``), so a viewer or a web service can watch a run
that happens in another process::

    rec = jig.Recorder("runs")
    jig.generate(part, on_event=rec)            # in one process
    for ev in jig.RunReader(rec.path).follow():  # in another, at the same time
        ...
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .events import SCHEMA, SCHEMA_VERSION, Event, array_ref, event_from_header, jsonable

MANIFEST, EVENTS, ARRAYS = "run.json", "events.jsonl", "arrays.bin"
_ALIGN = 8


def _write_json_atomic(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


class Recorder:
    """Listener that writes every run it sees to ``<root>/<run id>/``.

    ``fields_every`` keeps the arrays of every n-th ``evaluation`` event
    only (the event itself is always written); other event types always
    keep theirs.  ``float32`` stores ``<f8`` arrays as ``<f4``, which is
    ample for display and halves the size.

    Writes follow the order that makes tailing safe: an event's array bytes
    are written and flushed before its header line, and a header line is
    written whole.  A reader that sees a complete line can read its arrays.
    """

    def __init__(self, root, fields_every: int = 1, float32: bool = True):
        if fields_every < 1:
            raise ValueError("fields_every must be >= 1")
        self.root = Path(root)
        self.fields_every = int(fields_every)
        self.float32 = float32
        self.path: Path | None = None      # directory of the current (or last) run
        self._events = self._arrays = None
        self._manifest: dict = {}
        self._count = 0

    # -- listener --------------------------------------------------------------
    def __call__(self, ev: Event) -> None:
        if ev.type == "run.started":
            self._open(ev)
        if self._events is None or ev.run != self._manifest.get("run"):
            return   # events of a run that started before this recorder was attached
        arrays = ev.arrays
        if ev.type == "evaluation" and ev.data.get("index", 0) % self.fields_every:
            arrays = {}
        refs = {}
        for name, a in arrays.items():
            if self.float32 and a.dtype.str == "<f8":
                a = a.astype("<f4")
            pos = self._arrays.tell()
            self._arrays.write(a.tobytes())
            self._arrays.write(b"\0" * ((-a.nbytes) % _ALIGN))
            refs[name] = array_ref(a, pos)
        if refs:
            self._arrays.flush()
        line = json.dumps(ev.header(refs), allow_nan=False, separators=(",", ":"))
        self._events.write(line + "\n")
        self._events.flush()
        self._count += 1
        if ev.type == "run.finished":
            self._close(ev)

    # -- files -----------------------------------------------------------------
    def _open(self, ev: Event) -> None:
        if self._events is not None:
            self._events.close()
            self._arrays.close()
        self.path = self.root / ev.run
        self.path.mkdir(parents=True, exist_ok=False)
        self._events = open(self.path / EVENTS, "w", encoding="utf-8", newline="\n")
        self._arrays = open(self.path / ARRAYS, "wb")
        self._count = 0
        d = ev.data
        self._manifest = {"schema": SCHEMA, "version": SCHEMA_VERSION, "run": ev.run,
                          "kind": d.get("kind"), "name": d.get("name"), "jig": d.get("jig"),
                          "started_at": d.get("started_at"), "status": "running",
                          "files": {"events": EVENTS, "arrays": ARRAYS}}
        _write_json_atomic(self.path / MANIFEST, self._manifest)

    def _close(self, ev: Event) -> None:
        self._events.close()
        self._arrays.close()
        self._events = self._arrays = None
        self._manifest.update({"status": ev.data["status"], "message": ev.data.get("message"),
                               "seconds": ev.data.get("seconds"), "events": self._count,
                               "finished_at": datetime.now(timezone.utc).isoformat()})
        _write_json_atomic(self.path / MANIFEST, jsonable(self._manifest))


class RunReader:
    """Reads a run directory written by a ``Recorder``."""

    def __init__(self, path):
        self.path = Path(path)
        if not (self.path / MANIFEST).exists():
            raise FileNotFoundError(f"no {MANIFEST} in {self.path}: not a run directory")
        major = str(self.manifest["version"]).split(".")[0]
        if self.manifest.get("schema") != SCHEMA or major != SCHEMA_VERSION.split(".")[0]:
            raise ValueError(f"{self.path} holds {self.manifest.get('schema')} "
                             f"{self.manifest.get('version')}; this reader reads {SCHEMA} "
                             f"{SCHEMA_VERSION.split('.')[0]}.x")

    @property
    def manifest(self) -> dict:
        """The manifest as it is now (``status`` is ``"running"`` until the end)."""
        return json.loads((self.path / MANIFEST).read_text(encoding="utf-8"))

    @property
    def finished(self) -> bool:
        return self.manifest["status"] != "running"

    def events(self, arrays: bool = True) -> list[Event]:
        """Every complete event recorded so far."""
        return list(self._read(arrays, follow=False))

    def follow(self, arrays: bool = True, poll: float = 0.25,
               timeout: float | None = None) -> Iterator[Event]:
        """Yield events as they are recorded, until ``run.finished``.

        Raises ``TimeoutError`` if no new event arrives for ``timeout``
        seconds (a run that died without finishing never writes one)."""
        yield from self._read(arrays, follow=True, poll=poll, timeout=timeout)

    def _read(self, arrays, follow, poll=0.25, timeout=None):
        pos, tail, last = 0, b"", time.monotonic()
        while True:
            with open(self.path / EVENTS, "rb") as fh:
                fh.seek(pos)
                chunk = fh.read()
            pos += len(chunk)
            lines = (tail + chunk).split(b"\n")
            tail = lines.pop()               # an incomplete last line waits for more
            for line in lines:
                if not line.strip():
                    continue
                head = json.loads(line)
                yield self._event(head, arrays)
                last = time.monotonic()
                if head["type"] == "run.finished":
                    return
            if not follow:
                return
            if timeout is not None and time.monotonic() - last > timeout:
                raise TimeoutError(f"no event from {self.path} for {timeout:g} s")
            time.sleep(poll)

    def _event(self, head: dict, arrays: bool) -> Event:
        if not arrays or not head.get("arrays"):
            return event_from_header(head)
        out = {}
        with open(self.path / ARRAYS, "rb") as fh:
            for name, ref in head["arrays"].items():
                fh.seek(ref["offset"])
                buf = fh.read(ref["nbytes"])
                out[name] = np.frombuffer(buf, dtype=np.dtype(ref["dtype"])).reshape(ref["shape"])
        return Event(head["type"], head["run"], head["seq"], head["t"], head["data"], out)


def list_runs(root) -> list[dict]:
    """Manifests of the run directories under ``root``, oldest first, each
    with its ``path``."""
    out = []
    for m in Path(root).glob(f"*/{MANIFEST}"):
        d = json.loads(m.read_text(encoding="utf-8"))
        d["path"] = str(m.parent)
        out.append(d)
    return sorted(out, key=lambda d: d.get("started_at") or "")
