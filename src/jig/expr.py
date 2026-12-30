"""Declarative scalar expressions and design parameters.

Everything in a jig model is a pure data node.  Scalars are ``Expr`` nodes
(``Param``, ``Const`` or arithmetic on them), so a dimension can be written as
``plate_t + 2 * fillet`` and remain both serializable and differentiable.

Unit convention (until a units library is wired in): mm, N, MPa, kg/m^3.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, fields
from typing import Any, ClassVar

import numpy as np

from .errors import ModelError
from .ops import NUMPY_OPS, Ops

# ---------------------------------------------------------------------------
# Node base: registry + JSON round trip
# ---------------------------------------------------------------------------

_REGISTRY: dict[str, type] = {}


_plugins_loaded = False


def load_plugins() -> None:
    """Import every installed plugin once: the modules (or objects) that
    packages list under the entry point group ``jig.plugins``.  Importing
    one defines its nodes, so a study that uses them loads from JSON in any
    process.  ``jig-run`` and ``from_dict`` call this; a script that imports
    its own classes does not need it."""
    global _plugins_loaded
    if _plugins_loaded:
        return
    _plugins_loaded = True
    from importlib.metadata import entry_points
    for ep in entry_points(group="jig.plugins"):
        ep.load()


def node_class(kind: str) -> "type | None":
    """The node class registered as ``kind``, looking in the installed
    plugins if it is not known yet; None if there is none."""
    if kind not in _REGISTRY:
        load_plugins()
    return _REGISTRY.get(kind)


class Node:
    """Base for every declarative node.  Subclasses are dataclasses.

    A node is written to JSON under its ``kind``, by default its class name.
    A package of nodes should prefix its own, so two packages cannot clash::

        class Darcy(jig.Physics, kind="acme.Darcy"): ...
    """

    kind: ClassVar[str] = "Node"

    def __init_subclass__(cls, kind: str | None = None, **kw):
        super().__init_subclass__(**kw)
        cls.kind = kind or cls.__name__
        old = _REGISTRY.get(cls.kind)
        if old is not None and old.__module__.startswith("jig.") and old.__module__ != cls.__module__:
            raise ModelError(f"jig already has a node called {cls.kind!r}; saved studies would read "
                             f"yours in its place.  Rename {cls.__qualname__} or give it a kind: "
                             f"class {cls.__name__}(..., kind=\"mypackage.{cls.__name__}\")")
        _REGISTRY[cls.kind] = cls

    def to_dict(self) -> dict:
        out: dict[str, Any] = {"type": self.kind}
        for f in fields(self):
            out[f.name] = _encode(getattr(self, f.name))
        return out

    def to_json(self, **kw) -> str:
        return json.dumps(self.to_dict(), **kw)

    def save(self, path, indent: int | None = None):
        """Write this node graph as JSON; ``jig.load(path)`` reads it back."""
        from pathlib import Path
        path = Path(path)
        path.write_text(self.to_json(indent=indent))
        return path

    def content_hash(self) -> str:
        """Stable hash of the node graph (useful for caching and provenance)."""
        return hashlib.sha256(self.to_json(sort_keys=True).encode()).hexdigest()[:16]

    def params(self) -> list["Param"]:
        """All Params reachable from this node, de-duplicated by name, in order."""
        seen: dict[str, Param] = {}
        _collect(self, seen)
        return list(seen.values())


def _encode(x):
    if isinstance(x, Node):
        return x.to_dict()
    if isinstance(x, (list, tuple)):
        return [_encode(i) for i in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


def _collect(x, seen):
    if isinstance(x, Param):
        if x.name in seen and seen[x.name] is not x and seen[x.name].to_dict() != x.to_dict():
            raise ModelError(f"Two different Params share the name {x.name!r}")
        seen.setdefault(x.name, x)
        return
    if isinstance(x, Node):
        for f in fields(x):
            _collect(getattr(x, f.name), seen)
    elif isinstance(x, (list, tuple)):
        for i in x:
            _collect(i, seen)


def load(path):
    """Read a node graph (shape, Study, Part, ...) written by ``Node.save``."""
    from pathlib import Path
    return from_dict(json.loads(Path(path).read_text()))


def from_dict(d, _params: dict | None = None):
    """Rebuild a node graph from ``to_dict`` output.  Params with the same name
    become the same object, so shared dimensions stay shared."""
    params = {} if _params is None else _params
    if isinstance(d, list):
        return [from_dict(i, params) for i in d]
    if not isinstance(d, dict) or "type" not in d:
        return d
    cls = node_class(d["type"])
    if cls is None:
        raise ModelError(f"unknown node type {d['type']!r} in the JSON; it may come from another "
                         "version of jig, or define a class this program has not imported")
    skip = {"type", *getattr(cls, "_legacy_fields", ())}
    kwargs = {k: from_dict(v, params) for k, v in d.items() if k not in skip}
    for k, v in getattr(cls, "_absent_in_old_files", {}).items():
        kwargs.setdefault(k, v)
    if cls is Param:
        name = kwargs["name"]
        if name not in params:
            kwargs["bounds"] = tuple(kwargs["bounds"]) if kwargs.get("bounds") else None
            params[name] = Param(**kwargs)
        return params[name]
    for f in fields(cls):  # tuples were serialized as lists
        if isinstance(kwargs.get(f.name), list) and f.name in getattr(cls, "_tuple_fields", ()):
            kwargs[f.name] = tuple(kwargs[f.name])
    try:
        return cls(**kwargs)
    except TypeError as e:   # a field this version does not have, or lacks
        raise ModelError(f"cannot rebuild a {d['type']} from the JSON: {e}") from e


# ---------------------------------------------------------------------------
# Evaluation context
# ---------------------------------------------------------------------------

@dataclass
class EvalContext:
    """Values for every Param plus which ones carry gradients (design variables)."""

    values: dict[str, Any]
    design: list[str] = field(default_factory=list)  # ordered gradient slots
    ops: Ops = NUMPY_OPS                              # array namespace (backend)

    @property
    def P(self) -> int:
        return len(self.design)

    def param(self, p: "Param"):
        v = self.values.get(p.name, p.value)
        slot = self.design.index(p.name) if p.name in self.design else None
        return self.ops.param(v, slot, self.P)


# ---------------------------------------------------------------------------
# Scalar expressions
# ---------------------------------------------------------------------------

class Expr(Node):
    def eval(self, ctx: EvalContext):  # pragma: no cover - abstract
        raise NotImplementedError

    def __add__(self, o): return BinOp("+", self, as_expr(o))
    def __radd__(self, o): return BinOp("+", as_expr(o), self)
    def __sub__(self, o): return BinOp("-", self, as_expr(o))
    def __rsub__(self, o): return BinOp("-", as_expr(o), self)
    def __mul__(self, o): return BinOp("*", self, as_expr(o))
    def __rmul__(self, o): return BinOp("*", as_expr(o), self)
    def __truediv__(self, o): return BinOp("/", self, as_expr(o))
    def __rtruediv__(self, o): return BinOp("/", as_expr(o), self)
    def __neg__(self): return BinOp("*", Const(-1.0), self)


@dataclass(eq=False)
class Param(Expr):
    """A named model parameter.  With ``bounds`` it can become a design variable."""

    name: str
    value: float
    bounds: tuple[float, float] | None = None
    unit: str = "mm"
    description: str = ""

    def __post_init__(self):
        if not np.isfinite([self.value, *(self.bounds or ())]).all():
            raise ModelError(f"Param {self.name!r}: value and bounds must be finite numbers, got "
                             f"{self.value}" + (f" and {tuple(self.bounds)}" if self.bounds else ""))
        if self.bounds is None:
            return
        lo, hi = self.bounds
        if not lo < hi:
            raise ModelError(f"Param {self.name!r}: bounds must be (lo, hi) with lo < hi, "
                             f"not {tuple(self.bounds)}")
        if not lo <= self.value <= hi:
            raise ModelError(f"Param {self.name!r}: value {self.value} lies outside its bounds "
                             f"{tuple(self.bounds)}; the optimizer starts from the value")

    def eval(self, ctx):
        return ctx.param(self)

    def __repr__(self):
        b = f", bounds={self.bounds}" if self.bounds else ""
        return f"Param({self.name}={self.value}{self.unit}{b})"


@dataclass(eq=False)
class Const(Expr):
    value: float

    def eval(self, ctx):
        return ctx.ops.const(self.value)


@dataclass(eq=False)
class BinOp(Expr):
    op: str
    a: Expr
    b: Expr

    def eval(self, ctx):
        a, b = self.a.eval(ctx), self.b.eval(ctx)
        if self.op == "+":
            return a + b
        if self.op == "-":
            return a - b
        if self.op == "*":
            return a * b
        if self.op == "/":
            return a / b
        raise ModelError(f"unknown op {self.op!r}")


@dataclass(eq=False)
class Sqrt(Expr):
    """Square root of a positive expression; write ``jig.expr.sqrt(x)``."""

    a: Expr

    def eval(self, ctx):
        return ctx.ops.sqrt(self.a.eval(ctx))


def sqrt(x) -> Expr:
    return Sqrt(as_expr(x))


def as_expr(x) -> Expr:
    return x if isinstance(x, Expr) else Const(float(x))


def evaluate(x, ctx: EvalContext):
    return as_expr(x).eval(ctx)


def value_of(x, values: dict[str, float] | None = None) -> float:
    """Plain float value of an Expr/number (no gradients)."""
    ctx = EvalContext(values or {})
    return float(evaluate(x, ctx).v)
