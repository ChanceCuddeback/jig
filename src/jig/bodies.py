"""A second body that gives too: what the part is clamped to, clipped on or
pressed against, when that is not rigid (theory manual §3.11).

    bar = jig.Body("bar", G.box_between((0, 0, -4), (40, 12, 0)), jig.materials.PLA_FFF,
                   supports=[jig.Fixed(bar_end)])
    study = jig.Study(..., contacts=[jig.Contact("joint", against=bar, friction=0.3)],
                      monitor=[bar.response(jig.MaxFailureIndex())])

Its shape is given, not designed.  Everything on it is its own: material,
supports, loads.  Nothing ties it to the part but the contacts that name it."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from .errors import ModelError
from .expr import Node
from .geometry import Shape
from .responses import Response


@dataclass(eq=False)
class Body(Node):
    """An elastic body beside the part, of a given ``shape`` and ``material``.

    * ``supports``, ``loads``: on this body; their regions select nodes of it
      alone.  A load's ``case`` is one of the study's.
    * ``lo``, ``hi``: a box that holds it, as a ``Domain``'s; default the
      study's.  It may reach past the domain of the part.

    A body needs no support of its own if contact holds it."""

    name: str
    shape: Shape
    material: Node
    supports: list = field(default_factory=list)
    loads: list = field(default_factory=list)
    lo: tuple | None = None
    hi: tuple | None = None

    def __post_init__(self):
        if not self.name:
            raise ModelError("a Body needs a name")
        for f in ("lo", "hi"):
            if getattr(self, f) is not None:
                setattr(self, f, tuple(float(v) for v in getattr(self, f)))

    def response(self, response: Response) -> "BodyResponse":
        """``response`` read off this body instead of the part, labelled
        ``name.label``: ``bar.response(jig.MaxVonMises()) <= 20``."""
        return BodyResponse(self.name, response)

    def volume(self, domain) -> float:
        """Its volume (mm^3), sampled at the voxel size of ``domain``, whose
        box it takes if it has none."""
        lo, hi = np.array(self.lo or domain.lo), np.array(self.hi or domain.hi)
        n = np.maximum(np.ceil((hi - lo) / domain.voxel), 1).astype(int)
        x = [a + (np.arange(k) + 0.5) * (b - a) / k for a, b, k in zip(lo, hi, n)]
        at = np.stack(np.meshgrid(*x, indexing="ij"), -1).reshape(-1, 3)
        return float(np.mean(self.shape.evaluate(at) <= 0) * np.prod(hi - lo))

    def study(self, study, domain=None):
        """This body alone, as a ``Study`` under the settings of ``study``."""
        from .study import Domain, Study
        from .responses import Mass, Minimize
        d = study.domain
        domain = domain or Domain(self.lo or d.lo, self.hi or d.hi, d.voxel, d.symmetry)
        return Study(self.shape, self.material, domain, self.supports, self.loads, Minimize(Mass()),
                     settings=study.settings, name=self.name,
                     monitor=[r.response for r in study.responses()
                              if isinstance(r, BodyResponse) and r.body == self.name])


@dataclass(eq=False)
class BodyResponse(Response):
    """``response`` of the study's ``Body`` called ``body`` (``Body.response``)."""

    body: str = ""
    response: Response = None

    def __post_init__(self):
        if isinstance(self.response, BodyResponse) or getattr(self.response, "contact", None) is not None:
            raise ModelError(f"Body {self.body!r}: read {self.response.label!r} off the study itself")

    @property
    def label(self) -> str:
        return f"{self.body}.{self.response.label}"

    @property
    def unit(self) -> str:
        return self.response.unit

    @property
    def case(self) -> str:
        return getattr(self.response, "case", "")

    @property
    def one_case(self) -> bool:
        return self.response.one_case

    @property
    def aggregate(self) -> bool:
        return self.response.aggregate

    def aggregate_base(self, study) -> float:
        return self.response.aggregate_base(study)

    reads: ClassVar[tuple] = ("displacement",)
