"""Fasteners: the head, washer and tool a bolt hole has to make room for.

A ``Fastener`` is a declaration (serializable, hashable), like everything
else in a ``Part``.  ``BoltHole`` reads four things from it:

* ``clearance``          the bore diameter (ISO 273, medium series);
* ``bearing_diameter``   what presses on the seat: the head or the washer;
* ``head_height``        how far the head (and washer) stand above the seat,
                         or, for a countersunk head, how deep it sinks;
* ``access_diameter``    the clear path along the axis for the head going in
                         and the tool turning it.

Head types and the standards their dimensions come from:

==============  ===============  ==========================================
``head``        standard         seat
==============  ===============  ==========================================
``"socket"``    ISO 4762         flat; hex key, fits inside the head
``"button"``    ISO 7380-1       flat; hex key, fits inside the head
``"countersunk"`` ISO 10642      90 degree cone, head flush with the seat
``"hex"``       ISO 4017         flat; a socket over the head
==============  ===============  ==========================================

Washers are ISO 7089 (normal series).  Head and washer dimensions are the
standards' maxima; for the countersunk head, the theoretical head diameter,
which is what a countersink is cut to.

The socket outside diameters in ``SOCKET_OD`` are not from a standard: they
are a little over what common 1/4" and 3/8" drive sockets measure.  Give
``tool_diameter`` for the tool you will actually use.
"""

from __future__ import annotations

from dataclasses import dataclass

from .errors import ModelError
from .expr import Node

SIZES = ("M3", "M4", "M5", "M6", "M8", "M10", "M12")

# ISO 273 medium clearance hole.
CLEARANCE = {"M3": 3.4, "M4": 4.5, "M5": 5.5, "M6": 6.6, "M8": 9.0, "M10": 11.0, "M12": 13.5}

# (head diameter, head height), mm.  Hex heads: (width across corners e, k).
HEADS = {
    "socket": {"M3": (5.5, 3.0), "M4": (7.0, 4.0), "M5": (8.5, 5.0), "M6": (10.0, 6.0),
               "M8": (13.0, 8.0), "M10": (16.0, 10.0), "M12": (18.0, 12.0)},
    "button": {"M3": (5.7, 1.65), "M4": (7.6, 2.2), "M5": (9.5, 2.75), "M6": (10.5, 3.3),
               "M8": (14.0, 4.4), "M10": (17.5, 5.5), "M12": (21.0, 6.6)},
    "countersunk": {"M3": (6.72, 1.86), "M4": (8.96, 2.48), "M5": (11.2, 3.1), "M6": (13.44, 3.72),
                    "M8": (17.92, 4.96), "M10": (22.4, 6.2), "M12": (26.88, 7.44)},
    "hex": {"M3": (6.01, 2.0), "M4": (7.66, 2.8), "M5": (8.79, 3.5), "M6": (11.05, 4.0),
            "M8": (14.38, 5.3), "M10": (17.77, 6.4), "M12": (20.03, 7.5)},
}

# ISO 7089 washer: (outside diameter, thickness), mm.
WASHER = {"M3": (7.0, 0.5), "M4": (9.0, 0.8), "M5": (10.0, 1.0), "M6": (12.0, 1.6),
          "M8": (16.0, 1.6), "M10": (20.0, 2.0), "M12": (24.0, 2.5)}

# Drive socket outside diameter for a hex head, mm (estimates; see above).
SOCKET_OD = {"M3": 11.0, "M4": 12.0, "M5": 13.0, "M6": 16.0, "M8": 19.0, "M10": 23.0, "M12": 25.0}

ACCESS_MARGIN = 2.0   # diametral clearance round the head and tool path, mm


@dataclass(eq=False)
class Fastener(Node):
    """A bolt or screw: its size, head type, washer and tool.

    ``diameter`` overrides the clearance hole; with it, a size outside the
    tables is allowed for a ``"socket"`` head, whose head is then taken as
    1.6 times the clearance.  ``tool_diameter`` (mm, 0: the head type's
    default) is the tool's outside diameter; ``tool_length`` (mm, 0: no
    limit) how far past the head it needs a clear path.  A finite
    ``tool_length`` lets material close over the hole beyond it, as long as
    the tool still reaches (a short hex key, a stubby driver)."""

    size: str = "M6"
    head: str = "socket"
    washer: bool = False
    diameter: float = 0.0
    tool_diameter: float = 0.0
    tool_length: float = 0.0

    def __post_init__(self):
        if self.head not in HEADS:
            raise ModelError(f"unknown head {self.head!r}; use one of {', '.join(HEADS)}")
        known = self.size in CLEARANCE
        if not known and not (self.diameter and self.head == "socket"):
            raise ModelError(f"unknown bolt size {self.size!r}; use one of {', '.join(SIZES)}, "
                             "or give diameter= for a socket head")
        if self.washer and self.head == "countersunk":
            raise ModelError("a countersunk head takes no flat washer")
        if self.washer and not known:
            raise ModelError(f"no washer size for {self.size!r}")
        for f in ("diameter", "tool_diameter", "tool_length"):
            if getattr(self, f) < 0:
                raise ModelError(f"Fastener {f} must not be negative, got {getattr(self, f)}")

    @property
    def clearance(self) -> float:
        return self.diameter or CLEARANCE[self.size]

    @property
    def head_diameter(self) -> float:
        if self.size not in HEADS[self.head]:
            return 1.6 * self.clearance
        return HEADS[self.head][self.size][0]

    @property
    def countersunk(self) -> bool:
        return self.head == "countersunk"

    @property
    def head_height(self) -> float:
        """Head plus washer above a flat seat; for a countersunk head, the
        head's depth below the seat."""
        k = HEADS[self.head][self.size][1] if self.size in HEADS[self.head] else 0.6 * self.clearance
        return k + (WASHER[self.size][1] if self.washer else 0.0)

    @property
    def bearing_diameter(self) -> float:
        """Outside diameter of what presses on the seat."""
        return WASHER[self.size][0] if self.washer else self.head_diameter

    @property
    def tool(self) -> float:
        if self.tool_diameter:
            return self.tool_diameter
        return SOCKET_OD[self.size] if self.head == "hex" else 0.0   # hex keys fit inside the head

    @property
    def access_diameter(self) -> float:
        """The clear path along the axis: the head and washer going in, and
        the tool turning the head."""
        return max(self.bearing_diameter, self.head_diameter, self.tool) + ACCESS_MARGIN

    @property
    def countersink_depth(self) -> float:
        """Depth of a 90 degree countersink from the seat to the bore."""
        return (self.head_diameter - self.clearance) / 2 if self.countersunk else 0.0
