"""Checks of a bolted joint in plastic (theory manual §9.1).

``bolt.checks(material)`` or, for bolts that share a face,
``jig.Joint(bolts).checks(material)`` returns the constraints to add to a
study or part:

==================  ====================================================
``bearing``         the head or washer crushes the plastic under it
``bolt_stress``     the bolt stretches past its proof stress
``clamp_left``      a face lifts off the wall
``preload_needed``  the joint slips along the wall
==================  ====================================================

The bolt is fullest when just tightened and loosest after the plastic has
crept, so the first two are judged at the whole preload, the last two at
``preload_left`` of it.  ``safety`` is a factor on the load for the last
two and on the strength for the first two.

The responses are functions of the joint's reactions (theory manual (7.5)):
the backends compute the reactions and their derivatives, ``combine`` the
rest."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from .errors import ModelError
from .expr import Node
from .fasteners import PROOF_STRESS, WASHER, Fastener
from .responses import ReactionForce, ReactionMoment, Region, Response, _case_label

#: Assumed, not measured for your surfaces.  It is below what tests of
#: plastic on dry steel read: static 0.47 to 0.62 for printed PLA at up to
#: 0.1 MPa (Kujawa 2025), about 0.30 for PA6 at 10 MPa (Lubricants 7(2), 17,
#: 2019).  Nothing was looked up for painted, oiled or greased walls.
FRICTION = 0.2
#: Tome (2000): screws in unfilled PA6 kept about half their preload after
#: 100 h at 20 degC and 50% humidity, about a quarter at 80 degC.  Taken for
#: every material; see ``Joint``.
PRELOAD_LEFT = 0.5


# -- strengths ----------------------------------------------------------------------------

def crushing_strength(material, axis: str) -> float:
    """The stress (MPa) ``material`` takes in compression along grid axis
    ``axis``: its compressive strength there, or without one the tensile,
    as its failure index has it."""
    push = np.zeros(6)
    push["xyz".index(axis)] = -1.0
    return 1.0 / float(material.strength_measure().value(push))


def _spread(f: Fastener) -> str:
    """How to lower the pressure under ``f``'s head, as advice."""
    if f.washer or f.size not in WASHER:
        return "use a larger bolt or washer"
    wide = Fastener(f.size, head=f.head, washer=True, diameter=f.diameter).bearing_area
    return (f"put a washer under the head (Fastener({f.size!r}, washer=True)), which presses on "
            f"{wide:.0f} mm^2 instead of {f.bearing_area:.0f}")


def refuse_crushing(bolt, material, safety: float = 1.0) -> None:
    """Raise ``ModelError`` if ``bolt``'s preload alone presses its head into
    ``material`` harder than the material takes, over ``safety``.  No shape
    of the part can mend that, so it is said before anything is analysed."""
    f, axis = bolt.fastener, bolt.axis[1]
    load = max(bolt.preload.values(), default=0.0) if isinstance(bolt.preload, dict) else bolt.preload
    if load <= 0:
        return
    strength, area = crushing_strength(material, axis), f.bearing_area
    if load / area <= strength / safety:
        return
    what, why = f"{strength:.1f} MPa", "it would crush"
    if load / area <= strength:
        what, why = f"{what} / safety {safety:g}", "no shape of the part passes that"
    raise ModelError(
        f"BoltHole {bolt.name!r}: its preload of {load:g} N presses the {'washer' if f.washer else 'head'} "
        f"into the part at {load / area:.3g} MPa, and {material.name} takes {what} in compression along "
        f"{axis}: {why}.  Tighten to at most {math.floor(strength / safety * area)} N, or {_spread(f)}")


# -- friction ---------------------------------------------------------------------------------

def ring_speed(a, b):
    """The mean speed of the points of a circle that moves at speed ``a``
    while it turns with rim speed ``b`` (arrays, >= 0), and its derivatives
    with respect to both: (2 / pi) (a + b) E(m), m = 4 a b / (a + b)^2, with
    E the complete elliptic integral of the second kind."""
    from scipy.special import ellipe, ellipkm1
    s = a + b
    safe = np.where(s > 0, s, 1.0)
    m1 = ((a - b) / safe) ** 2                       # 1 - m, without cancellation
    E = ellipe(1.0 - m1)
    with np.errstate(invalid="ignore", divide="ignore"):
        # (E - K) (b - a): zero at a = b, where K is infinite but only as a logarithm.
        gap = np.where(m1 > 0, (E - ellipkm1(np.where(m1 > 0, m1, 1.0))) * (b - a), 0.0)
        da = np.where(a > 1e-9 * safe, E + gap / (2.0 * a), 0.0)
        db = np.where(b > 1e-9 * safe, E - gap / (2.0 * b), 0.0)
    c = 2.0 / math.pi
    return c * s * E, c * da, c * db


def least_preload(V, M, U, at, ring, share, friction: float):
    """The least preload (N) with which bolted faces neither lift nor slip,
    and its derivatives: ``(value, dV, dM, dU)``.

    Face i at ``at[i]`` (n, 2) carries the shear ``V[i]`` (n, 2) and the
    moment ``M[i]`` about its own centre, and the load takes ``U[i]`` off
    its clamp force.  Its preload is ``share[i]`` times the value.  Friction
    acts at the edge of its bore, radius ``ring[i]``.

    The faces stay shut at t0 = max U / share.  From there on the joint
    slips if, for some rigid motion w of the part along the wall, the load
    does more work than friction can take up (theory manual (9.1c)):

        T(w) = (load . w + friction sum U_i q_i(w)) / (friction sum share_i q_i(w)) > t,

    with q_i the ring's mean speed.  The value is the largest of t0 and
    every T(w).  Above t0 the motions with T > t form a convex cone, so a
    climb from the best of a sweep finds the largest."""
    worst = int(np.argmax(U / share))
    t0 = float(U[worst] / share[worst])
    shut = t0, np.zeros_like(V), np.zeros_like(M), np.eye(len(U))[worst] / share[worst]
    r = at - at.mean(0)
    length = math.sqrt(np.mean((r ** 2).sum(1) + ring ** 2))
    lever = r / length                               # a unit turn moves the points at `length`
    load = np.array([V[:, 0].sum(), V[:, 1].sum(),
                     (M + r[:, 0] * V[:, 1] - r[:, 1] * V[:, 0]).sum() / length])
    if not np.any(load):
        return shut

    def speeds(w):
        vx = w[..., :1] - w[..., 2:] * lever[:, 1]
        vy = w[..., 1:2] + w[..., 2:] * lever[:, 0]
        a = np.hypot(vx, vy)
        return (vx, vy, a) + ring_speed(a, np.abs(w[..., 2:]) * ring / length)

    def T(w):
        q = speeds(w)[3]
        return (w @ load + friction * q @ U) / (friction * q @ share)

    size = np.linalg.norm(load) / friction + np.abs(U).max()

    def down(w):                                     # -T / size and its gradient, for the minimizer
        vx, vy, a, q, dqa, dqb = speeds(w)
        below = friction * q @ share
        t = (w @ load + friction * q @ U) / below
        safe = np.where(a > 0, a, 1.0)
        ux, uy = vx / safe, vy / safe
        dq = np.stack([dqa * ux, dqa * uy,
                       dqa * (uy * lever[:, 0] - ux * lever[:, 1]) + dqb * ring / length * np.sign(w[2])])
        return -t / size, -(load + friction * dq @ (U - t * share)) / below / size

    from scipy.optimize import minimize
    k = np.arange(400) + 0.5                         # directions spread evenly over the sphere
    z, turn = 1 - k / 200, math.pi * (1 + math.sqrt(5)) * k
    w = np.column_stack([np.sqrt(1 - z ** 2) * np.cos(turn), np.sqrt(1 - z ** 2) * np.sin(turn), z])
    w = np.vstack([w, load / np.linalg.norm(load)])
    w = w[np.argmax(T(w))]
    for _ in range(3):                               # restarts shake off a line search's rounding
        w = minimize(down, w, jac=True, method="BFGS", options={"gtol": 1e-12, "maxiter": 200}).x
        w = w / np.linalg.norm(w)
    value = float(T(w))
    if value <= t0:
        return shut
    # At the largest T the motion's own change adds nothing (envelope theorem).
    q = speeds(w)[3]
    dF = w / (friction * q @ share)                  # with respect to `load`
    dMi = dF[2] / length
    dV = np.column_stack([dF[0] - dMi * r[:, 1], dF[1] + dMi * r[:, 0]])
    return value, dV, np.full(len(M), dMi), q / (q @ share)


# -- responses ----------------------------------------------------------------------------------

def _in_plane(axis: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The outward normal n of a face and two unit vectors along it, with
    e1 x e2 = n."""
    n = np.zeros(3)
    k = "xyz".index(axis[1])
    n[k] = 1.0 if axis[0] == "+" else -1.0
    e1 = np.roll(np.eye(3)[k], 1)
    return n, e1, np.cross(n, e1)


class JointResponse(Response):
    """Base: a function of reactions.  ``reactions`` lists them and
    ``combine`` returns the value and its derivative with respect to each."""

    reads: ClassVar[tuple] = ("displacement",)
    one_case: ClassVar[bool] = True

    def reactions(self) -> list:
        raise NotImplementedError

    def combine(self, R: np.ndarray) -> tuple[float, np.ndarray]:
        raise NotImplementedError

    def check_body_fitted(self, mm) -> float:
        from .body_fitted import _reaction
        return self.combine(np.array([_reaction(r, mm) for r in self.reactions()]))[0]


@dataclass(eq=False)
class MountShare(JointResponse):
    """The force a mount takes, over the force it would take if all the
    part's mounts were equally stiff (``mount_forces``): about 1 for one that
    pulls its weight, 0 for one that nothing reaches.  With several load cases
    it is that of the case that uses the mount most, by a smooth maximum that
    never reads high.  ``generate`` keeps it above ``Part.mount_share``."""

    unit: ClassVar[str] = ""
    one_case: ClassVar[bool] = False
    P: ClassVar[int] = 8

    region: Region = None
    expected: dict = field(default_factory=dict)        # load case -> N
    name: str = "mount_share"
    case: str = ""

    def reactions(self) -> list:
        return [ReactionForce(self.region, tuple(d), case=c) for c in self.expected for d in np.eye(3)]

    def combine(self, R):
        R, even = np.asarray(R, float).reshape(-1, 3), np.array(list(self.expected.values()), float)
        size = np.sqrt((R ** 2).sum(1) + (1e-9 * even) ** 2)
        x = size / even
        top = x.max()
        mean = ((x / top) ** self.P).mean() ** (1 / self.P)
        by_x = (x / top) ** (self.P - 1) * mean ** (1 - self.P) / len(x)
        return float(top * mean), ((by_x / (even * size))[:, None] * R).ravel()


def mount_forces(at: np.ndarray, loads: list) -> dict:
    """Load case -> the force (N) on each of the mounts ``at`` (n, 3) if they
    were equally stiff pins: an even share of the force, and what balances its
    moment about their centre, in proportion to the distance from it (the
    elastic bolt group of the textbooks).  ``loads``: ``(case, force, moment,
    point)``.  A moment that mounts in a line cannot take is left out."""
    r = at - at.mean(0)
    flexible = np.linalg.pinv((r ** 2).sum() * np.eye(3) - r.T @ r, rcond=1e-6) if r.any() else np.zeros((3, 3))
    total = {}
    for case, f, m, p in loads:
        F, M = total.setdefault(case, [np.zeros(3), np.zeros(3)])
        F += f
        M += np.asarray(m, float) + np.cross(np.asarray(p, float) - at.mean(0), f)
    return {c: np.linalg.norm(F / len(at) + np.cross(flexible @ M, r), axis=1) for c, (F, M) in total.items()}


@dataclass(eq=False)
class BoltStress(JointResponse):
    """A mean stress (MPa) that a bolt's tension T and shear V make:

        sqrt((T / tension_area)^2 + (V / shear_area)^2)

    with either term left out where its area is 0.  T is ``preload`` plus
    the reaction on the bolt's spring at ``seat``, and counts from 0 up; V is
    the reaction along ``face``.  The bearing pressure under the head is T
    over the head's area; the bolt's von Mises stress has the stress area
    A_s and A_s / sqrt(3); the shank's bearing on the hole wall is V alone."""

    unit: ClassVar[str] = "MPa"

    seat: Region = None
    face: Region = None
    axis: str = "-x"               # the mating face's outward normal
    preload: float = 0.0
    tension_area: float = 0.0      # mm^2
    shear_area: float = 0.0        # mm^2
    name: str = "bolt_stress"
    case: str = ""

    def __post_init__(self):
        if self.tension_area < 0 or self.shear_area < 0 or not self.tension_area + self.shear_area > 0:
            raise ModelError(f"{self.name}: tension_area and shear_area must not be negative or both 0")

    def reactions(self):
        n, e1, e2 = _in_plane(self.axis)
        out = [ReactionForce(self.seat, tuple(-n), case=self.case)] if self.tension_area else []
        return out + ([ReactionForce(self.face, tuple(e), case=self.case) for e in (e1, e2)]
                      if self.shear_area else [])

    def combine(self, R):
        s = np.array(R, float)                       # stresses: the tension's, then the shear's two
        per = np.zeros(len(s))                       # and what they are per newton
        if self.tension_area:
            per[0] = 1.0 / self.tension_area
            s[0] = max(s[0] + self.preload, 0.0)
        if self.shear_area:
            per[-2:] = 1.0 / self.shear_area
        s = s * per
        value = float(np.linalg.norm(s))
        return value, s * per / (value or 1.0)


@dataclass(eq=False)
class PreloadNeeded(JointResponse):
    """The least preload (N per bolt) with which ``faces`` neither lift off
    the wall nor slip along it under the load, by friction alone (theory
    manual (9.1b), (9.1c)).  For one bolt in shear V, which the load pulls
    off the wall by U, it is V / friction + U.

    ``share``: each bolt's preload over the value, for bolts tightened
    differently (mean 1).  ``at`` and ``bore``: each face's centre and the
    radius friction acts at.  Limit it to the preload the bolts still have,
    over a safety factor on the load.  It grows without a jump or a change of
    sign as a joint opens, so an open joint reads as one that needs more."""

    unit: ClassVar[str] = "N"

    faces: list = field(default_factory=list)
    at: list = field(default_factory=list)
    bore: list = field(default_factory=list)
    axis: str = "-x"
    friction: float = FRICTION
    share: list | None = None
    name: str = ""
    case: str = ""

    def __post_init__(self):
        self.at = [tuple(float(v) for v in p) for p in self.at]
        self.bore = [float(b) for b in self.bore]
        self.share = [1.0] * len(self.faces) if self.share is None else [float(s) for s in self.share]
        if not self.faces or not len(self.faces) == len(self.at) == len(self.bore) == len(self.share):
            raise ModelError("PreloadNeeded: give at least one face, and one at, bore and share for each")
        if not (self.friction > 0 and min(self.bore) > 0 and min(self.share) > 0):
            raise ModelError("PreloadNeeded: friction, bore and share must be positive")
        if not self.name:
            self.name = _case_label(self, "preload_needed")

    def reactions(self):
        n, e1, e2 = _in_plane(self.axis)
        out = []
        for face, c in zip(self.faces, self.at):
            out += [ReactionForce(face, tuple(e1), case=self.case), ReactionForce(face, tuple(e2), case=self.case),
                    ReactionMoment(face, tuple(n), about=c, case=self.case),
                    ReactionForce(face, tuple(-n), case=self.case)]
        return out

    def combine(self, R):
        _, e1, e2 = _in_plane(self.axis)
        R = np.asarray(R, float).reshape(-1, 4)
        at = np.array(self.at) @ np.column_stack([e1, e2])
        value, dV, dM, dU = least_preload(R[:, :2], R[:, 2], R[:, 3], at, np.array(self.bore),
                                          np.array(self.share), self.friction)
        return value, np.column_stack([dV, dM, dU]).ravel()


# -- the checks -----------------------------------------------------------------------------------

@dataclass(eq=False)
class Joint(Node):
    """Bolts that hold one face of a part to a wall, and what they are
    checked with.  ``checks(material)`` gives the constraints:

        joint = jig.Joint(bolts)
        part = jig.Part(..., interfaces=[*bolts, pad],
                        constraints=[..., *joint.checks(jig.materials.PLA_FFF)])

    Slip is judged for the group: the joint slips when friction at all its
    faces together cannot hold the load.  ``bolt.checks(material)`` judges
    one bolt with the shear the analysis gives it, which is stricter: faces
    that would slip first hand their load to the others.

    Bolts with ``contact=True`` need only the first two checks: the
    ``jig.Contact`` lifts and slides by itself, and a joint that slides off
    has no solution and says so.  Put the safety on its friction coefficient,
    and what creep leaves of the preload in a load case of its own.

    * ``friction``: of the part on the wall.  0.2 is an assumption.
    * ``safety``: on the load (slip, opening) and the strength (bearing, bolt).
    * ``preload_left``: the fraction of the preload left once the part has
      crept.  0.5 is what screws in unfilled PA6 kept after 100 h at 20 degC
      (Tome 2000); at 80 degC they kept a quarter, and it goes on falling.
      No such measurement was found for PLA, for which it is an assumption.
      It is far from metal's behaviour, but short metal grips lose preload
      too: give your own number.  Retighten, or measure.
    * ``grade``: the bolts' property class.
    * ``slips``: the joint may slip until the bolts' shanks bear on their
      holes.  Slip is then not checked; the bolt takes its shear beside its
      tension, and ``hole_wall`` is the shank's pressure on the hole."""

    bolts: list
    friction: float = FRICTION
    safety: float = 1.5
    preload_left: float = PRELOAD_LEFT
    grade: str = "8.8"
    slips: bool = False
    name: str = "joint"

    def __post_init__(self):
        self.bolts = list(self.bolts)
        if not self.bolts:
            raise ModelError(f"Joint {self.name!r}: give it at least one BoltHole")
        if len({b.axis for b in self.bolts}) > 1:
            raise ModelError(f"Joint {self.name!r}: its bolts must have one axis, not "
                             f"{sorted({b.axis for b in self.bolts})}; make a Joint for each face")
        if len({b.contact for b in self.bolts}) > 1:
            raise ModelError(f"Joint {self.name!r}: either all of its bolts have contact=True or none")
        if self.bolts[0].contact and self.slips:
            raise ModelError(f"Joint {self.name!r}: slips=True is for bolts without contact; a contact slips by itself")
        if len({b.name for b in self.bolts}) < len(self.bolts):
            raise ModelError(f"Joint {self.name!r}: each bolt needs its own name")
        if not self.friction > 0:
            raise ModelError(f"Joint {self.name!r}: friction must be positive, not {self.friction}")
        if not self.safety >= 1:
            raise ModelError(f"Joint {self.name!r}: safety must be at least 1, not {self.safety}")
        if not 0 < self.preload_left <= 1:
            raise ModelError(f"Joint {self.name!r}: preload_left is the fraction of the preload that "
                             f"stays, over 0 and up to 1, not {self.preload_left}")
        if self.grade not in PROOF_STRESS:
            raise ModelError(f"unknown property class {self.grade!r}; use one of {', '.join(PROOF_STRESS)}")

    def checks(self, material, case=None) -> list:
        """The constraints, for a part of ``material``.  ``case``: the load
        case, or a list of them; by default the cases the preloads name, or
        the study's one."""
        for b in self.bolts:
            self._ready(b, material)
        if case is None:
            named = [c for b in self.bolts if isinstance(b.preload, dict) for c in b.preload]
            case = list(dict.fromkeys(named)) or [""]
        return [c for one in ([case] if isinstance(case, str) else case) for c in self._checks(material, one)]

    def _ready(self, b, material):
        if not b.fixed or not b.stiffness:
            raise ModelError(f"BoltHole {b.name!r} needs its stiffness to be checked: how much of the load "
                             f"the bolt takes depends on it.  Give stiffness=jig.Fastener({b.size!r})"
                             f".axial_stiffness({b.grip:g})")
        refuse_crushing(b, material, self.safety)
        most = max(b.preload.values(), default=0.0) if isinstance(b.preload, dict) else b.preload
        allowed = b.fastener.proof_load(self.grade) / self.safety
        if most > allowed:
            raise ModelError(f"BoltHole {b.name!r}: its preload of {most:g} N is over the proof load of a "
                             f"{b.size} {self.grade} bolt / safety {self.safety:g}, {allowed:.0f} N")

    def _checks(self, material, case) -> list:
        from .interfaces import _axis, _case
        end, out, left = _case(case), [], []
        letter, n = _axis(self.bolts[0].axis)
        touching = self.bolts[0].contact
        for b in self.bolts:
            preload, f = b._preload(case), b.fastener
            # The nut presses as hard on the body behind.
            crush = min(crushing_strength(m, letter) for m in (material, *([b.through.material] if b.through else [])))
            if not preload > 0:
                raise ModelError(f"BoltHole {b.name!r} needs its preload"
                                 + (f" in load case {case!r}" if case else "")
                                 + " to be checked: without one nothing presses the part on the wall.  "
                                   "Give preload= in N")
            left.append(self.preload_left * preload)
            # With contact the seat's reaction is all of the tension.
            both = dict(seat=b.seat_region, face=b.region, axis=b.axis, preload=0.0 if touching else preload,
                        case=case)
            A = f.stress_area
            out += [BoltStress(**both, tension_area=f.bearing_area, name=f"bearing[{b.name}]{end}")
                    <= crush / self.safety,
                    BoltStress(**both, tension_area=A, shear_area=A / math.sqrt(3) if self.slips else 0.0,
                               name=f"bolt_stress[{b.name}]{end}") <= PROOF_STRESS[self.grade] / self.safety,
                    # Lifting by `safety` times the load: clamp >= the preload left x (1 - 1 / safety).
                    ReactionForce(b.region, tuple(n), offset=left[-1], case=case,
                                  name=f"clamp_left[{b.name}]{end}") >= left[-1] * (1 - 1 / self.safety)]
            if touching:                     # lifting is the model's own, and so is slipping
                out.pop()
                continue
            if self.slips:
                wall = min(crushing_strength(material, a) for a in "xyz" if a != letter)
                out.append(BoltStress(**both, shear_area=float(b.size[1:]) * b.depth,
                                      name=f"hole_wall[{b.name}]{end}") <= wall / self.safety)
        if not self.slips and not touching:
            mean = sum(left) / len(left)
            out.append(PreloadNeeded([b.region for b in self.bolts], [b.at for b in self.bolts],
                                     [b.clearance / 2 for b in self.bolts], self.bolts[0].axis, self.friction,
                                     [v / mean for v in left], f"preload_needed[{self.name}]{end}", case)
                       <= mean / self.safety)
        return out
