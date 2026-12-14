"""The diverging contour of most thrust, by the method of characteristics
(theory manual §3.13).

Supersonic gas in a nozzle, axisymmetric, isentropic and free of rotation, is
solved along its two families of Mach lines.  ``optimum_bell`` is Rao's (1958)
construction: of all walls that start on the throat's arc and end at one exit
radius and length, the one with the most thrust.  It takes three steps:

1. the *kernel*: the flow the throat's arc makes, from the transonic solution
   of Hall (1962) as Kliegel & Levine (1969) arrange it;
2. the *control surface*, the Mach line that ends at the exit's lip, on which
   Rao's two conditions fix the flow;
3. the flow between them, and with it the wall: the streamline that carries
   all the gas.

Lengths are over the throat's radius, speeds over the sound speed at the
throat, pressure and density over the stagnation values.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import asin, atan2, cos, sin, sqrt, tan

import numpy as np

from ..errors import ModelError

# A point of the flow: x, y, angle to the axis, Prandtl-Meyer angle.
X, Y, ANGLE, NU = range(4)


class Expansion:
    """One-dimensional relations of a gas, tabulated by Prandtl-Meyer angle."""

    def __init__(self, gamma: float):
        self.gamma = g = gamma
        k = np.sqrt((g + 1) / (g - 1))
        M = 1.0 + np.linspace(0, 1, 40_001) ** 2 * 24.0
        b = np.sqrt(M ** 2 - 1)
        self.M, self.nu = M, k * np.arctan(b / k) - np.arctan(b)

    def mach(self, nu):
        return np.interp(nu, self.nu, self.M)

    def prandtl_meyer(self, M):
        return np.interp(M, self.M, self.nu)

    def speed(self, M):
        g = self.gamma
        return M * np.sqrt((g + 1) / (2 + (g - 1) * M ** 2))

    def density(self, M):
        return (1 + (self.gamma - 1) / 2 * M ** 2) ** (-1 / (self.gamma - 1))

    def pressure(self, M):
        return self.density(M) ** self.gamma

    def flux(self, line: np.ndarray, rising: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Gas and axial momentum plus pressure that cross a Mach line from
        its first point to each of its points, going downstream: per throat
        area, of (density * speed) and of the stagnation pressure."""
        x, y, t, nu = line.T
        M = self.mach(nu)
        rho, W = self.density(M), self.speed(M)
        ds = np.hypot(np.diff(x), np.diff(y))
        m = 2 * y * rho * W / M                             # across it the gas moves at the speed of sound
        mass = np.concatenate([[0], np.cumsum(0.5 * (m[1:] + m[:-1]) * ds)])
        # rho W^2 / p0 = (density) (speed)^2 * 2 gamma / (gamma + 1)
        push = m * W * np.cos(t) * 2 * self.gamma / (self.gamma + 1)
        area = 2 * y * self.pressure(M)
        F = 0.5 * (push[1:] + push[:-1]) * ds + 0.5 * (area[1:] + area[:-1]) * np.diff(y) * (1 if rising else -1)
        return mass, np.concatenate([[0], np.cumsum(F)])


def _cross(a, b, gas: Expansion):
    """The point where the Mach line rising from ``a`` meets the one that falls
    through ``b``, up- or downstream of it, by the modified Euler method."""
    (xa, ya, ta, na), (xb, yb, tb, nb) = a, b
    ma, mb = asin(1 / gas.mach(na)), asin(1 / gas.mach(nb))
    t, n, m = 0.5 * (ta + tb), 0.5 * (na + nb), 0.5 * (ma + mb)
    y = 0.5 * (ya + yb)
    for _ in range(4):
        up, down = tan(0.5 * (ta + t) + 0.5 * (ma + m)), tan(0.5 * (tb + t) - 0.5 * (mb + m))
        x = (yb - ya + up * xa - down * xb) / (up - down)
        y = ya + up * (x - xa)
        # d(nu - angle) along the rising line and d(nu + angle) along the
        # falling one are sin(mu) sin(angle) / y ds.
        sa = np.copysign(sqrt((x - xa) ** 2 + (y - ya) ** 2), x - xa)
        sb = np.copysign(sqrt((x - xb) ** 2 + (y - yb) ** 2), x - xb)
        s = sin(m) * sin(t) / y
        ga = sin(ma) * sin(ta) / ya if ya > 1e-9 else s              # on the axis sin(angle) / y is finite
        gb = sin(mb) * sin(tb) / yb if yb > 1e-9 else s
        p, q = na - ta + 0.5 * (ga + s) * sa, nb + tb + 0.5 * (gb + s) * sb
        n, t = 0.5 * (p + q), 0.5 * (q - p)
        m = asin(1 / gas.mach(n))
    return x, y, t, n


def _axis(b, gas: Expansion):
    """The point where the Mach line falling from ``b`` meets the axis."""
    xb, yb, tb, nb = b
    mb = asin(1 / gas.mach(nb))
    n, m = nb, mb
    g = sin(mb) * sin(tb) / yb
    for _ in range(4):
        x = xb - yb / tan(0.5 * tb - 0.5 * (mb + m))
        n = nb + tb + g * sqrt((x - xb) ** 2 + yb ** 2)
        m = asin(1 / gas.mach(n))
    return x, 0.0, 0.0, n


def throat_line(gas: Expansion, upstream: float, points: int) -> np.ndarray:
    """The Mach line falling from the throat's wall to the axis, through the
    transonic flow of a throat with radius of curvature ``upstream``: Hall's
    series to second order, in 1 / (upstream + 1)."""
    g, e = gas.gamma, 1 / (1 + upstream)

    def flow(x, y):
        z = x * sqrt(2 / (e * (g + 1)))
        u1, v1 = y * y / 2 - 0.25 + z, y ** 3 / 4 - y / 4 + y * z
        u2 = ((2 * g + 9) / 24 * y ** 4 - (4 * g + 15) / 24 * y ** 2 + (10 * g + 57) / 288
              + z * (y * y - 5 / 8) - (2 * g - 3) / 6 * z * z)
        v2 = ((g + 3) / 9 * y ** 5 - (20 * g + 63) / 96 * y ** 3 + (28 * g + 93) / 288 * y
              + z * ((2 * g + 9) / 6 * y ** 3 - (4 * g + 15) / 12 * y) + y * z * z)
        u = 1 + e * u1 + e * e * (u1 - z / 2 + u2)
        v = sqrt((g + 1) * e / 2) * (e * v1 + e * e * (1.5 * v1 - y * z / 2 + v2))
        W = sqrt(u * u + v * v)
        M = sqrt(2 * W * W / (g + 1 - (g - 1) * W * W))
        if M <= 1:
            raise ModelError(f"a throat with upstream_arc = {upstream:g} is too tight for the flow's series")
        return atan2(v, u), M

    ys = np.linspace(1.0, 0.0, points)
    x, out = 0.0, []
    for k, y in enumerate(ys):
        t, M = flow(x, y)
        out.append((x, y, t, gas.prandtl_meyer(M)))
        if k + 1 < points:                              # dx/dy = cot(angle - mu), midpoint rule
            h = ys[k + 1] - y
            mid = x + 0.5 * h / tan(t - asin(1 / M))
            t2, M2 = flow(mid, y + 0.5 * h)
            x = x + h / tan(t2 - asin(1 / M2))
    return np.array(out)


def _on_arc(angle: float, arc: float) -> tuple[float, float, float]:
    """The wall where the throat's arc has turned to ``angle``."""
    return arc * sin(angle), 1 + arc * (1 - cos(angle)), angle


def _next_line(line: np.ndarray, wall: tuple[float, float, float], gas: Expansion) -> np.ndarray:
    """The next falling Mach line, from ``wall`` (x, y, angle), given the one
    before."""
    xw, yw, angle = wall
    # The rising line that meets the wall there leaves the last one somewhere.
    n = line[0, NU]
    for _ in range(6):
        m = asin(1 / gas.mach(n))
        side = (line[:, X] - xw) * np.sin(angle + m) - (line[:, Y] - yw) * np.cos(angle + m)
        k = int(np.argmax(side > 0))                    # the first point below that line
        f = side[k - 1] / (side[k - 1] - side[k]) if k else 0.0
        foot = line[k - 1] + f * (line[k] - line[k - 1]) if k else line[0]
        mf = asin(1 / gas.mach(foot[NU]))
        s = sqrt((xw - foot[X]) ** 2 + (yw - foot[Y]) ** 2)
        g = 0.5 * (sin(mf) * sin(foot[ANGLE]) / foot[Y] + sin(m) * sin(angle) / yw)
        n = foot[NU] - foot[ANGLE] + angle + g * s
    new = [(xw, yw, angle, n)]
    for p in line[max(k, 1):]:
        new.append(_cross(p, new[-1], gas))
    if len(new) > 2 and new[-1][Y] < 0.5 * (new[-2][Y] - new[-1][Y]):
        new.pop()                                       # crowded against the axis, where errors grow
    new.append(_axis(new[-1], gas))
    return np.array(new)


def _surface(D: np.ndarray, mass: float, gas: Expansion, points: int):
    """Rao's control surface: the rising Mach line from ``D`` on which
    W cos(angle - mu) / cos(mu) and y rho W^2 sin^2(angle) tan(mu) keep their
    values at ``D``, until ``mass`` has crossed it.  None if it never does."""
    M0 = gas.mach(D[NU])

    def state(M):
        return gas.speed(M), gas.density(M), np.arcsin(1 / M)
    W, rho, mu = state(M0)
    if D[ANGLE] >= mu:                                  # the line would run inwards from there
        return None
    c1 = W * cos(D[ANGLE] - mu) / cos(mu)
    c2 = D[Y] * rho * W ** 2 * sin(D[ANGLE]) ** 2 * tan(mu)

    def line(M):
        W, rho, mu = state(M)
        t = mu - np.arccos(np.clip(c1 * np.cos(mu) / W, -1, 1))
        with np.errstate(divide="ignore"):
            y = c2 / (rho * W ** 2 * np.sin(t) ** 2 * np.tan(mu))
        x = D[X] + np.concatenate([[0], np.cumsum(np.diff(y) * 0.5 * (1 / np.tan(t + mu)[1:] + 1 / np.tan(t + mu)[:-1]))])
        return np.stack([x, y, t, gas.prandtl_meyer(M)], 1)

    # Closer together near D: the falling lines from there fan out to the wall.
    s = np.linspace(0, 1, points) ** 1.5
    M1 = M0 * 1.02
    for _ in range(60):
        trial = line(M0 + (M1 - M0) * s)
        if trial[:, ANGLE].min() <= 0 or np.any(np.diff(trial[:, Y]) <= 0) or not np.isfinite(trial).all():
            return None
        crossed = gas.flux(trial)[0]
        if crossed[-1] >= mass:
            whole = float(np.interp(mass, crossed, M0 + (M1 - M0) * s))
            return line(M0 + (whole - M0) * s)
        M1 = M0 + (M1 - M0) * 1.3
    return None


def _along(line: np.ndarray, at: float) -> np.ndarray:
    """The point a fraction of the way along a line's points, ``at`` in points."""
    k = min(int(at), len(line) - 2)
    return line[k] + (at - k) * (line[k + 1] - line[k])


def _to_exit(line: np.ndarray, radius: float, gas: Expansion, points: int):
    """On one line of the kernel, the D whose control surface ends at
    ``radius``: (position of D, the surface), or None."""
    crossed = gas.flux(line)[0]

    def end(at):
        s = _surface(_along(line, at), float(np.interp(at, np.arange(len(line)), crossed)), gas, points)
        return (None, None) if s is None else (s[-1, Y] - radius, s)
    last = None
    for at in np.linspace(0.02, 0.98, 49) * (len(line) - 1):
        off, s = end(at)
        if off is None:
            last = None
            continue
        if last is not None and (off > 0) != (last[0] > 0):
            lo, hi = last, (off, at)
            for _ in range(40):
                mid = 0.5 * (lo[1] + hi[1])
                off, s = end(mid)
                if off is None:
                    return None
                lo, hi = ((off, mid), hi) if (off > 0) == (lo[0] > 0) else (lo, (off, mid))
            return mid, s
        last = (off, at)
    return None


@dataclass
class Bell:
    """``wall``: (n, 2) points (x, y) from the end of the throat's arc to the
    exit.  ``start`` and ``end``: the wall's angles there, degrees.
    ``vacuum_thrust``: over p0 and the throat's area, and ``from_walls`` the
    same from the pressure on the walls, which is independent of it."""

    wall: np.ndarray
    start: float
    end: float
    vacuum_thrust: float
    from_walls: float
    mass: float          # over that of one-dimensional flow


@lru_cache(maxsize=64)
def optimum_bell(expansion: float, length: float, gamma: float, upstream: float = 1.5,
                 downstream: float = 0.382, points: int = 60) -> Bell:
    """The contour of most thrust from a throat of radius 1 to an exit of area
    ratio ``expansion``, ``length`` from the throat."""
    gas, radius = Expansion(gamma), sqrt(expansion)
    first = throat_line(gas, upstream, points)
    lines, step = [first], np.radians(15.0 / points)
    asked = f"area ratio {expansion:.4g} (gamma {gamma:g})"

    def reach(k):
        """Length of the bell whose arc ends at line ``k`` of the kernel."""
        while len(lines) <= k:
            lines.append(_next_line(lines[-1], _on_arc(len(lines) * step, downstream), gas))
        found = _to_exit(lines[k], radius, gas, points)
        return None if found is None else found[1][-1, X]

    # The wider the arc turns, the shorter the bell; past some angle there is none.
    stride, before, longest = max(points // 10, 1), None, None
    k = stride
    while k * step < np.radians(50.0):
        try:
            now = reach(k)
        except ValueError:                             # a Mach line left the flow
            now = None
        if now is not None and longest is None:
            longest = now
            if now < length:
                raise ModelError(f"no bell of most thrust to {asked} is as long as {length:.4g} throat radii")
        if now is not None and now <= length:
            break
        if now is None and before is not None:         # the shortest is between the two
            if stride == 1:
                raise ModelError(f"no bell of most thrust to {asked} is as short as {length:.4g} throat radii: "
                                 f"the shortest is {before:.4g}")
            k, stride = k - stride + 1, 1
            continue
        before = now
        k += stride
    else:
        raise ModelError(f"no bell of most thrust reaches {asked}")
    # Between two lines of the kernel: one from the wall at the angle in between.
    low = k - stride
    lo, hi = low * step, k * step
    for _ in range(25):
        angle = 0.5 * (lo + hi)
        base = min(int(angle / step), k - 1)
        line = _next_line(lines[base], _on_arc(angle, downstream), gas)
        at, surface = _to_exit(line, radius, gas, points)
        lo, hi = (angle, hi) if surface[-1, X] > length else (lo, angle)
    return _wall(gas, lines[:base + 1], line, at, surface, angle)


def _wall(gas, lines, line, at, surface, angle) -> Bell:
    D = _along(line, at)
    k = int(at)
    falling = np.vstack([line[:k + 1], D]) if at > k else line[:k + 1]           # from the wall to D
    total = gas.flux(falling)[0][-1]
    crossed = gas.flux(surface)[0]
    left = total * (1 - crossed / crossed[-1])
    before, wall = falling[::-1], [falling[0]]
    for j in range(1, len(surface) - 1):
        now = [tuple(surface[j])]
        for p in before[1:]:
            now.append(_cross(p, now[-1], gas))
        now = np.array(now)
        m = gas.flux(now)[0]
        while m[-1] < left[j]:                       # the wall lies just past the last point
            more = now[-1] + (now[-1] - now[-2])
            now = np.vstack([now, more])
            m = gas.flux(now)[0]
        i = int(np.searchsorted(m, left[j]))
        w = now[i - 1] + (left[j] - m[i - 1]) / (m[i] - m[i - 1]) * (now[i] - now[i - 1])
        wall.append(w)
        before = np.vstack([now[:i], w])
    wall.append(surface[-1])
    wall = np.array(wall)
    # Thrust twice: what leaves through the control surface and the rest of the
    # falling line, and what enters at the throat plus the pressure on the walls.
    core = np.vstack([D, line[k + 1:]])
    out = gas.flux(surface, rising=True)[1][-1] + gas.flux(core)[1][-1]
    edge = np.vstack([[ln[0] for ln in lines], wall])
    p = gas.pressure(gas.mach(edge[:, NU]))
    walls = np.sum(0.5 * (p[1:] + p[:-1]) * np.diff(edge[:, Y] ** 2))
    entering = gas.flux(lines[0])
    one = gas.density(1.0)
    return Bell(wall[:, :2], float(np.degrees(angle)), float(np.degrees(surface[-1, ANGLE])), float(out),
                float(entering[1][-1] + walls), float(entering[0][-1] / one))


def thrust_of_wall(x, y, gamma: float, upstream: float = 1.5, downstream: float = 0.382,
                   points: int = 60) -> tuple[float, np.ndarray]:
    """Vacuum thrust over p0 and the throat's area of a nozzle with the wall
    ``x, y`` (throat radii) after the throat's arc, whose end is the first
    point; and the pressure over p0 at each of the points.  Refuses a wall that
    makes a shock."""
    from scipy.interpolate import CubicSpline
    gas, x, y = Expansion(gamma), np.asarray(x, float), np.asarray(y, float)
    start = asin(x[0] / downstream)
    line = throat_line(gas, upstream, points)
    entering, edge = gas.flux(line)[1][-1], [line[0]]
    slope = CubicSpline(x, y, bc_type=((1, tan(start)), "not-a-knot"))
    for angle in np.arange(1, int(points * np.degrees(start) / 15.0) + 1) * np.radians(15.0 / points):
        if angle < start - 1e-9:
            line = _next_line(line, _on_arc(angle, downstream), gas)
            edge.append(line[0])
    try:
        for at in x:
            line = _next_line(line, (at, float(slope(at)), atan2(float(slope(at, 1)), 1.0)), gas)
            edge.append(line[0])
    except ValueError:
        raise ModelError(f"Mach lines cross in the flow of this wall near {at:.4g} throat radii: it makes a "
                         "shock") from None
    edge = np.array(edge)
    p = gas.pressure(gas.mach(edge[:, NU]))
    return float(entering + np.sum(0.5 * (p[1:] + p[:-1]) * np.diff(edge[:, Y] ** 2))), p[-len(x):]
