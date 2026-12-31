"""CalculiX (``ccx``): find it, install it, run it.

jig checks its 10-node tetrahedral model against CalculiX's C3D10
(docs/design/standardize.md §2.5).  CalculiX is GPL-2.0-or-later and ships
on conda-forge, not PyPI, so jig installs it itself the first time it is
needed:

1. a pinned micromamba (one executable, checksum-verified) is downloaded;
2. micromamba creates an environment holding only ``calculix`` from
   conda-forge.

Both live in jig's data folder (``JIG_HOME``; by default
``%LOCALAPPDATA%\\jig`` on Windows, ``~/Library/Application Support/jig`` on
macOS and ``$XDG_DATA_HOME/jig`` or ``~/.local/share/jig`` elsewhere), so
every checkout and virtual environment shares one install.  To install it
up front::

    uv run jig-install-calculix

``ccx`` is looked up in this order: ``JIG_CCX`` (a path to the executable),
``ccx`` on ``PATH``, then jig's own environment.  jig runs ``ccx`` as a
separate program on files it writes, and never links to it.
"""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

from .errors import JigError

CALCULIX_SPEC = "calculix=2.24"
MICROMAMBA_VERSION = "2.10.0-0"
_MICROMAMBA_SHA256 = {
    "linux-64": "701f39c06f8e6a670a0e186c8479b9e5c0502a2f0cda6cef65d83bdd2875e8bd",
    "linux-aarch64": "3bb56786e21b9b24024f599fe9185b4a59dc3f9f59937a42311ee583adbbb23c",
    "osx-64": "8421462a1ef1df9f7acd114f9e2a24c1332ce4f4e29f44465b4acb44e2755172",
    "osx-arm64": "c547639f5caf742236641c362746abb4a3505774753ecd08fe341643670c4c01",
    "win-64": "f8b4284bd4eb1134122eaf93b3ea6c7be567e596de5829e1a6f478e34e41974a",
}
_RELEASES = "https://github.com/conda-forge/micromamba-pixi-releases/releases/download"


class CalculixError(JigError):
    """CalculiX could not be found, installed or run."""


def data_home() -> Path:
    """jig's data folder: ``JIG_HOME``, else the platform's per-user data folder."""
    if os.environ.get("JIG_HOME"):
        return Path(os.environ["JIG_HOME"])
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "jig"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "jig"
    return Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "jig"


def conda_platform() -> str:
    """The conda platform name of this machine, if conda-forge builds CalculiX for it."""
    machine = platform.machine().lower()
    arm = machine in ("arm64", "aarch64")
    name = {"win32": "win", "darwin": "osx"}.get(sys.platform, "linux" if sys.platform.startswith("linux") else "")
    plat = f"{name}-{'arm64' if arm and name == 'osx' else 'aarch64' if arm else '64'}"
    if plat not in _MICROMAMBA_SHA256:
        raise CalculixError(f"conda-forge has no CalculiX for this machine ({sys.platform}, {machine}); "
                            "install ccx yourself and set JIG_CCX to its path")
    return plat


def env_prefix() -> Path:
    """The conda environment jig installs CalculiX into."""
    return data_home() / "calculix" / CALCULIX_SPEC.replace("=", "-")


def _env_ccx(prefix: Path) -> Path:
    return prefix / "Library" / "bin" / "ccx.exe" if sys.platform == "win32" else prefix / "bin" / "ccx"


def find_ccx() -> Path | None:
    """``ccx``: from ``JIG_CCX``, ``PATH`` or jig's environment; None if none has it."""
    if os.environ.get("JIG_CCX"):
        p = Path(os.environ["JIG_CCX"])
        if not p.is_file():
            raise CalculixError(f"JIG_CCX is {p}, which is not a file")
        return p
    on_path = shutil.which("ccx")
    if on_path:
        return Path(on_path)
    p = _env_ccx(env_prefix())
    return p if p.is_file() else None


def ensure_ccx(install: bool = True) -> Path:
    """``ccx``'s path, installing CalculiX into jig's environment if it is missing."""
    p = find_ccx()
    if p is not None:
        return p
    if not install:
        raise CalculixError("CalculiX (ccx) is not installed: run `uv run jig-install-calculix`")
    return install_calculix()


def _download(url: str, dest: Path, sha256: str) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
    if digest != sha256:
        tmp.unlink()
        raise CalculixError(f"{url} has SHA-256 {digest}, expected {sha256}: not installed")
    tmp.replace(dest)


def micromamba() -> Path:
    """The pinned micromamba, downloaded and verified on first use."""
    plat = conda_platform()
    exe = data_home() / "micromamba" / MICROMAMBA_VERSION / (
        "micromamba.exe" if sys.platform == "win32" else "micromamba")
    if not exe.is_file():
        exe.parent.mkdir(parents=True, exist_ok=True)
        _download(f"{_RELEASES}/{MICROMAMBA_VERSION}/micromamba-{plat}", exe, _MICROMAMBA_SHA256[plat])
        exe.chmod(0o755)
    return exe


class _Lock:
    """An exclusive lock file, so two processes do not install at once."""

    def __init__(self, path: Path, timeout: float = 1800.0):
        self.path, self.timeout = path, timeout

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        start = time.monotonic()
        while True:
            try:
                os.close(os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                return self
            except FileExistsError:
                if time.monotonic() - start > self.timeout:
                    raise CalculixError(f"waited {self.timeout:.0f} s for {self.path}; "
                                        "delete it if no install is running") from None
                time.sleep(1.0)

    def __exit__(self, *exc):
        self.path.unlink(missing_ok=True)


def install_calculix(force: bool = False) -> Path:
    """Create jig's CalculiX environment (``CALCULIX_SPEC`` from conda-forge)
    and return ``ccx``'s path.  Takes a minute or two the first time."""
    prefix = env_prefix()
    with _Lock(prefix.parent / ".install.lock"):
        if _env_ccx(prefix).is_file() and not force:
            return _env_ccx(prefix)
        mm = micromamba()
        staging = Path(tempfile.mkdtemp(prefix="env-", dir=prefix.parent))
        shutil.rmtree(staging)
        env = dict(os.environ, MAMBA_ROOT_PREFIX=str(data_home() / "micromamba" / "root"))
        cmd = [str(mm), "create", "--yes", "--quiet", "--prefix", str(staging),
               "--override-channels", "--channel", "conda-forge", CALCULIX_SPEC]
        done = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if done.returncode != 0 or not _env_ccx(staging).is_file():
            shutil.rmtree(staging, ignore_errors=True)
            raise CalculixError(f"micromamba could not install {CALCULIX_SPEC}:\n"
                                f"{done.stdout[-2000:]}\n{done.stderr[-2000:]}")
        if prefix.exists():
            shutil.rmtree(prefix)
        staging.replace(prefix)
    return _env_ccx(prefix)


def ccx_environment(ccx: Path) -> dict:
    """Environment for running ``ccx``: its environment's library folders on
    ``PATH`` (Windows needs them for the DLLs), one OpenMP thread unless set."""
    env = dict(os.environ)
    dirs = [ccx.parent]
    if sys.platform == "win32" and ccx.parent.name == "bin" and ccx.parent.parent.name == "Library":
        root = ccx.parent.parent.parent
        dirs += [root / "Library" / "mingw-w64" / "bin", root / "Library" / "usr" / "bin", root]
    env["PATH"] = os.pathsep.join([str(d) for d in dirs] + [env.get("PATH", "")])
    env.setdefault("OMP_NUM_THREADS", "1")
    return env


def run_ccx(jobname: str, workdir: Path, ccx: Path | None = None, timeout: float = 3600.0) -> str:
    """Run ``ccx -i jobname`` in ``workdir`` (``jobname.inp`` must be there);
    return its standard output.  Raises with the tail of the output on failure."""
    ccx = ccx or ensure_ccx()
    done = subprocess.run([str(ccx), "-i", jobname], cwd=workdir, env=ccx_environment(ccx),
                          capture_output=True, text=True, timeout=timeout)
    out = done.stdout + done.stderr
    if done.returncode != 0 or "*ERROR" in out:
        raise CalculixError(f"ccx failed on {jobname}.inp (exit {done.returncode}):\n{out[-3000:]}")
    return out


# -- models ----------------------------------------------------------------------

# CalculiX's 21 anisotropic constants (*ELASTIC, TYPE=ANISO), in its order,
# as (i, j) of jig's Voigt matrix [xx, yy, zz, yz, xz, xy] (engineering
# shear: CalculiX's D_1212 is the engineering shear modulus).
_V = {"11": 0, "22": 1, "33": 2, "23": 3, "13": 4, "12": 5}
_ANISO = ["1111", "1122", "2222", "1133", "2233", "3333", "1112", "2212", "3312", "1212",
          "1113", "2213", "3313", "1213", "1313", "1123", "2223", "3323", "1223", "1323", "2323"]
_ANISO_IJ = [(_V[k[:2]], _V[k[2:]]) for k in _ANISO]
# CalculiX prints stress as sxx, syy, szz, sxy, sxz, syz.
_CCX_STRESS_TO_JIG = [0, 1, 2, 5, 4, 3]


def _lines(values, per=8, fmt="{:.13e}"):
    vals = [fmt.format(v) for v in values]
    return "\n".join(", ".join(vals[i:i + per]) for i in range(0, len(vals), per))


def write_inp(path: Path, nodes: np.ndarray, tets: np.ndarray, D: np.ndarray,
              fixed: np.ndarray, loads: np.ndarray, springs: np.ndarray | None = None,
              element_D: np.ndarray | None = None, expansion=None,
              temperature: np.ndarray | None = None, stress_free: float = 0.0, modes: int = 0) -> None:
    """A CalculiX input deck: C3D10 elements, the anisotropic elasticity
    ``D`` (6, 6, jig's Voigt order, MPa), held DOFs ``fixed`` (``3 * node +
    axis``), one static step per row of ``loads`` (C, ndof), and ``springs``
    (ndof,) N/mm to the ground.  ``element_D`` (E,) indexes a list of
    materials when ``D`` is (M, 6, 6).  ``temperature`` (N,) strains the
    part by ``expansion`` (3,) or (M, 3), 1/K along x, y and z, from
    ``stress_free``.  ``modes``: linear buckling steps for that many modes
    instead of static ones."""
    D = np.asarray(D, float)
    mats = D[None] if D.ndim == 2 else D
    which = np.zeros(len(tets), int) if element_D is None else np.asarray(element_D, int)
    loads = np.atleast_2d(np.asarray(loads, float))
    out = ["*HEADING", "jig: check of the 10-node tetrahedral model",
           "*NODE, NSET=NALL"]
    out += [f"{i + 1}, {x:.13e}, {y:.13e}, {z:.13e}" for i, (x, y, z) in enumerate(nodes)]
    for m in range(len(mats)):
        ids = np.flatnonzero(which == m)
        if ids.size == 0:
            continue
        out.append(f"*ELEMENT, TYPE=C3D10, ELSET=E{m}")
        out += [f"{e + 1}, " + ", ".join(str(n + 1) for n in tets[e]) for e in ids]
    out += ["*ELSET, ELSET=EALL"] + [f"E{m}" for m in range(len(mats)) if np.any(which == m)]
    for m, Dm in enumerate(mats):
        if not np.any(which == m):
            continue
        out += [f"*MATERIAL, NAME=M{m}", "*ELASTIC, TYPE=ANISO",
                _lines([Dm[i, j] for i, j in _ANISO_IJ])]
        if temperature is not None:
            a = np.atleast_2d(np.asarray(expansion, float))
            out += [f"*EXPANSION, TYPE=ORTHO, ZERO={stress_free:.13e}", _lines(a[m if len(a) > 1 else 0])]
        out.append(f"*SOLID SECTION, ELSET=E{m}, MATERIAL=M{m}")
    if temperature is not None:
        out += ["*INITIAL CONDITIONS, TYPE=TEMPERATURE", f"NALL, {stress_free:.13e}"]
    fixed = np.unique(np.asarray(fixed, np.int64))
    if fixed.size:
        out.append("*BOUNDARY")
        out += [f"{d // 3 + 1}, {d % 3 + 1}, {d % 3 + 1}" for d in fixed]
    if springs is not None:
        k = np.asarray(springs, float)
        for d in np.flatnonzero(k):
            out += [f"*ELEMENT, TYPE=SPRING1, ELSET=SP{d}", f"{len(tets) + d + 1}, {d // 3 + 1}",
                    f"*SPRING, ELSET=SP{d}", f"{d % 3 + 1}", f"{k[d]:.13e}"]
    for c, F in enumerate(loads):
        out += ["*STEP", *(["*BUCKLE", f"{modes}, 1e-8"] if modes else ["*STATIC"]), "*CLOAD, OP=NEW"]
        out += [f"{d // 3 + 1}, {d % 3 + 1}, {F[d]:.13e}" for d in np.flatnonzero(F)]
        if temperature is not None:
            out += ["*TEMPERATURE"] + [f"{i + 1}, {t:.13e}" for i, t in enumerate(temperature)]
        out += ["*NODE PRINT, NSET=NALL", "U", "*EL PRINT, ELSET=EALL", "S", "*END STEP"]
    Path(path).write_text("\n".join(out) + "\n")


def read_dat(path: Path, n_nodes: int, n_elements: int):
    """Displacements (C, 3 * n_nodes) and Gauss-point stress (C, E, 4, 6, jig's
    Voigt order) for each step of a CalculiX ``.dat`` file."""
    steps_u, steps_s = [], []
    block = None
    for line in Path(path).read_text().splitlines():
        s = line.strip()
        if s.startswith("displacements"):
            steps_u.append(np.zeros((n_nodes, 3)))
            block = "u"
            continue
        if s.startswith("stresses"):
            steps_s.append(np.zeros((n_elements, 4, 6)))
            block = "s"
            continue
        parts = s.split()
        if not parts or not parts[0].lstrip("-").isdigit():
            if s and block:
                block = None
            continue
        if block == "u":
            steps_u[-1][int(parts[0]) - 1] = [float(v) for v in parts[1:4]]
        elif block == "s":
            e, g = int(parts[0]) - 1, int(parts[1]) - 1
            steps_s[-1][e, g] = np.array([float(v) for v in parts[2:8]])[_CCX_STRESS_TO_JIG]
    return np.array([u.ravel() for u in steps_u]), np.array(steps_s)


def solve_buckling(nodes, tets, D, fixed, load, modes: int = 4,
                   workdir: Path | None = None) -> list[float]:
    """The linear buckling factors ``ccx`` finds (``*BUCKLE``) for one load
    (ndof,), those nearest zero, of either sign.  Arguments as ``write_inp``;
    no springs, whose stiffness CalculiX 2.24 counts twice in this step."""
    with tempfile.TemporaryDirectory(prefix="jig-ccx-") as tmp:
        at = Path(workdir or tmp)
        write_inp(at / "buckle.inp", nodes, tets, D, fixed, load, modes=modes)
        run_ccx("buckle", at)
        text = (at / "buckle.dat").read_text()
    table = text.split("F A C T O R", 1)[1].split("displacements", 1)[0]
    rows = [line.split() for line in table.splitlines()]
    return [float(r[1]) for r in rows if len(r) == 2 and r[0].isdigit()]


def solve_contact(nodes, tets, D, base: float, stiffness: float, friction: float, stick: float, loads,
                  workdir: Path, under: tuple | None = None, held=()) -> np.ndarray:
    """A part that stands on a rigid floor at ``z = base``, held by nothing
    but CalculiX's face-to-face penalty contact: the displacements after each
    of ``loads`` (S, ndof), applied one after the other, (S, 3 N).  Pressure is
    ``stiffness`` (MPa/mm) times the overlap; friction is ``stick`` (MPa/mm)
    times the slide, up to ``friction`` times the pressure.

    ``under``: ``(nodes, tets, D, fixed DOFs)`` of a body whose top is at
    ``base``, in place of the floor; its displacements then follow the part's.
    ``held``: DOFs of the part that are fixed.  CalculiX begins without
    friction, and on an elastic body it needs some to stop it sliding."""
    n, m = len(nodes), len(tets)
    if under is None:
        (x0, y0), (x1, y1) = nodes[:, :2].min(0) - 10.0, nodes[:, :2].max(0) + 10.0
        below = np.array([(x, y, z) for z in (base - 5.0, base) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))])
        fixed = np.arange(24)
        lower = ["*ELEMENT, TYPE=C3D8, ELSET=FLOOR", f"{m + 1}, " + ", ".join(str(n + i + 1) for i in range(8)),
                 "*MATERIAL, NAME=R", "*ELASTIC", "1e9, 0.3"]
        top = [f"{m + 1}, S2"]
    else:
        below, tets2, D2, fixed = under
        lower = ["*ELEMENT, TYPE=C3D10, ELSET=FLOOR",
                 *(f"{m + e + 1}, " + ", ".join(str(n + i + 1) for i in t) for e, t in enumerate(tets2)),
                 "*MATERIAL, NAME=R", "*ELASTIC, TYPE=ANISO", _lines([D2[i, j] for i, j in _ANISO_IJ])]
        top = _faces_at(below, tets2, base, m)
    out = ["*HEADING", "jig: check of contact", "*NODE, NSET=NALL"]
    out += [f"{i + 1}, {x:.13e}, {y:.13e}, {z:.13e}" for i, (x, y, z) in enumerate([*nodes, *below])]
    out.append("*ELEMENT, TYPE=C3D10, ELSET=EALL")
    out += [f"{e + 1}, " + ", ".join(str(i + 1) for i in t) for e, t in enumerate(tets)]
    out += [*lower, "*SURFACE, NAME=UNDER, TYPE=ELEMENT", *_faces_at(nodes, tets, base, 0),
            "*SURFACE, NAME=TOP, TYPE=ELEMENT", *top,
            "*MATERIAL, NAME=M", "*ELASTIC, TYPE=ANISO", _lines([D[i, j] for i, j in _ANISO_IJ]),
            "*SOLID SECTION, ELSET=EALL, MATERIAL=M", "*SOLID SECTION, ELSET=FLOOR, MATERIAL=R",
            "*BOUNDARY", *(f"{d // 3 + 1}, {d % 3 + 1}, {d % 3 + 1}" for d in [*held, *(np.asarray(fixed) + 3 * n)]),
            "*SURFACE INTERACTION, NAME=I", "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR", f"{stiffness:.13e}",
            "*FRICTION", f"{friction}, {stick:.13e}",
            "*CONTACT PAIR, INTERACTION=I, TYPE=SURFACE TO SURFACE", "UNDER, TOP"]
    for F in loads:
        out += ["*STEP, INC=1000", "*STATIC", "1., 1.", "*CLOAD, OP=NEW"]
        out += [f"{d // 3 + 1}, {d % 3 + 1}, {F[d]:.13e}" for d in np.flatnonzero(F)]
        out += ["*NODE PRINT, NSET=NALL", "U", "*END STEP"]
    (Path(workdir) / "contact.inp").write_text("\n".join(out) + "\n")
    run_ccx("contact", Path(workdir))
    u = read_dat(Path(workdir) / "contact.dat", n + len(below), 0)[0]
    return u if under is not None else u[:, :3 * n]


def _faces_at(nodes, tets, z: float, offset: int) -> list[str]:
    """The faces of 10-node tetrahedra that lie at ``z``, as CalculiX names them."""
    sides = ((0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0))                # S1 to S4
    return [f"{offset + e + 1}, S{i + 1}" for e, t in enumerate(tets) for i, side in enumerate(sides)
            if np.allclose(nodes[t[list(side)], 2], z)]


def solve_heat(nodes, tets, k, fixed, held, power, workdir: Path) -> np.ndarray:
    """Steady temperatures (N,) of a 10-node tetrahedral model from CalculiX:
    conductivity ``k`` (3,) along x, y and z, the nodes ``fixed`` at
    ``held`` (N,), and nodal powers ``power`` (N,)."""
    out = ["*HEADING", "jig: check of conduction", "*NODE, NSET=NALL"]
    out += [f"{i + 1}, {x:.13e}, {y:.13e}, {z:.13e}" for i, (x, y, z) in enumerate(nodes)]
    out.append("*ELEMENT, TYPE=C3D10, ELSET=EALL")
    out += [f"{e + 1}, " + ", ".join(str(n + 1) for n in t) for e, t in enumerate(tets)]
    out += ["*MATERIAL, NAME=M", "*CONDUCTIVITY, TYPE=ORTHO", _lines(k),
            "*SOLID SECTION, ELSET=EALL, MATERIAL=M",
            "*INITIAL CONDITIONS, TYPE=TEMPERATURE", "NALL, 0.",
            "*STEP", "*HEAT TRANSFER, STEADY STATE", "1., 1.", "*BOUNDARY"]
    out += [f"{i + 1}, 11, 11, {held[i]:.13e}" for i in fixed]
    out += ["*CFLUX"] + [f"{i + 1}, 11, {power[i]:.13e}" for i in np.flatnonzero(power)]
    out += ["*NODE PRINT, NSET=NALL", "NT", "*END STEP"]
    (Path(workdir) / "heat.inp").write_text("\n".join(out) + "\n")
    run_ccx("heat", Path(workdir))
    T = np.full(len(nodes), np.nan)
    for line in (Path(workdir) / "heat.dat").read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit():
            T[int(parts[0]) - 1] = float(parts[1])
    return T


def solve(nodes, tets, D, fixed, loads, springs=None, element_D=None, workdir: Path | None = None,
          **thermal):
    """Solve a 10-node tetrahedral model with CalculiX: ``(u, gauss_stress)``
    as ``read_dat`` returns them.  Arguments as ``write_inp``."""
    tmp = None
    if workdir is None:
        tmp = tempfile.TemporaryDirectory(prefix="jig-ccx-")
        workdir = Path(tmp.name)
    try:
        write_inp(Path(workdir) / "job.inp", nodes, tets, D, fixed, loads, springs, element_D,
                  **thermal)
        run_ccx("job", Path(workdir))
        return read_dat(Path(workdir) / "job.dat", len(nodes), len(tets))
    finally:
        if tmp is not None:
            tmp.cleanup()


def main(argv: list[str] | None = None) -> int:
    """``jig-install-calculix [--force]``: install CalculiX and print where it is."""
    import argparse
    ap = argparse.ArgumentParser(prog="jig-install-calculix", description=main.__doc__)
    ap.add_argument("--force", action="store_true", help="reinstall jig's CalculiX environment")
    args = ap.parse_args(argv)
    found = None if args.force else find_ccx()
    if found is not None:
        print(f"ccx: {found}")
        return 0
    print(f"Installing {CALCULIX_SPEC} from conda-forge into {env_prefix()} ...", flush=True)
    try:
        print(f"ccx: {install_calculix(force=args.force)}")
    except CalculixError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
