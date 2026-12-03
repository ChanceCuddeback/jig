"""Matplotlib previews: shaded meshes, convergence history, stress slices."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

from .backends.mesh import realize_mesh  # noqa: E402

_INK, _MUTED, _ACCENT = "#1f2933", "#7b8794", "#2f6fdd"


def draw_mesh(ax, mesh, color=(0.62, 0.70, 0.80), elev=22, azim=-58):
    tri = mesh.vertices[mesh.faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    light = np.array([0.4, -0.7, 0.6]) / np.linalg.norm([0.4, -0.7, 0.6])
    shade = 0.35 + 0.65 * np.clip(n @ light, 0, 1)
    fc = np.clip(np.outer(shade, color), 0, 1)
    ax.add_collection3d(Poly3DCollection(tri, facecolors=fc, edgecolor="none"))
    lo, hi = mesh.bounds()
    c, r = (lo + hi) / 2, (hi - lo).max() / 2
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1), zoom=1.3)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()


def render_comparison(study, result, path, resolution=1.5):
    fig = plt.figure(figsize=(11, 5.2), dpi=130)
    cases = [("Initial", result.initial, study.initial_values()),
             ("Optimized", result.final, result.values)]
    for i, (title, ev, vals) in enumerate(cases):
        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        draw_mesh(ax, realize_mesh(study.geometry, vals, study.domain, resolution),
                  color=(0.62, 0.70, 0.80) if i == 0 else (0.40, 0.58, 0.86))
        r = ev.responses
        cons = "   ".join(f"{c.response.label} {r[c.response.label]:.3g} (≤{c.limit:.3g})"
                          for c in study.constraints)
        ax.set_title(f"{title}: mass {r['mass'] * 1000:.0f} g\n{cons}", fontsize=9, color=_INK)
    fig.suptitle(f"{study.name}: {study.material.name}", fontsize=11, color=_INK)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_history(result, path):
    h = result.history
    study = result.study
    obj = study.objective.response.label
    fig, axes = plt.subplots(1, 1 + len(study.constraints), figsize=(4 * (1 + len(study.constraints)), 3.2),
                             dpi=130)
    axes = np.atleast_1d(axes)
    it = [e["eval"] for e in h]
    axes[0].plot(it, [e[obj] for e in h], color=_ACCENT, lw=1.6)
    axes[0].set_title(obj, fontsize=10)
    for ax, c in zip(axes[1:], study.constraints):
        lab = c.response.label
        ax.plot(it, [e[lab] for e in h], color=_ACCENT, lw=1.6)
        ax.axhline(c.limit, color=_MUTED, ls="--", lw=1)
        ax.set_title(f"{lab} (limit {c.limit:.3g})", fontsize=10)
    for ax in axes:
        ax.set_xlabel("evaluation", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_stress(study, result, path):
    """Peak von Mises stress through the width (max over y), seen from the side."""
    ev = result.final
    nx, ny, nz = ev.grid.shape
    rho = ev.rho.reshape((nx, ny, nz), order="F")
    vm = (ev.rho ** 0.5 * ev.fields["von_mises"]).reshape((nx, ny, nz), order="F")
    vm = np.where(rho >= 0.5, vm, 0.0).max(axis=1)
    vm = np.ma.masked_where(rho.max(axis=1) < 0.5, vm)
    lim = [c.limit for c in study.constraints if c.response.label == "max_von_mises"]
    fig, ax = plt.subplots(figsize=(7, 4.6), dpi=130)
    g = ev.grid
    ext = [g.origin[0], g.origin[0] + nx * g.h, g.origin[2], g.origin[2] + nz * g.h]
    im = ax.imshow(vm.T, origin="lower", extent=ext, cmap="viridis",
                   vmax=lim[0] if lim else None)
    fig.colorbar(im, ax=ax, label="von Mises (MPa)", shrink=0.85)
    ax.set_xlabel("x (mm)"); ax.set_ylabel("z (mm)")
    ax.set_title("Optimized design: peak element stress through the width", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
