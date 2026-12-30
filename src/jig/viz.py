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
        cons = "   ".join(f"{c.response.label} {r[c.response.label]:.3g} ({c.sense} {c.limit:.3g})"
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
    if ev.wrt == "density":   # element-centre stress of a density field: relax it
        field, solid = ev.rho ** 0.5 * ev.fields["von_mises"], 0.5
    else:                     # explicit shape: already the surface peak, 0 outside
        field, solid = ev.fields["von_mises"], 0.05
    vm = field.reshape((nx, ny, nz), order="F")
    vm = np.where(rho >= solid, vm, 0.0).max(axis=1)
    vm = np.ma.masked_where(rho.max(axis=1) < solid, vm)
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


def render_generated(result, path, mesh=None, resolution=1.0):
    """3D view of a generated part next to its density field seen from the side."""
    part = result.part
    if mesh is None:
        mesh = realize_mesh(result.shape, {}, part.domain, resolution)
    fig = plt.figure(figsize=(12, 5.2), dpi=130)
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    draw_mesh(ax, mesh, color=(0.40, 0.58, 0.86))
    if result.checked:  # values of the shape itself, from the check
        vals, src = result.checked, "checked on the shape"
    else:
        vals = {k: result.final.peaks.get(k, v) for k, v in result.final.responses.items()}
        src = "density model"
    obj = part.objective.response.label
    cons = "   ".join(f"{c.response.label} {vals[c.response.label]:.3g} ({c.sense} {c.limit:.3g})"
                      for c in part.constraints)
    ax.set_title(f"Generated part ({src})\n{obj} {vals[obj]:.4g}   {cons}", fontsize=9, color=_INK)

    ax2 = fig.add_subplot(1, 2, 2)
    g = result.final.grid
    nx, ny, nz = g.shape
    rho = result.rho.reshape((nx, ny, nz), order="F").max(axis=1)
    ext = [g.origin[0], g.origin[0] + nx * g.h, g.origin[2], g.origin[2] + nz * g.h]
    im = ax2.imshow(rho.T, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax2, label="density (max through width)", shrink=0.85)
    ax2.set_xlabel("x (mm)"); ax2.set_ylabel("z (mm)")
    ax2.set_title(f"Density field (grey level {result.grey:.3f})", fontsize=10)
    fig.suptitle(f"{part.name}: {part.material.name}", fontsize=11, color=_INK)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_generation_history(result, path):
    h = result.history
    part = result.part
    obj = part.objective.response.label
    labels = [obj] + [c.response.label for c in part.constraints]
    fig, axes = plt.subplots(1, len(labels) + 1, figsize=(4 * (len(labels) + 1), 3.2), dpi=130)
    it = [e["iter"] for e in h]
    for ax, lab in zip(axes, labels):
        ax.plot(it, [e[lab] for e in h], color=_ACCENT, lw=1.6)
        ax.set_title(lab, fontsize=10)
    axes[0].set_yscale("log")  # the first steps dwarf the rest on a linear axis
    for ax, c in zip(axes[1:], part.constraints):
        ax.axhline(c.limit, color=_MUTED, ls="--", lw=1)
    axes[-1].plot(it, [e["grey"] for e in h], color=_ACCENT, lw=1.6, label="grey level")
    axes[-1].set_title("grey level (beta steps dotted, shape checks dashed)", fontsize=10)
    for e0, e1 in zip(h, h[1:]):
        if e1["beta"] != e0["beta"]:
            for ax in axes:
                ax.axvline(e1["iter"], color=_MUTED, lw=0.6, ls=":")
    for row in getattr(result, "checks", [])[:-1]:   # targets re-aimed after these
        for ax in axes:
            ax.axvline(row["iterations"], color=_ACCENT, lw=0.8, ls="--", alpha=0.6)
    for ax, c in zip(axes[1:], part.constraints):     # where the model was aimed
        it_t = [0] + [row["iterations"] for row in getattr(result, "checks", [])[:-1]] + [it[-1]]
        tg = [c.limit] + [row["targets"][part.constraints.index(c)] for row in getattr(result, "checks", [])[1:]]
        if len(tg) > 1:
            ax.step(it_t[:len(tg) + 1], tg + [tg[-1]], where="post", color=_MUTED, lw=1, alpha=0.8,
                    label="model target")
            ax.legend(fontsize=7, frameon=False)
    for ax in axes:
        ax.set_xlabel("iteration", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
