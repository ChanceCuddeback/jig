# Design: a body-fitted check of the exported part

Status: **accepted** (2026-12-07), with the proposed answer to every
decision in §14. Not built yet.
Numbers marked *measured* come from runs on 2026-12-06 and 2026-12-07.
Numbers marked *estimate* are projections and are re-measured in step 1 of
the work plan (§13).

## 1. The problem

jig judges every design by its shape check (`verify`,
`generate(check_voxel=...)`). The check re-analyses the shape with the same
finite-cell model on a finer voxel grid (theory §5). That model turns the
part's signed distance $\phi$ into material with a smeared step,
$H(-\phi/w)$, and so it reads the right solid only where $|\nabla\phi| = 1$.

Two findings show this is not good enough to be the final verdict:

* **It can be fooled.** The experimental shape stage let $|\nabla\phi|$
  fall to a median of 0.27 on a test cantilever. The check reported
  2.388 g at 152.0 MPa at 1 mm. The solid $\{\phi \le 0\}$, which is what
  the STL exports, weighs 2.289 g and reaches **628 MPa** at 1 mm
  (*measured*, [shape-stage.md §17](shape-stage.md), item 10). The check
  read the same $\phi$, so it could not tell.
* **It is biased even on ordinary parts.** Blended Booleans have
  $|\nabla\phi| < 1$ near the blend: the parametric bracket's 8 mm blend
  reads 2.2% light at 1 mm (theory §13.2, item 13).

And the check is our own model judging our own model. Nothing independent
ever looks at the part the user prints.

## 2. Goal

The numbers jig reports for a design are the numbers of **the exported part**:
the same triangle surface written to the STL, analysed by an independent,
body-fitted finite-element model, with the study's supports, loads and
materials. This is what commercial tools ship as their final step (§3).

Not goals: replacing the voxel model inside the optimizers (it stays, for
speed and gradients); fixing lumpiness (that is the finer-grid work, the
companion note [fine-generation.md](fine-generation.md)).

## 3. What the commercial tools do

All of them end a topology optimization the same way: **iso-surface →
smoothing → remeshing into tetrahedra → re-analysis with the original
loads and supports**.

* **Altair OptiStruct, OSSmooth.** Builds an iso-surface of the element
  densities at a threshold (default 0.3), smooths it (Laplacian or
  optimization-based), and remeshes it. Its "FEA topology reanalysis" mode
  tetrameshes the result and inherits the boundary conditions. It reports
  the maximum and average smoothing error, because smoothing can drift from
  the density result, and warns that one threshold can lose thin, necessary
  members ([Altair: OSSmooth](https://help.altair.com/hwsolvers/os/topics/solvers/os/ossmooth_design_interpretation_r.htm)).
* **Ansys Mechanical, Design Validation.** Requires a Smoothing object on
  the topology density result, exports the smoothed STL, and re-analyses the
  new geometry in Mechanical. Ansys also allows the STL to go to any
  outside solver ([Ansys: Model Validation](https://ansyshelp.ansys.com/public/Views/Secured/corp/v242/en/mech_struct_opt/ds_topo_opt_design_val_model.html)).
  The Tosca extension remeshes the smoothed surface to a tetrahedral solid
  mesh for its validation run ([Tosca: mesh generation for validation](https://abaqus-docs.mit.edu/2017/English/TsoUserMap/tso-c-usr-validation-awb-meshGen.htm)).
* **Autodesk Fusion generative design.** Each outcome is verified by a
  Static Stress study that reuses the generative loads, constraints and
  materials; where it violates the stress limit, the user adds fillets and
  re-runs ([Autodesk: Static Stress of an outcome](https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/GUID-D0947E92-01B7-47BC-ADD8-CB3745200228.htm)).

What jig adds: the loads and supports are already declared on interfaces
with exact geometry, so they transfer automatically; and the check feeds
back into the optimizer (check-and-correct, theory §12) instead of leaving
the user to fix the part by hand.

## 4. The pipeline

```
shape (SDF) ──► surface ──► smoothed surface ──► STL (exported)
                                   │
                                   └──► tetrahedra (quadratic) ──► FE solve ──► responses
```

1. **Surface.** Marching cubes of the composed shape's SDF at spacing
   $h_m$ (`backends/mesh.realize_mesh`, `mc-project`: vertices moved onto
   $\phi = 0$ by a Newton step). The interfaces are exact SDFs, so their
   faces come out right to the mesher's error (theory §11.1: 0.085% volume
   at 0.25 mm on the five test shapes).
2. **Smoothing** (§5), generated surface only.
3. **Tetrahedra** (§6), from the smoothed surface.
4. **FE solve** with 10-node tetrahedra (§7); supports, loads, springs and
   inclusions mapped from the study (§8).
5. **Responses** (§9), reported like `verify` reports them today.

The smoothed surface is written to the STL **and** is what step 3 meshes, so
the reported numbers and the printed part are the same geometry. This is
the line between smoothing that is cosmetic (shelved on
`shelved-smoothing`: the smoothed part was never analysed) and smoothing
that is part of the design.

## 5. Smoothing

Taubin $\lambda|\mu$ smoothing (Taubin 1995): alternate a Laplacian step
$\lambda = 0.5$ and an inflating step $\mu = -0.53$, so the volume is
nearly kept, for $n$ passes. Vertices are moved only where the surface is
the generated field's:

* a vertex within $h_m$ of an interface's surface (its SDF at the vertex)
  is pinned, so bolt bores, pads and keep-outs keep their exact geometry;
* a vertex on the envelope or the symmetry plane may move only within it.

Reported, as OSSmooth does: the maximum and mean distance of the smoothed
vertices from the unsmoothed surface (its SDF), and the volume change.
Parametric shapes are exact SDFs, already smooth: smoothing is off for
them.

## 6. Tetrahedral meshing

**fTetWild** (Hu et al. 2020) through `pytetwild` (MPL-2.0, wheels for
Python 3.13 on Windows and Linux; *checked*: `uv pip install --dry-run`
resolves `pytetwild 0.4.2`). Why it, over the alternatives:

| Mesher | Licence | Input it needs | Notes |
|---|---|---|---|
| fTetWild (`pytetwild`) | MPL-2.0, compatible with jig's Apache-2.0 | any triangle soup | Robust: meshes within an envelope $\varepsilon$ of the input, so marching-cubes slivers do not stop it. The surface moves by up to $\varepsilon$. |
| TetGen (`tetgen`) | AGPL (the library) | a clean, closed manifold | Keeps the input surface exactly. Licence unsuitable for an Apache project, even as an extra. |
| Gmsh (`gmsh`) | GPL | a clean surface (it can remesh STL) | Good element quality and size fields. GPL: acceptable only as a user-installed alternative. |

fTetWild's envelope is set to $\varepsilon = h_m / 4$, and its surface
error is reported (vertex distance to the smoothed surface). An optional
extra, `validate = ["pytetwild"]`; the core stays NumPy/SciPy.

Target edge length $\ell$: 1 mm by default, finer on request (§14,
Decision 5). A graded size field (fine at high stress, coarse inside) is
later work.

## 7. The element: 10-node tetrahedra

Linear tetrahedra are too stiff in bending and give constant stress per
element; no commercial validation uses them by default. The quadratic
tetrahedron (10 nodes, C3D10 / SOLID187) is the standard.

* Midside nodes are added on every edge, and on surface edges they are
  **projected onto the true surface** (the smoothed mesh's surface for
  generated faces, the exact interface SDF for interface faces), so curved
  bores and fillets are curved in the model. An element whose Jacobian
  turns negative after projection keeps the straight midside node.
* Stiffness by 4-point Gauss quadrature (exact for the affine element;
  for curved elements, 4 points as in common practice).
* Any `ElasticMaterial` (isotropic or orthotropic, theory §2), in the
  material's axes.
* Stress at the Gauss points, extrapolated to the corner nodes, averaged
  over the elements sharing each node: the "averaged nodal" stress of
  Ansys and OptiStruct. The unaveraged peak is reported too; their spread
  is the usual indicator of whether the mesh resolves the stress.
* Assembly into CSR and the solve reuse `physics/sparse.py` (PARDISO with
  its double/single/out-of-core ladder, or SuperLU). The voxel-specific
  parts (nested dissection of the grid) need a general ordering for
  SuperLU (`scipy`'s COLAMD) or PARDISO's own METIS, which it has.

The theory manual gains a section on it (shape functions, quadrature,
recovery), in its notation.

## 8. Supports, loads and other physics

The study already describes them by regions with selector SDFs (`Region`),
so they transfer without the user doing anything:

* **Fixed supports:** mesh nodes inside the selector (same tolerance rule as
  `Discretization._select`, with $\ell$ for $h$).
* **Forces:** distributed by **surface area** over the region's boundary
  faces (consistent nodal loads of the quadratic faces), not equally per
  node as on the voxel grid. Remote forces and moments
  (`remote_nodal_forces`) on the region's nodes, area-weighted.
* **Springs** (`Spring`): the stiffness shared by area over the region.
* **Inclusions** (heat-set inserts, modelled bolts): each tetrahedron takes
  the inclusion's material when its centroid is inside the inclusion's SDF.
  Better: mesh the inclusion boundary as an internal surface; that is
  Decision 6.
* **Symmetry:** the whole part is meshed, both halves, with loads and
  supports applied to the whole part. This also checks the voxel model's
  half-model reduction (`symmetry="y"` is a whole-part description, so the
  loads are already whole-part).
* **Singularities.** A clamped face's edge and a nodal load have unbounded
  stress on any mesh that resolves them; on a body-fitted mesh the peak
  grows without limit as $\ell \to 0$. `ignore_near_bcs` keeps its meaning:
  nodes within that distance of a support or load region are left out of
  the stress peak.

## 9. Responses

| Response | On the tetrahedral model |
|---|---|
| `Mass` | Volume of the mesh × density (inclusions with their own density) |
| `Compliance` | $f^\top u$, per load case |
| `Displacement` | Area-weighted mean over the region's surface, as today's mean over nodes |
| `MaxVonMises`, `MaxStress` measures (Tsai-Wu etc.) | Peak averaged-nodal value, outside `ignore_near_bcs`; unaveraged peak alongside |
| `ReactionForce`, `ReactionMoment` | From the reaction at the fixed nodes |
| others | Refused with a `ModelError` naming the response, until implemented |

## 10. API and integration

```python
ev = jig.validate(part.to_study(shape), {}, size=1.0)       # like verify, on the exported part
result = jig.generate(part, check_voxel=1.0, validate=True)   # final validation of the chosen round
result = jig.generate(part, check="tet", check_size=1.0)      # check-and-correct on the tet model
```

* `jig.validate(study, values, size, smooth=None, surface=None)` returns an
  `Evaluation` with the responses of §9 and a `ValidationMesh` (vertices,
  tetrahedra, nodal stress, smoothing and envelope errors).
* `generate(validate=True)`: after the check rounds, the chosen design is
  validated; the report states both, and **the validation is what the
  constraints are judged on**. CLAUDE.md's rule ("the shape check is what a
  design is judged on") becomes "the validation, when run".
* `check="tet"`: the check rounds themselves use the tetrahedral model.
  Retargeting (theory (12.2)) needs only the ratio of check to model, so it
  works unchanged.
* `result.realize()` writes the validated, smoothed surface when there is
  one, so the STL is the part that was judged.

Events: the `check` event gains `method: "voxel" | "tet"` and, for `"tet"`,
the mesh as arrays (`vertices`, `tets`, nodal `von_mises`); `jig-view`
draws it. That is an additive change, ICD 1.5, following §10 of the ICD.

*Built (2026-12-11), for `validate=True`:* a separate `validation` event
(ICD 1.5, §4.7) rather than a `check` with a `method`. A `check` has a
round, targets and a check grid whose arrays are per voxel (ICD §8, item
4), and a final validation has none of these. Its arrays are the mesh's
surface (`vertices`, `triangles` through the midside nodes, nodal
`von_mises`) rather than the tetrahedra: that is what a viewer draws, and
it is a fraction of the size. `check="tet"`, if built, can still add
`method` to `check`.

## 11. Cost (*estimates*)

The bracket is about 30 cm³. At $\ell$ = 1 mm, fTetWild gives roughly
250k tetrahedra, about 360k nodes with midside nodes, about 1.1M unknowns,
twice the 1 mm voxel check (607k, *measured*: 98 s in PARDISO `double`).
At $\ell$ = 1.5 mm, about 330k unknowns. A quadratic tetrahedral mesh at
1.5 mm should resolve stress better than linear hexahedra at 1 mm, so
1.5 mm may be enough; the convergence study (§12, item 3) decides.
fTetWild on a surface of ~100k triangles: tens of seconds to a few minutes.
Estimated validation: 1 to 4 minutes, comparable to today's 1 mm check.

## 12. Validation plan

1. **Element.** Patch test (a linear displacement field reproduced
   exactly); six zero-energy rigid modes; symmetric positive definite
   stiffness; orthotropic material in rotated axes against the isotropic
   limit.
2. **Closed forms**, error against $h$: cantilever tip deflection
   (Timoshenko), four-point bending stress, plate with a hole (Kirsch with
   the finite-width correction, $K_t \approx 3$), thick cylinder (Lamé).
   Targets: stress within 2% and deflection within 1% at the default
   $\ell$; second-order convergence of displacement. Compared side by side
   with the voxel model's errors in README "Validation".
3. **Mesh convergence on the bracket** at $\ell$ = 2, 1.5, 1, 0.7 mm:
   mass, deflection and peak stress, away from singularities; picks the
   default $\ell$.
4. **Pipeline geometry.** Volume of the tet mesh against the exact volume of
   the five benchmark shapes (`benchmarks/surfaces.py`); smoothing error
   and envelope error within their bounds; no inverted elements.
5. **It catches the known failure.** The shape stage's cantilever (item 10
   of the shape-stage note) must validate at about 628 MPa, not 152.
6. **Today's designs.** The generative bracket (74.9 g, 124.5 MPa on the
   voxel check at 1 mm) and the parametric bracket, validated: the numbers
   go into their READMEs, with the voxel check beside them.
7. **Independent solver**, once: one closed-form case and the bracket in
   CalculiX (not a dependency), to check jig's tetrahedral solver against
   a mature one.
8. **Unchanged when off.** Without `validate` or `check="tet"`, every
   existing number is unchanged.

## 13. Work plan

1. Probe: `pytetwild` on the bracket's surface; time, element count,
   quality (*re-measures* §11).
2. `physics/tet.py`: the element, assembly, recovery; item 1 and 2 tests.
3. `validate.py`: surface, smoothing, meshing, boundary conditions,
   responses; items 4 to 6.
4. `generate(validate=..., check=...)`, events (ICD 1.5), `jig-view`.
5. Theory manual section; README "Validation" table and examples refreshed
   (`refresh-examples`).

## 14. Decisions

1. **Mesher.** Proposed: fTetWild via `pytetwild`, an optional extra.
   Alternative: Gmsh as a user-installed choice later.
2. **Element.** Proposed: 10-node tetrahedra with midside nodes projected
   onto the surface. (Linear tetrahedra: not offered.)
3. **Smoothing.** Proposed: Taubin on the generated surface, on by default
   for generated shapes, off for parametric ones; smoothing error reported.
4. **Role.** Proposed: `validate=True` is the final verdict when run;
   check-and-correct rounds keep the voxel check by default, with
   `check="tet"` opt-in until item 3 and 6 of §12 have run, then made the
   default if they hold.
5. **Default size.** Proposed: $\ell$ = 1 mm until the convergence study
   picks one.
6. **Inclusions.** Proposed: material by element centroid first; meshing
   their boundaries as internal surfaces later.
7. **Stress reported.** Proposed: averaged nodal (as Ansys and OptiStruct),
   with the unaveraged peak alongside.

## References

- G. Taubin (1995). A signal processing approach to fair surface design.
  *SIGGRAPH '95*, 351–358.
- Y. Hu, T. Schneider, B. Wang, D. Zorin, D. Panozzo (2020). Fast tetrahedral
  meshing in the wild. *ACM Transactions on Graphics* 39(4), 117.
- Altair, Ansys and Autodesk documentation, linked in §3.
- Theory manual: §5 (finite-cell model), §11.1 (surface extraction), §12
  (check and correct), §13.1 (accuracy).
