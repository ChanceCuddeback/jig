# Design: standard methods throughout

Status: **accepted** (2026-12-10). Steps 1, 2 and 3 are done: step 3,
the body-fitted check, is built as `jig.validate` and
`generate(validate=...)`, and CalculiX is packaged (§2.5). Of step 4,
orders 1 to 3 (items 4a to 4e, 4i to 4k) are done, and so is 4g (order 6)
for parametric shapes. Decisions are listed in §5. D2, D3 and D4 are decided; the rest
stand as proposed.

## 1. The goal, and what "standard" means

Every method jig runs should either come straight from a paper, standard
or reference code, or be marked as jig's own and say why. "Straight from"
means two things:

1. the equations are the source's, cited where they are used; and
2. a test holds jig to the source's published numbers or formulas.

Done so far:

* **Step 1. Provenance.** Theory manual §13.4 classes every method as
  *standard*, *adapted* (with the departure stated) or *jig's own*.
* **Step 2. Conformance tests.**
  [`tests/test_conformance.py`](../../tests/test_conformance.py) holds the
  standard and adapted methods to their sources:
  * the element stiffness to top3d's `lk_H8`;
  * the filter and the optimality-criteria step to top88;
  * MMA to Svanberg's `mmasub`, and both MMA and GCMMA to his 1987
    cantilever;
  * remote loads to Nastran's RBE3;
  * the B-spline field to SciPy;
  * surface nets and the dual-contouring QEF to brute force.

  Every method passed as stated except one. Dual contouring's crossings
  are interpolated, not exact, and a strict `xfail` records it (§3, item
  4b).

* **Step 3. The body-fitted check** (§2): `jig.validate` and
  `generate(validate=...)`, 10-node tetrahedra on a fTetWild mesh,
  checked against CalculiX C3D10.

What remains is step 4. It deals with the adapted and jig's-own rows of
§13.4: replace each with the standard method, or keep it labelled and say
why.

The voxel model stays inside the optimizers. It is what the
topology-optimization literature uses (top88, top3d), it is what makes
the responses differentiable, and no commercial tool differentiates its
validation mesh either. "Ansys-equivalent" belongs to the analysis a
design is judged on, which is step 3.

## 2. Step 3: the body-fitted check

[body-fitted-check.md](body-fitted-check.md) (accepted 2026-12-07) is the
design: iso-surface, Taubin smoothing, fTetWild, 10-node tetrahedra,
supports and loads mapped from the interfaces, and `jig.validate`. This
section adds only what standardization asks of it.

### 2.1 The element

The 10-node tetrahedron as in the textbooks (Zienkiewicz, Taylor & Zhu
2013, quadratic serendipity tetrahedron). This is the element of Ansys
SOLID187 and CalculiX C3D10. Ansys's implementation is proprietary, so
jig implements the textbook element and checks it against CalculiX, which
is open (GPL). It does not claim "equals SOLID187" until it has been
compared with Ansys output.

* Shape functions and the 4-point rule as in the textbook; integration
  points and their weights stated in the theory manual.
* Stress recovery: averaged nodal stress, as Ansys and OptiStruct report
  it (decision 7 of the body-fitted note). Superconvergent patch recovery
  (Zienkiewicz & Zhu 1992) is the published alternative. Offer it only if
  the averaged peak converges badly in §12 item 3 of that note.
* Loads: consistent nodal loads on the quadratic faces (that note, §8),
  replacing the voxel model's equal split.

### 2.2 Conformance tests for it

These come in addition to §12 of the body-fitted note.

| Test | Source | Target |
|---|---|---|
| Patch test: a linear displacement field reproduced exactly | Irons & Razzaque 1972 | Rounding error |
| Rigid modes, symmetry, positive definiteness | textbook | 6 zero eigenvalues |
| NAFEMS LE1, elliptic membrane (plane stress, as a thin solid) | NAFEMS 1990 | $\sigma_{yy}$ = 92.7 MPa at D |
| NAFEMS LE10, thick plate under pressure | NAFEMS 1990 | $\sigma_{yy}$ = −5.38 MPa at D |
| Element stiffness against CalculiX C3D10 | Dhondt (CalculiX) | Same matrix for the same element, to rounding |
| The bracket, jig against CalculiX | — | Mass, deflection and peak averaged-nodal stress within 1% |

The NAFEMS models need curved boundaries, so they also test the
midside-node projection. The CalculiX tests run on every test run, in CI
too: CalculiX becomes a core dependency (decision D2, §2.5).

### 2.5 CalculiX as a core dependency

Decided (D2): every test run includes the CalculiX tests, so `ccx` must be
present wherever jig is installed. Three things have to be settled before
the first of those tests lands.

* **Packaging.** No wheel on PyPI ships the `ccx` binary (searched
  2026-12-10). The Python wrappers (`pyccx`, `pycalculix`) all expect it
  installed separately: conda-forge (`calculix`), Homebrew
  (`costerwi/homebrew-calculix`), Linux distributions, or the PrePoMax
  bundle on Windows. Options:
  1. build and publish our own `jig-calculix` wheel per platform, with
     `ccx` inside;
  2. a first-run download of a pinned, checksummed `ccx` build into the
     user's cache;
  3. require conda-forge.

  Option 1 is the only one that keeps `uv sync` a complete install.
  It also means maintaining CalculiX builds for Windows, Linux and macOS
  (x86-64 and arm64).

  **Decided: option 3, installed for the user.** `uv run
  jig-install-calculix` (`src/jig/calculix.py`) downloads a pinned
  micromamba (2.10.0-0, SHA-256 checked per platform) and creates an
  environment with `calculix=2.24` from conda-forge only, under jig's data
  directory (`JIG_HOME`, else the platform's user data directory). Nobody
  needs conda installed. The first CalculiX test runs it if `ccx` is
  missing, so `uv sync` then `uv run pytest` still works on a fresh
  machine. `ccx` is looked up as `JIG_CCX`, then `PATH`, then jig's
  environment. CI caches the environment.
* **Licence.** CalculiX is GPL-2.0, jig is Apache-2.0. Running `ccx` as a
  separate program on files jig writes keeps the two separate works. jig
  must not link to it or import GPL Python code. A wheel that ships `ccx`
  (option 1) must ship or point to its source, as the GPL requires.
* **The architecture rule.** CLAUDE.md says the analysis core needs only
  NumPy/SciPy. `ccx` is used only to check the tetrahedral model, never
  inside `optimize` or `generate`. The rule is amended in the same commit
  that adds the dependency, to say exactly that.

### 2.3 What it changes in §13.4

* The surface-recovered peak (8.5) stops being what designs are judged
  on. Once `validate` runs, the averaged nodal stress on the tetrahedral
  model is the reported number. (8.5) stays as the voxel check's
  estimator inside check-and-correct, and §13.4 lists it that way.
* Check and correct (12.2) has no published counterpart and keeps none.
  With `validate=True` the pipeline becomes the commercial one (optimize,
  then reanalyse the exported part), and the retargeting update is a
  labelled heuristic between those two.

### 2.4 Not proposed

* **20-node hexahedra (SOLID186) on the voxel grid.** On voxels the
  boundary is still a staircase, so the quadratic element's accuracy is
  wasted. It also has about 2.5× the unknowns and a much denser stiffness
  matrix: at 1 mm generation that is out of reach (*estimate*, from the
  607k unknowns of today's 1 mm check).
* **$\bar{\mathbf B}$ on the 8-node hexahedron** to match Ansys SOLID185's
  default. top3d and top88, the standard of the optimization literature,
  use full integration, and §13.4 now says jig does too. Changing it would
  move every result and match a commercial default nobody checks against.

## 3. Step 4: the adapted and jig's-own rows

Each item says what is done today, what the standard is, the proposal,
whether results move, and the test that closes it. "Results move" means
the examples need `refresh-examples`.

**4a. Smoothed fill $H(-\phi/w)$ (5.2): keep, labelled.** The finite cell
method's sharp indicator is not differentiable in $\boldsymbol\theta$,
and parametric optimization needs gradients. After step 3, the fill no
longer decides whether a design passes. The known bias of the fill
($|\nabla\phi| < 1$, §13.2 item 13 and P1) is a separate fix: normalize
by $|\nabla\phi|$. Results move: no. **Done:** theory (5.2) and §13.4
class the fill as adapted and kept; `Discretization.inside` says so.

**4b. Dual contouring's crossings: make them exact.** Today each crossing
is interpolated linearly between the two samples, (11.4). Ju et al. use
the exact intersection. The proposal is three to five steps of a
safeguarded secant or Illinois root search on $\phi$ along each crossed
edge, starting from (11.4). This costs one SDF evaluation per crossing
per step, on the crossed edges only. The strict `xfail` in
`test_conformance.py` then passes and loses its marker.
`benchmarks/surfaces.py` is re-run, and theory §11.1 item 4 and §13.2
item 12 take the new numbers. Results move: only meshes made with
`method="dual-contouring"`, which is not the default. No analysis moves.
**Done (2026-12-12):** `edge_roots`, the Illinois method (Dowell &
Jarratt 1971), up to 16 steps with an early stop; edges to the closing
layer keep (11.4). The `xfail` passes. Benchmark, mean of five shapes at
1 mm: edge median 0.050 → 0.008 h, volume error 0.43% → 0.27%; but the
sphere's volume error rose from +0.13% to +0.25% (tangent planes of
exact crossings meet outside a convex surface). *Correction:* analysis
does move, because the body-fitted check (step 3, built since) contours
with dual contouring. On the PLA-with-inserts bracket, three meshings
read 0.762, 0.774, 0.753 before and 0.787, 0.760, 0.808 after; fTetWild
alone gave 0.762 and 0.890 at the same size, so no change is resolved.

**4c. Dual contouring's truncation threshold.** jig drops eigenvalues of
$\mathbf A$ below 0.1 of the largest. Ju et al. truncate small singular
values of the QEF's matrix, and the eigenvalues of $\mathbf A$ are those
singular values squared. The proposal is to read Ju et al. §2.3 and
Lindstrom (2000), which it cites, for the exact rule, and match it; if
they differ, state the difference in §11.1. Results move: dual-contouring
meshes only. **Done (2026-12-12):** Ju et al. §2.3 truncate singular values
"with a magnitude of less than 0.1", absolute, citing Kobbelt et al. 2001
and Lindstrom 2000; jig now drops eigenvalues of $\mathbf A$ below 0.01
(`QEF_TRUNCATION`). Alone it changes the benchmark's volume errors by at
most 0.013 points; the crossings (4b) make the difference.

**4d. Non-manifold dual contouring: label the method experimental.**
Manifold dual contouring (Schaefer, Ju & Warren 2007) is the published
fix, but it is a large piece of work for a non-default mesher. The
proposal is to mark `dual-contouring` experimental in `realize`'s
docstring and the README. Implement the manifold version only if a user
needs sharp edges and a printable mesh together. PicoGK's OpenVDB meshing
(Museth 2013) is the other route once its backend has been run (it is
written but has never been run). **Done differently (D4):** not labelled
experimental, since the default body-fitted check depends on it; the
`contour` docstring, theory §11.1 and the README say it is closed but not
always manifold, fine for analysis (fTetWild accepts it) and not always
for printing.

**4e. "Surface nets": rename to what it is.** The code places each vertex
at the mean of its crossings, which is the common "naive surface nets".
Gibson's method also relaxes the vertices under a constraint. The
proposal is to keep the method, describe it in §11.1 and the docstring as
naive surface nets (Gibson 1998 without the relaxation), and keep the
name `surface-nets` for compatibility. Results move: no. **Done:** theory
§11.1 and §13.4, and the `contour` module and `dual_contour` docstrings.
**Superseded (D4):** `surface-nets` was later dropped; nothing used it.

**4f. Filter at a symmetry plane: not included (D3).** The filter
truncates at the plane and renormalizes (§13.2 item 6), where a full
model's filter would reach across. Mirroring the neighbourhood would make
it standard but would move every half-model result. Decided: keep
truncation, documented as an adapted method in theory §13.4.

**4g. smin: fold into P8.** The polynomial smin (Quílez) is not from a
paper. R-functions (Rvachev; Shapiro 2007) are the published family, but
their blends are not distances either. P8 already asks for a blend with a
circular fillet of a given radius. The proposal is to solve P8 with a
published construction, then retire the polynomial. Until then, §13.4
labels it. Results move: yes, when P8 lands.
*Done for parametric shapes* (2026-12-13): `blend` is the rolling-ball
fillet of Rossignac & Requicha 1986 ([fillets.md](fillets.md)). Generated
parts keep the polynomial, because the fillet showed no clear gain on them.

**4h. Nodal loads on the voxel model: keep.** Voxel topology codes,
top3d among them, apply nodal loads. Consistent loads need a boundary
surface, which the immersed grid does not have at the region's nodes.
The tetrahedral model of step 3 uses consistent loads. Results move: no.

**4i. OC and GCMMA departures: keep, documented.** OC's
$\max(z, 10^{-3})$ lets a void variable come back. Its linearized
bisection equals top88's for a linear constraint and is needed once the
projection makes the constraint nonlinear. GCMMA's relative acceptance
test suits responses normalized to about 1. The conformance tests pin
both to their sources where they coincide. Results move: no. **Done:**
theory §10.3 and §10.4 state each departure and why it is kept, §13.4
labels both rows, and the `OCOptimizer` and `GCMMA` docstrings say so.

**4j. Region selection: add a direct test.** The tolerance rule of §3.4
is jig's own and has no standard counterpart, but nothing tests it
directly. The proposal is to add one: the 0.01 h band, the fallback to
the nearest layer, and the search of both halves with symmetry. Results
move: no. Done: [`tests/test_regions.py`](../../tests/test_regions.py).

**4k. Continuation schedule: keep, labelled.** The schedule ($\beta$
doubled, move $\propto 4/\beta$) is jig's choice, in the manner of Wang
et al. 2011 and later work. Each paper uses its own schedule, so there is
no standard one to adopt. Results move: no. **Done:** theory §9.5 and
§13.4, and the `generate` and `MMAOptimizer` docstrings.

## 4. Order and effort

| Order | Item | Size | Moves results | Status |
|---|---|---|---|---|
| 1 | 4e, 4i, 4k, 4a: wording in §11.1, §13.4 and docstrings | hours | no | done |
| 2 | 4j: region-selection test | hours | no | done |
| 3 | 4b, 4c, then 4d: exact crossings, threshold, label | 1–2 days | dual-contouring meshes, so the body-fitted check | done; `surface-nets` dropped (D4) |
| 4 | §2.5: package CalculiX, amend the architecture rule | open until the packaging option is chosen | no | done (`jig-install-calculix`) |
| 5 | Step 3: body-fitted check, with §2.2's tests | the body-fitted note's work plan, about 2 weeks (*estimate*) | adds `validate`; existing numbers unchanged when off | done (`jig.validate`, `generate(validate=...)`) |
| 6 | 4g with P8 | open research | yes | done for parametric shapes; generated parts keep the polynomial ([fillets.md](fillets.md)) |

Items 1–3 are independent and can run in parallel worktrees. Item 4 must
land before the first CalculiX test in item 5.

## 5. Decisions

* **D1. Claim for the element.** Proposed: say "the textbook 10-node
  tetrahedron, checked against CalculiX C3D10". Say "SOLID187-equivalent"
  only after a comparison with Ansys output, which needs a licence jig
  does not have.
* **D2. CalculiX in tests.** Decided 2026-12-10: CalculiX is a core
  dependency, and its tests run on every test run, CI included. How it is
  packaged is open (§2.5).
* **D3. Symmetry filter (4f).** Decided 2026-12-10: not included. The
  filter keeps truncating at the plane, documented as adapted.
* **D4. Dual contouring (4b–4d).** Decided 2026-12-12: fix the crossings
  and the threshold, and drop `surface-nets`. Dual contouring stays,
  because the body-fitted check builds its surface with it (it keeps the
  sharp edges marching cubes bevels). It is labelled as closed but not
  always manifold, fine for analysis and not always for printing, rather
  than experimental, since the default check depends on it.
* **D5. Reference codes.** top3d ("educational use") and mmapy (GPL-3.0)
  are not copied into the repo. The tests restate their formulas and
  constants. Proposed: keep it that way. Do not add mmapy as a test
  dependency.

## References

- Dhondt, G. *CalculiX CrunchiX user's manual* (element C3D10).
- Irons, B. M., Razzaque, A. (1972). Experience with the patch test for
  convergence of finite elements. In *The Mathematical Foundations of the
  Finite Element Method*, Academic Press, 557–587.
- Lindstrom, P. (2000). Out-of-core simplification of large polygonal
  models. *SIGGRAPH 2000*, 259–262.
- Museth, K. (2013). VDB: high-resolution sparse volumes with dynamic
  topology. *ACM Trans. Graph.* 32(3), 27.
- NAFEMS (1990). *The Standard NAFEMS Benchmarks*, TNSB Rev. 3 (LE1, LE10).
- Schaefer, S., Ju, T., Warren, J. (2007). Manifold dual contouring.
  *IEEE Trans. Vis. Comput. Graph.* 13, 610–619.
- Shapiro, V. (2007). Semi-analytic geometry with R-functions. *Acta
  Numerica* 16, 239–303.
- Zienkiewicz, O. C., Taylor, R. L., Zhu, J. Z. (2013). *The Finite Element
  Method: Its Basis and Fundamentals*, 7th ed. Butterworth-Heinemann.
- Zienkiewicz, O. C., Zhu, J. Z. (1992). The superconvergent patch recovery
  and a posteriori error estimates. *Int. J. Numer. Methods Eng.* 33,
  1331–1364.
- Theory manual §11.1, §13.2–§13.4; [body-fitted-check.md](body-fitted-check.md).
