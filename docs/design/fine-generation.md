# Design: generating on a 1 mm grid, and finer

Status: **accepted** (2026-12-07), with the proposed answer to every
decision in §9. Not built yet.
Numbers marked *measured* come from runs on 2026-12-06 and 2026-12-07 on
the 16-core development machine (32 GB). Numbers marked *estimate* are
projections from them.

## 1. The problem

Generated parts are lumpy because the density stage designs on a coarse
grid: 2.5 mm on the generative bracket. The surface is cut from that
field, so it keeps a staircase of the design grid. On a tilted face the
cut surface's angle error is 4.6° RMS (*measured*,
[shape-stage.md §1](shape-stage.md)). The shape stage tried to remove it
by optimizing a smooth surface; on the bracket it did not pay off and on a
thin part it was not physically valid (shape-stage.md §17, items 9–10).
The direct fix is a finer design grid.

A finer grid also helps stress. The density model needs members about 3
voxels thick to read stress faithfully (README "Roadmap", item 1). The
filter radius is set in mm (`max(min_feature, 1.5 h)`, 6.25 mm on the
bracket), so at 1 mm the members stay as thick in mm, but six voxels
across instead of 2.5. The model gap $\mu_\sigma$ (theory §12) should
shrink, and with it the check-and-correct rounds.

## 2. Goal

* The generative bracket generated at **1 mm** in about an hour, on the
  NumPy backend with PARDISO, on the development machine.
* A path to **0.5 mm** and below, where no direct factor fits in memory.

## 3. What it costs today (*measured*)

One density analysis with gradients, bracket, NumPy + PARDISO
(README "Speed"):

| Grid | Elements | Analysis | 200 iterations |
|---|---|---|---|
| 2.5 mm | 12,288 | 0.38 s | 1.3 min |
| 2 mm | 24,000 | 1.2 s | 4 min (the probe below: 409 s whole run) |
| 1.5 mm | 60,480 | 6.3 s | 21 min |
| 1 mm | 192,000 | 70 s | **3.9 h** (*estimate*) |

The factorization dominates and grows faster than the grid. Memory sets
the floor: PARDISO's factor reaches 9.6 GiB at 1 mm (607k unknowns,
`double`), and on 32 GB the finest grid that fits is 0.7 mm (1.8 million
unknowns, `single`, 19.1 GiB peak, 6–7 min per solve; README "Limitations").
0.5 mm would be about 4.8 million unknowns: no factor fits.

## 4. Options

### 4.1 Reuse an old factor as a CG preconditioner — measured, not worth it

The stiffness changes from one MMA step to the next, but slowly, so the
factor of an earlier step might precondition conjugate gradients on the
current one (PARDISO's `single` mode already runs this loop). Probe
(a scratch script, *measured*): the bracket at 2 mm (79,816 unknowns),
the factor of $K_k$ preconditioning CG on $K_{k+\text{lag}}$, iterations to
a relative residual of $10^{-8}$:

| From step $k$ | lag 1 | lag 2 | lag 5 | lag 10 | lag 20 |
|---|---|---|---|---|---|
| 0 | 7 | 9 | 14 | 31 | > 500 |
| 20 | 45 | 257 | > 500 | > 500 | > 500 |
| 80 | 19 | 13 | 26 | 82 | > 500 |
| 160 | 10 | 16 | 42 | 121 | > 500 |

Each iteration costs a triangular solve pair, so a factor pays only for 1–2
steps, and not at all during the topology changes near step 20 or at each
doubling of $\beta$. At best about 2× fewer factorizations, and no help with
memory. Not pursued.

### 4.2 Coarse-to-fine continuation (grid sequencing)

Run the density stage at 2.5 mm to convergence (about 1.3 min), interpolate
the design variables to 1 mm, and continue there at the final $\beta$ for
a few dozen iterations. The coarse run settles the topology, which is
where most of MMA's 200 iterations go; the fine run moves the boundaries
by a few voxels. With 40 fine iterations: about 47 min at 1 mm
(*estimate*), with no new solver. Needs: a warm start for `generate`
(`initial=` a result or a density field), and the filter and projection
state ($\beta$, move limit) carried over.

Risk: the fine grid may prefer thinner members than the coarse one allowed;
with the filter radius fixed in mm this stays bounded.

### 4.3 Multigrid-preconditioned CG (theory P5)

The standard for large topology optimization (Amir, Aage & Lazarov 2014;
Aage, Andreassen & Lazarov 2015; Aage et al. 2017, a billion voxels):
CG preconditioned by one V-cycle of geometric multigrid on the voxel
hierarchy.

* Levels: 2:1 coarsening of the voxel grid down to a coarse grid of a few
  thousand elements, solved by PARDISO.
* Coarse operators by Galerkin projection, $K_{l+1} = P^\top K_l P$ with
  trilinear prolongation $P$. Galerkin (not rediscretization) is what keeps
  iteration counts low with the solid/void contrast of $10^6$ (Amir et al.).
* Smoother: damped Jacobi or Chebyshev, 2–4 sweeps; both are SpMVs, so
  they run as is on JAX and on a GPU.
* Memory: $O(N)$, about three times K's. At 0.5 mm (4.8 million unknowns)
  about 5 GB (*estimate*), against no factor fitting at all.
* Iterations: tens, nearly independent of the grid (Amir et al. report
  roughly 10–50 for compliance problems). Adjoint solves reuse the
  hierarchy; several right-hand sides go through block CG or one by one.
* Accuracy: solved to a relative residual of $10^{-8}$, which the
  gradient checks of `physics-change` must confirm is enough for MMA.
* Repeatability: deterministic if the reductions are (fixed thread count,
  as with PARDISO).

Cost per analysis at 1 mm: about 30 V-cycles × (4 SpMVs on 600k
unknowns), a few seconds in SciPy (*estimate*), against 70 s for PARDISO.
Shape checks (no gradients, one solve) gain less; PARDISO stays their
default where it fits.

### 4.4 Not proposed here

* **Robust projection (theory P2).** Three designs per step (eroded,
  intermediate, dilated) triple the cost. Since the filter radius already
  holds the member size in mm, it is not needed for smoother boundaries;
  it is a separate change for guaranteed minimum sizes.
* **Design finer than analysis** (multiresolution, Nguyen et al. 2010).
  Cheaper, but stress is read at the analysis resolution, which is the
  thing we need fine.

## 5. Plan

* **Phase 1, continuation (4.2).** Warm start for `generate`; the bracket
  generated 2.5 → 1 mm. Measure: run time, mass, the 1 mm check and
  $\mu_\sigma$ per round, the face-angle metric, a render. This answers
  "is 1 mm worth it" before investing in a new solver.
* **Phase 2, MGCG (4.3)** on NumPy, then JAX: `JIG_SPARSE_SOLVER=mgcg`, the
  same interface as `PardisoFactor` (`factor`, `solve`). Measure against
  PARDISO at 2.5–0.7 mm; then 0.5 mm, which only it can reach.
* **Phase 3.** The bracket example at the grid Phase 1 and 2 support;
  README, theory P5, examples refreshed (`refresh-examples`).

## 6. Validation

1. **Solver.** MGCG and PARDISO agree on every response and gradient to
   $10^{-6}$ relative at 2.5, 1.5 and 1 mm; FD gradient checks pass with
   MGCG; iteration counts reported per grid and per stage of a run
   (including the $\beta$ doublings).
2. **Continuation.** On the 2.5 mm bracket, continuing at 2.5 mm from its
   own result changes nothing (fixed point); continued at 1 mm, the design
   keeps the coarse topology.
3. **The bracket at 1 mm**, against today's 76.1 g at 124.5 MPa on the
   1 mm check: passes in round 0 or 1; mass no higher; $\mu_\sigma$ closer
   to 1 than at 2.5 mm; tilted-face angle error under 2° RMS (the staircase
   scales with $h$: 4.6° × 1/2.5 ≈ 1.8°, *estimate*); a render beside
   today's.
4. **Body-fitted validation** ([body-fitted-check.md](body-fitted-check.md))
   of the 1 mm result, once that exists.
5. **Unchanged by default.** Without `initial=` and with PARDISO, every
   existing number is unchanged.

## 7. Cost of the work

Phase 1 is small: a warm start and carried-over continuation state. Phase 2
is the larger piece: the hierarchy (prolongation, Galerkin products on the
fixed pattern, as `FreeBlockPattern` does for K), the V-cycle, the CG
driver, the JAX port, and the theory section.

## 8. Risks

* Continuation may stall at 1 mm if the coarse design's members are at the
  filter's limit; then more fine iterations are needed (cost up linearly).
* MGCG iteration counts can grow with contrast and with thin members near
  the void; Galerkin coarsening and a fallback to PARDISO where it fits
  bound the damage.
* 1 mm stress-constrained runs have not been tried: the aggregation and
  calibration (theory §8) may behave differently with six voxels per member.

## 9. Decisions

1. **Order.** Proposed: Phase 1 (continuation) first, then Phase 2 (MGCG).
2. **Stale-factor reuse.** Proposed: dropped, on the probe in 4.1.
3. **MGCG scope.** Proposed: NumPy first (SciPy SpMV), then JAX; PARDISO
   remains the default where it fits until MGCG is validated.
4. **Robust projection.** Proposed: deferred to its own change.
5. **Target example.** Proposed: the generative bracket at 1 mm, replacing
   the 2.5 mm one in the README if it passes §6, item 3.

## References

- O. Amir, N. Aage, B. S. Lazarov (2014). On multigrid-CG for efficient
  topology optimization. *Structural and Multidisciplinary Optimization*
  49, 815–829.
- N. Aage, E. Andreassen, B. S. Lazarov (2015). Topology optimization using
  PETSc: an easy-to-use, fully parallel, open source topology optimization
  framework. *Structural and Multidisciplinary Optimization* 51, 565–572.
- N. Aage, E. Andreassen, B. S. Lazarov, O. Sigmund (2017). Giga-voxel
  computational morphogenesis for structural design. *Nature* 550, 84–86.
- T. H. Nguyen, G. H. Paulino, J. Song, C. H. Le (2010). A computational
  paradigm for multiresolution topology optimization (MTOP). *Structural
  and Multidisciplinary Optimization* 41, 525–539.
- Theory manual: §8 (stress), §12 (check and correct), §13.3 P2 and P5.
