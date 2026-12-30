# Design: a shape stage for `generate`

Status: **accepted** (2026-12-06), with the proposed answer to every
decision in §16. Built (2026-12-07); §17 records what the build found,
including a change to Decision 4 (settled in item 11), and that the
generative bracket fails at the default 1.5 mm stage grid (item 9).
Numbers marked *measured* come from runs on 2026-12-06. Numbers marked
*estimate* are projections from them.

## 1. The problem

Generated parts come out lumpy, and the lumps come from how the design is
represented, not from meshing.

- `generate` designs one density per voxel. By the end of a run, projection
  ($\beta = 16$) has pushed almost every voxel to 0 or 1. The density filter
  rounds off only part of the staircase this leaves.
- `density_to_shape` cuts the filtered field (theory §11), so the surface
  follows the staircase. On a face tilted across the grid, the surface angle
  wanders by **4.6° RMS** around the face's (*measured*, filtered crisp
  voxels at slope 0.37). On the generative bracket the staircase shows as
  chevron ribs across the struts.
- The same representation causes the **model gap** (theory §12). The
  density model never sees the real surface, so it reads stress low,
  $\mu_\sigma \approx 1.3$–$1.8$. `generate` then needs check rounds to
  re-aim its targets.

Smoothing the surface after optimization was tried and shelved (branch
`shelved-smoothing`). Rebuilt from the same density field, the generative
bracket at 2.5 mm, checked at 1 mm (*measured*), gave:

| Rebuilt surface | Peak stress | Tip deflection | Look |
|---|---|---|---|
| As cut | 124.5 MPa | 0.284 mm | ribbed struts |
| Density blurred 1 voxel | 1,247 MPa | 0.368 mm | a strut is lost |
| Distance blurred 1 voxel | 259 MPa | 0.303 mm | smooth; one strut much thinner |

The limit is 133.3 MPa. Smoothing afterwards changes the part the optimizer
designed. The checks catch that, but the part was optimized as a different
shape.

## 2. Goal

Export the surface that was optimized, smooth by construction, and analysed
during optimization with the same model the check uses.

Not in scope:
- choosing the topology, which stays with the density stage;
- explicit minimum-thickness or overhang constraints (theory P2, P7c);
- grids finer than about 1 mm (theory P5).

## 3. Approach: two stages

1. **Topology: the density stage, unchanged.** SIMP, filter, projection and
   MMA decide where members go. Shape optimization cannot invent new
   members, so this stage stays.
2. **Shape: new.** The density stage's result becomes a smooth implicit
   function, a cubic B-spline level set. Its coefficients are the design
   variables. Model A (the finite cell model, theory §5) analyses it, and
   MMA optimizes it against the part's own objective and constraints.
3. **Check: unchanged.** The shape check at `check_voxel` judges the result.
   The shape stage optimizes the same model and stress measure the check
   uses, so the check should rarely need to re-aim. It stays as a
   safeguard.

This is the route theory §13.3 names for open problem P1, "model A applied
to $\phi_{\text{gen}}$ directly". Parametrized level sets are a standard
family of topology and shape optimization methods (van Dijk et al. 2013).
Using one after a density stage keeps the density method's freedom to place
members, and adds an exact, smooth boundary.

## 4. Design variables: a B-spline level set

$$
\phi_{\text{gen}}(\mathbf x) = \sum_{\mathbf m} c_{\mathbf m}\,
N\!\Big(\frac{x - x_0}{h_s} - m_1\Big)\,
N\!\Big(\frac{y - y_0}{h_s} - m_2\Big)\,
N\!\Big(\frac{z - z_0}{h_s} - m_3\Big)
\tag{1}
$$

Here $N$ is the cubic B-spline, and the coefficients $c_{\mathbf m}$ sit on
a regular grid of spacing $h_s$ that covers the domain.

- **Smooth by construction.** $\phi_{\text{gen}}$ is $C^2$, so its zero
  level set has continuous normals and curvature: no staircase and no kinks.
  It has no trilinear kinks either, unlike today's `SampledField`.
- **Local and cheap.** Each point depends on 64 coefficients, and the
  basis is separable. Evaluating it, and applying its transpose for
  gradients, is a gather or scatter of 64 weights per point, with no
  matrix stored.
- **Linear in the variables.** $\partial\phi/\partial c$ does not depend
  on $c$, which makes the chain rule (§6) a fixed sparse map.
- **Spacing $h_s$ sets the length scale.** The smallest feature the
  spline can hold is about $h_s$. Proposed: $h_s = h$, the density grid's
  voxel, so the stage can keep the thinnest members the density stage made
  (2.5 voxels, `min_feature`). A coarser $h_s$ gives smoother parts and
  fewer variables, and would also act as a minimum-feature control.
  **Decision 1.**
- **Symmetry.** With `symmetry="y"`, the coefficients cover the modelled
  half and are mirrored across the plane, so the shape stays symmetric.

Alternatives considered:
- **Nodal level set with Hamilton–Jacobi updates.** This needs upwind
  schemes, velocity extension and frequent reinitialization. It does not
  fit jig's gradient-based optimizer structure.
- **Radial basis functions.** These are smooth too, but dense, or
  compactly supported with irregular sparsity. B-splines on a grid do the
  same job with separable, regular structure.
- **Moving morphable components.** These are explicit members. That's good
  for frames, but it would discard the density stage's layout.

## 5. Geometry with the interfaces

The shape is composed with the part's exact interfaces as it is today,
(11.2) in the theory:

$$
\phi = \operatorname{smax}\Big(\operatorname{smin}_k\big(\phi_{\text{gen}},\ \min_j\phi_{\text{solid},j}\big),\ -\min_j\phi_{\text{void},j}\Big),
$$

then intersected with the envelope. Bolt bores stay exact cylinders and
bosses stay blended in. Only $\phi_{\text{gen}}$ carries design
variables.

## 6. Sensitivities

Model A already separates geometry from physics (theory (5.5)). The backend
returns the field partials $\partial R/\partial v_e$,
$\partial R/\partial s_{ek}$ and $\partial R/\partial\omega_{ek}$, adjoints
included, without knowing what the variables are. Through (5.2)–(5.4), the
derivative with respect to the SDF value at sub-cell sample $(e,k)$ is

$$
g_{ek} \equiv \frac{\partial R}{\partial\phi_{ek}}
= -\frac{1}{w}\Lambda\!\Big(\!-\frac{\phi_{ek}}{w}\Big)\Big[\frac{1}{Q}\frac{\partial R}{\partial v_e} + (1-\epsilon)\frac{\partial R}{\partial s_{ek}}\Big]
\ -\ \frac{1}{w}\Lambda\!\Big(1-\frac{\phi_{ek}}{w}\Big)\frac{\partial R}{\partial\omega_{ek}} ,
\tag{2}
$$

The $\omega$ term drops where $\omega$ sits at its floor. With $\kappa_{ek}$
the derivative of the composition in §5 with respect to $\phi_{\text{gen}}$
(a factor in $[0,1]$ from (4.1)), the gradient is

$$
\frac{\mathrm dR}{\mathrm dc_{\mathbf m}} = \sum_{e,k} g_{ek}\,\kappa_{ek}\,N_{\mathbf m}(\mathbf x_{ek}),
\qquad\text{i.e.}\qquad
\nabla_{\mathbf c}R = \mathbf B^{\mathsf T}(\mathbf g\circ\boldsymbol\kappa).
\tag{3}
$$

$\mathbf B$ is applied matrix-free (§4).

**Cost.** At 1.5 mm the bracket has 60,480 elements, so 1.6 million sub-cell
samples. (3) is then about $10^8$ multiply-adds per response, under a second
in NumPy (*estimate*). That's small next to the 14.7 s solve with gradients
at that grid (*measured*, numpy with PARDISO). Only the nonzero $g_{ek}$
matter: samples within one sub-cell of the surface.

**NumPy backend.** A new entry point, for example
`Analysis.run_field(phi_samples, dphi)`, takes the composed SDF at the
sub-cell samples. It returns responses and $\mathbf g\circ\boldsymbol\kappa$
per response, and the stage applies $\mathbf B^{\mathsf T}$. The forward-mode
dual numbers of `shape_model`, whose cost grows with the number of
variables, are not used. The physics does not change.

**JAX backend.** `jax.jacrev` already differentiates the whole forward pass
in reverse mode. A B-spline node written with jig's `ops` is differentiated
in its coefficients unchanged. The stage still uses the field-partial route
on JAX, for one code path, and the two backends are held to each other's
numbers as today (CLAUDE.md: every response on both backends).

**Checks.** Finite differences at a generic point (the `physics-change`
skill), on both backends, for every response type: mass, compliance,
displacement, von Mises and failure index.

## 7. Keeping $\phi$ a distance

Model A's fill ramp has a half-width of one sub-cell *in $\phi$*. Its exact
volume behaviour, Proposition 5.1, assumes $|\nabla\phi| = 1$ at the surface.
Coefficient updates let the slope drift. Where $|\nabla\phi| \ne 1$, the
ramp is effectively wider or narrower, and volume and stiffness lose their
exact linearity in the face position.

**Proposal: reinitialize.** Every $n_r$ iterations, or when
$|\nabla\phi|$ at the surface leaves $[0.7, 1.4]$:

1. sample the current shape's signed distance on the coefficient grid (an
   exact Euclidean distance transform of the cut, as in the shelved
   branch's `smoothed_distance`, without the blur);
2. set the coefficients so the spline interpolates those values
   (`scipy.ndimage.spline_filter`, order 3);
3. reset MMA's history.

This moves the surface by a small fraction of $h_s$, which needs measuring.

The alternative is to normalize, $\phi/|\nabla\phi|$, which avoids
reinitialization but makes (3) depend on $\nabla\phi$ as well. It's still
linear in $c$, but a second sparse map. **Decision 4.**

## 8. Starting point

The density stage's result is cut at its volume-matched level, as today.
The signed distance of that cut is computed on the coefficient grid, and
the coefficients are set by spline interpolation, as in step 2 of §7.

That first fit is itself a smoothing of the staircase. The difference from
the shelved approach is what happens next: the shape stage then optimizes
that surface under model A. Whatever the fit takes from a thin strut, the
optimizer puts back if the constraints need it.

## 9. The optimization problem

- **Objective and constraints:** the part's own, as written. The stress
  responses use the same aggregation (P-norm with adaptive normalization,
  theory §8.3) and the same surface-recovered peak (§8.7) as `optimize`
  and the check. `generate`'s regional splitting of stress constraints
  carries over.
- **Optimizer:** MMA, with a move limit in mm on the coefficients. They are
  distances, so a move limit of about $0.25\,h$ per iteration is proposed.
  SLSQP, which `optimize` uses, does not scale to thousands of variables.
- **Stopping:** the largest coefficient change below a tolerance, or
  `shape_iters` iterations (proposed default 60).
- **Topology in this stage:** a member can thin and vanish ($\phi$ rises
  above zero through it), and a hole can open. New members far from
  material cannot appear: the ramp gives zero gradient there, which is
  why the density stage keeps its job.

## 10. Which grid the stage analyses on

Model A reads stress within 5% at about 6 voxels through a member, and
6–7% low at 4 (README validation). The thinnest members the density stage
makes are 6.25 mm (2.5 voxels at 2.5 mm). Time for one analysis with
gradients on the bracket (*measured*, numpy with PARDISO, loaded machine):

| Grid | Voxels through 6.25 mm | One analysis | 60 iterations (*estimate*) |
|---|---|---|---|
| 2 mm | 3 | 4.1 s | 4 min |
| 1.5 mm | 4 | 14.7 s | 15 min |
| 1.25 mm | 5 | 28.6 s | 29 min |
| 1 mm | 6 | 78 s | 78 min |

The whole of today's `generate` takes about 6 minutes on this bracket,
with checks at 1 mm. **Decision 2** is the grid, and with it the run time.
Proposed: `shape_voxel` defaults to 1.5 mm or `check_voxel`, whichever is
coarser, with the check at `check_voxel` as now. I expect the remaining difference
between 1.5 and 1 mm to be a few percent and steady between rounds, so one
check round would absorb it. The bracket runs in §13.4 will show whether it
does.

Memory: two 1 mm checks at once, beside another session's 18 GB job,
failed with PARDISO error −2, out of memory (*measured*, 32 GB machine).
The stage runs one factorization at a time. A sweep with several workers
at 1 mm may not fit, so its memory per worker needs measuring.

## 11. Output

- **A new geometry node, `BSplineField(origin, h, coefficients)`.**
  It serializes like every node, works in `realize`, `verify` and
  `jig-view`, and is evaluated on NumPy, with dual numbers, and on JAX.
- **Size:** at $h_s = 2.5$ mm the bracket's full domain is about
  $51 \times 19 \times 35 \approx 34{,}000$ coefficients, about 0.7 MB as
  JSON (*estimate*). That's about the size of today's `SampledField`.
- **`GenerationResult`** gains the shape stage's history, and the density
  stage's shape for comparison.

## 12. API and events

- `generate(..., shape_stage=True, shape_iters=60, shape_voxel=None,
  shape_spacing=None)`. Alternatively, a separate `jig.refine(result, ...)`
  that `generate` calls. Proposed: both, with `generate` calling `refine`,
  so a recorded density result can be refined again.
- **Default:** off until the validation in §13 passes, then on.
  **Decision 3.**
- **Run events** need a way to say which stage an evaluation belongs to.
  That's a new optional field, so a minor ICD version (1.4; 1.3 added
  `optimize`'s check events). It needs
  `docs/icd.md`, `SCHEMA_VERSION` and `tests/test_events.py` in the same
  change (CLAUDE.md). In the shape stage the evaluation's `rho` field is
  model A's volume fraction, which `verify` already reports.

## 13. Validation plan

1. **Representation.** The spline fit of known SDFs (a sphere, a tilted
   plane, a cylinder) is within $0.05\,h_s$ of the true distance near the
   surface. On the tilted face from §1, the surface angle error is below
   0.5° RMS (today 4.6°).
2. **Gradients.** Central differences at a generic point, for every
   response, on NumPy and JAX, through the composition with interfaces and
   with symmetry.
3. **A closed-form optimum.** An end-loaded cantilever of constant width,
   least mass at a stress limit. The fully stressed depth is
   $d(x) = \sqrt{6P(L - x)/(b\,\sigma_{\text{allow}})}$. Away from the tip
   (where shear dominates) and the root (the clamp's singularity), the
   stage's depth should be within 5% of it at 1.25 mm.
4. **The generative bracket**, against today's 74.9 g, which passed at
   124.5 MPa after one check round (*measured*). The targets: the check
   passes in round 0; $\mu_\sigma$ is within $1 \pm 0.1$; mass no higher
   than today's; no chevron ribs, in a render and by the face-angle metric.
5. **Unchanged when off.** With `shape_stage=False`, every existing test
   and example number is unchanged.
6. **Theory manual:** a new section for (1)–(3) and the reinitialization,
   and P1 updated. **README:** the generative example's numbers refreshed
   (`refresh-examples`).

## 14. Risks

- **Thin members at coarse stage grids** read stress low in model A at 3–4
  voxels (6–7%, more for 3). The check at 1 mm catches it. If a round is
  still needed, the stage should accept the re-aimed targets as
  `generate` does.
- **Medial kinks and one-sided derivatives** (theory §13.2) come from the
  composition's min/max with the interfaces. The design itself is smooth,
  so these appear only where it meets an interface. Gradient checks at
  generic points will show their size.
- **Reinitialization jumps** may stall MMA if they're frequent. Measure the
  objective jump per reinitialization.
- **Run time.** The stage is several times the density stage's cost at
  any grid finer than 2 mm (§10).
- **Members vanishing.** Nothing stops the stage from removing a member
  that the density stage needed for a load path the stage's constraints
  don't see. All constraints are kept, so this is unlikely, but worth a
  check in the bracket runs.

## 15. Work plan

| Step | Contents | Estimate |
|---|---|---|
| 1 | `BSplineField` node (NumPy, dual numbers, JAX), fit from a signed distance, serialization; tests from §13.1 | 1 day |
| 2 | `run_field` on NumPy and JAX, the chain (3), gradient checks from §13.2 | 1 day |
| 3 | The stage driver: MMA, stress aggregation, reinitialization, events and ICD 1.3, `GenerationResult` | 1–2 days |
| 4 | Validation §13.3–13.5, theory section, README and example refresh | 1–2 days |

Each step ends with the full suite passing, and steps 2–4 follow the
`physics-change` skill.

## 16. Decisions (accepted 2026-12-06: the proposed option of each)

1. **Spline spacing $h_s$:** the density voxel $h$ (proposed), or coarser
   for smoother parts and a built-in minimum feature.
2. **Shape-stage grid:** 1.5 mm or `check_voxel`, whichever is coarser
   (proposed, about 15 min on the bracket); or the check grid itself
   (1 mm, about 80 min).
3. **Default:** off until validated, then on (proposed).
4. **Keeping $\phi$ a distance:** reinitialize periodically (proposed), or
   normalize by $|\nabla\phi|$.
5. **API:** `jig.refine(result)`, called by `generate(shape_stage=True)`
   (proposed); or only the `generate` option.

## 17. Findings while building (2026-12-07)

Measured on a 40 × 10 × 10 mm cantilever (M3 boss, 300 N at the tip),
stage and check both at 1 mm unless stated.

1. **Representation (§13.1) passes.** A fitted sphere or cylinder is within
   0.003 $h_s$ of the true distance near its surface, and a plane is exact
   to $10^{-6}$ mm. The tilted-face target of 0.5° RMS is not a property of
   the fit: fitted to the density stage's staircase, the spline keeps its
   long-wave ripple (3.1° RMS after a blur of $h_s/2$, 1.9° after $h_s$,
   against 4.6° for today's cut). Whether the optimization removes it is
   measured on the bracket.
2. **Gradients (§13.2) pass**, exact on NumPy and JAX, with and without
   symmetry, through the interfaces: compliance, mass, displacement within
   $10^{-5}$ of central differences, stress aggregates within $10^{-3}$.
3. **The exact stress gradient misleads MMA.** The stress samples' weights
   $\omega$ fall to zero as the surface moves past them, so the exact
   gradient says that cutting the most stressed surface lowers the
   aggregate. MMA did so at its full move limit, and the peak went from
   281 MPa to over $10^5$ MPa. The stage now holds $\omega$ fixed in the
   gradient (`run_sdf(hold_weights=True)`), which is approximate in the
   same way the normalization already is.
4. **Reinitialization hurts at this spacing (against Decision 4).** After
   20 steps $|\nabla\phi|$ at the surface ranges from 0.02 to 2.5, and
   where it nears 0, $\phi$ hovers around 0 over a region: the level-set
   form of grey. Reinitializing snaps such regions to one side, and the
   stress jumped from about 150 to 500 MPa at every reinitialization. A
   trigger on $|\nabla\phi| \notin [0.7, 1.4]$ fired every step, because
   members 1.5 $h_s$ thick keep a 5th-percentile slope below 0.7 even
   right after one. Without reinitialization the stage is stable, so it
   is now off by default (`reinit_every=None`), kept as an option, and the
   slope is logged per step. **This reverses accepted Decision 4 and needs
   the owner's confirmation.** Normalization, the alternative in §7, was
   not tried.
5. **Move limit.** 0.25 $h_s$ per step (§9) oscillated; 0.05 $h_s$ is the
   default. 0.025 $h_s$ ended heavier in the same number of steps.
6. **Best iterate.** The stage hovers around stress limits within ±10%,
   because the surface-recovered peak jumps as samples cross. It returns
   the best step that meets its targets on its own model.
7. **Results so far, wrong for the shape stage (item 10)** (cantilever, least mass at 150 MPa; the boss alone
   reads 129 MPa):

   | Design | Mass | Peak at 1 mm |
   |---|---|---|
   | Density stage, lightest check round | 3.01 g | 157.3 MPa (fails) |
   | Density stage, returned (passing) round | 6.40 g | 128.6 MPa |
   | Shape stage from the returned round, 60 steps | 2.39 g | 152.0 MPa (passes within 2%) |

   On a stiffness problem at the density design's mass (4.0 g), the stage
   lowered compliance from 78.1 to 66.1 N·mm in 40 steps, 10.7% below the
   density shape analysed on the same grid (74.0).
8. **Defaults changed from this note:** `move=0.05` (spacings),
   `reinit_every=None`. With `shape_stage=True` the density stage runs no
   checks; the shape stage's shape is checked instead.
9. **The generative bracket (§13.4) fails at the default stage grid.**
   AlSi10Mg, least mass at 133.3 MPa and 0.6 mm; density stage 200
   iterations at 2.5 mm, then `jig.refine` at its defaults (1.5 mm grid,
   $h_s$ = 2.5 mm, 21 571 coefficients, 60 steps, three rounds of 20),
   checked at 1 mm; 68 min for the stage on NumPy.

   | Round | Steps | Mass | Peak, stage grid (1.5 mm) | Peak on the shape at 1 mm | Ratio |
   |---|---|---|---|---|---|
   | 0 | 60 | 44 g | 134.8 MPa | 231.3 MPa (fails) | 1.72 |
   | 1 (returned) | 80 | 80 g | 78.9 MPa | 116.8 MPa | 1.48 |
   | 2 | 100 | 68 g | 85.2 MPa | 175.0 MPa (fails) | 2.05 |
   | 3 | 120 | 86 g | 71.5 MPa | 169.9 MPa (fails) | 2.38 |

   The returned design, 81 g by the model and 80 g on the 1 mm shape, is
   heavier than the density stage alone (74.9 g on the 1 mm shape, 76.1 g by the model, at 124.5 MPa, today's
   example). Tip deflection agrees to 2%, so the stiffness is right and
   the stress is not. The top 1 mm samples sit in every round at
   x ≈ 111–114 mm (where generated material meets the load pad, x = 114)
   and x ≈ 6–9 mm (where it meets the bolt bosses), at z ≈ 0.5 and 40.5 mm,
   with fill near 1. These are re-entrant corners against fixed features,
   under-resolved at 1.5 mm, and their stress ratio to the stage grid
   changes as the surface moves, so the retarget of §12 over- or
   under-corrects each round. Not yet tried: the stage on the check grid
   (1 mm); fillets on fixed features where they meet generated material.
10. **Without reinitialization the stage is not physically valid (item 7's
    result is wrong).** The fill $H(-\phi/w)$ assumes $|\nabla\phi| = 1$.
    Where the slope is $s$, the ramp is $w/s$ wide, and its partial
    material carries load in the model but is not in the solid
    $\{\phi \le 0\}$, which is what the part exports. The shape check reads
    the same field, so it does not see the difference. Measured by
    analysing a sharp copy of the zero level set: its signed distance from
    a sign grid at 0.1 mm (0.25 mm on the bracket), sampled. As a control,
    the sharp copy of an exact box beam reads −3.1% mass and +8% stress at
    1 mm.

    | Result | Slope at the surface, p5 / median / p95 | As returned, at 1 mm | Sharp copy, at 1 mm |
    |---|---|---|---|
    | Cantilever, item 7 ($h_s$ = 2 mm) | 0.11 / 0.27 / 0.84 | 2.388 g, 152.0 MPa | 2.289 g, **628 MPa** |
    | Bracket, item 9 ($h_s$ = 2.5 mm) | 0.45 / 0.89 / 1.11 | 79.83 g, 116.8 MPa | 79.81 g, 125.0 MPa |

    On the cantilever the optimizer thinned members below what the spline
    can hold as a distance (about $2h_s$) and let the widened ramp carry
    the load. On the bracket the members stayed thick and the result is
    sound, within the control's bias. So the failure depends on member size
    against $h_s$, and does not generalize. It also explains item 4:
    reinitialization snapped these ramps back to $w$, removing load-carrying
    material, hence the stress jumps. Reinitialization does not fix it
    either; it fights the optimizer every time. The candidate fix is the
    normalization of §7, $H(-\phi/(w|\nabla\phi|))$, in the stage and in the
    check, so that both read the zero level set at any slope.
11. **Normalized (2026-12-30).** The spline's value is divided by its slope
    (theory (11.11a)) in the stage, the check and the exported shape, with
    its exact gradient. Same cantilever, density design 8.9 g at 130 MPa,
    limit 150 MPa. "Body-fitted" is `jig.validate` at 1.25 mm, except where
    a finer voxel is named:

    | Run | Check, 1 mm | Sharp copy, 1 mm | Body-fitted |
    |---|---|---|---|
    | Before, stage 1 mm, 200 steps | 2.17 g, 151.6 MPa | 1.90 g, 1684 MPa | refused: in two pieces |
    | The same part, read by the new check | 1.96 g, 1683 MPa | 1.91 g, 1432 MPa | refused |
    | Stage 1 mm, 140 steps | 2.70 g, 152.5 MPa | 2.66 g, 168 MPa | 344 MPa |
    | ... reinitialized every 5 steps | 3.22 g, 151 MPa | 3.20 g, 156 MPa | 180-228 MPa |
    | Defaults: stage 1.5 mm, 3 check rounds | 7.36 g, 130 MPa | 7.28 g, 131 MPa | 130-136 MPa |

    So the check reads the solid, and what remains is resolution: judged on
    the grid it was optimized on, the stage finds members that grid
    under-reads (151 MPa at 1 mm, 426 MPa at 0.5 mm, for a run with
    `move=0.02`). Normalized, reinitialization no longer makes the stress
    jump by removing material the model relied on, but it did not
    help at the defaults: every 5 steps, no round passed (6.11 g, 306 MPa); every
    20, 7.43 g against 7.36 g. It stays off, which settles
    Decision 4. The bracket of item 9 has not been rerun.
12. **Minimum member thickness (2026-12-30).** Item 11's remaining gap is a
    neck: 0.05 mm thick in the design that read 151 MPa at 1 mm. The stage now
    holds members to `Process.min_thickness` and at least two of its voxels
    (theory (11.11c)), and its results agree between grids: 140 steps at 1 mm
    with a 2 mm minimum gave 2.94 g reading 150, 146 and 156 MPa at 1, 0.8
    and 0.625 mm, and 151 MPa body-fitted. Counting every exit from the
    material did not work: the walls of bolt holes, which the interfaces
    fix, and slanted edges at the design space's walls dominated, and mass
    crept up against limits nothing could meet. At the default 1.5 mm this
    10 mm deep part has a floor of about 162 MPa on the stage's grid,
    with or without the limit, so its rounds do not settle there.

## References

- N. P. van Dijk, K. Maute, M. Langelaar, F. van Keulen (2013). Level-set
  methods for structural topology optimization: a review. *Structural and
  Multidisciplinary Optimization* 48, 437–472.
- O. Sigmund, K. Maute (2013). Topology optimization approaches.
  *Structural and Multidisciplinary Optimization* 48, 1031–1055.
- Theory manual: §5 (model A), §8.3 and §8.7 (stress), §11 (density to
  shape), §12 (check and correct), §13.3 P1.
