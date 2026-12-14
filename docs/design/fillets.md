# Design: rolling-ball fillets (P8, item 4g)

Status: **accepted** (2026-12-13), with the proposed answer to all three
decisions in §6. Built for parametric blends the same day: theory §4,
`Ops.rolling_ball`, `tests/test_fillet.py`. Generated parts keep the
polynomial. All numbers are from the blend as built, unless marked
*prototype*.

P8 (theory §13.3) asked for a blend with a fixed, circular fillet radius, so
that the peak stress at a join converges under refinement. Item 4g of
[standardize.md](standardize.md) asked for a published blend to replace the
polynomial smooth minimum (4.1).

## 1. Findings

1. A rolling-ball blend does both jobs on joins that are sharp. It is a
   circular arc at any angle and stays a distance, and the peaks at two test
   joins stop climbing.
2. It shows **no clear gain** on the three generated parts tested. Their
   joins are already shallow, and some of their peaks are not at a join.

So P8's premise, that the join is a sharp edge, holds for parametric shapes
but not for these generated ones.

## 2. The blend

Rossignac & Requicha (1986, §2.5) define filleting a solid $S$ by $r$ as
growing it and then shrinking it:

$$
F_r(S) = (S \uparrow r) \downarrow r .
$$

In terms of distances, $\phi = r - \|\mathbf y - \mathbf x\|$, where
$\mathbf y$ is the nearest point to $\mathbf x$ at which a ball of radius $r$
clears every solid. Theory §4 gives the search for $\mathbf y$ and the
derivative.

**The formula first proposed here was wrong at flush faces.** It stopped
after one step of that search, which takes every face as flat and endless.
Where two solids share an end face, it bulged that face out, by up to
0.75 mm for $r = 8$ mm. Repeating the step removes the bulge.

**One search was not enough either.** The first version built searched once
per point and could stop at a longer way out than the shortest. Beside the
parametric bracket's arm, where only a few millimetres of plate are left, it
missed most of the fillet. The tests then in place did not see it; a
brute-force closing did. jig now searches from each nearby solid and keeps
the shortest result, and `test_fillet.py` covers that case.

Volume of an L of two boxes (6 mm thick, 20 mm deep) at 1 mm, against the
exact volume with a circular fillet:

| Blend | Polynomial, $k$ = blend | One step (*prototype*) | As built |
|---|---|---|---|
| 4 mm | +5.5% | +0.8% | +0.1% |
| 8 mm | +14.2% | +3.0% | +0.1% |

The polynomial is this far over because it moves flush faces out by $k/4$.

Fillet profile between two flat faces, for a 2 mm blend. The rolling ball
matches the arc to $10^{-6}$ mm at all five angles (`test_fillet.py`):

| Angle between normals | Polynomial: largest deviation from the arc | Polynomial: $\lvert\nabla\phi\rvert$ at mid-arc |
|---|---|---|
| 30° | 0.45 mm | 0.97 |
| 60° | 0.27 mm | 0.87 |
| 90° | 0.12 mm | 0.71 |
| 120° | 1.00 mm | 0.50 |
| 150° | 3.80 mm | 0.26 |

$\lvert\nabla\phi\rvert < 1$ is why blends read light (theory §13.2 item 13).

## 3. Sharp joins: the peak settles

Peak von Mises stress in MPa. "$h/2$" is the polynomial with $k = h/2$, as
in (11.2), $h$ being the voxel or tetrahedron size in each column.
Body-fitted values are averaged at the nodes, unaveraged in brackets.

**Stepped flat bar in tension** (20 mm to 10 mm wide, 3 mm thick, nominal
100 MPa):

| Check | Blend | Coarse | Medium | Fine |
|---|---|---|---|---|
| Body-fitted, 2 / 1 / 0.7 mm | $h/2$ | 182 (226) | 228 (280) | 303 (356) |
| | 2 mm fillet | 180 (212) | 194 (206) | 196 (206) |
| Voxel, 1 / 0.5 / 0.33 mm | $h/2$ | 246 | 319 | 403 |
| | 2 mm fillet | 223 | 201 | 222 |

Peterson's stress concentration factor for this bar is 2.09, or 209 MPa.
The fillet reads −6% averaged and −2% unaveraged at 0.7 mm. The
coefficients were written from memory: check them against the book before
this becomes a test. The voxel reading is bounded but still moves by 10%.

**Round strut, radius 4 mm, meeting a boss at 45°:**

| Check | Blend | Coarse → fine |
|---|---|---|
| Body-fitted, 2 / 1.4 / 1 / 0.7 mm | $h/2$ | 180 (186), 194 (213), 198 (221), 224 (257) |
| | 2 mm fillet | 179 (200), 195 (209), 207 (218), 208 (221) |
| Voxel, 2 / 1 / 0.67 mm | $h/2$ | 162, 223, 258 |
| | 2 mm fillet | 156, 216, 215 |

A voxel run at 0.7 mm, which does not divide the part's dimensions, read
237 MPa with the fillet.

**The parametric bracket** (8 mm blend, 1.5 mm grid, checked at 1 mm), before
and after the change. The strut's ends, which reached past the domain, were
trimmed at the same time:

| | Polynomial | Rolling ball |
|---|---|---|
| Initial peak | 181 MPa | 257 MPa |
| Optimum, 1 mm check | 114 g, 131 MPa, 0.392 mm | 119 g, 134 MPa, 0.373 mm |
| Peak on voxel grids, 2 to 0.7 mm | 121-140 MPa, scattered | 131-135 MPa, rising 3% |
| Body-fitted peak, 2 / 1.5 / 1 mm | not run | 119 / 118 / 117 MPa |
| Analysed mass against the mesh | −2.4% | −0.2% |

## 4. Generated parts: no clear gain

The saved shapes of the last example refresh, with only the blend changed.
Level and design are unchanged, so the mass moves slightly. Voxel check,
peak von Mises stress in MPa:

| Part | Blend | 2 mm | 1.25 mm | 1 mm | Mass, finest grid |
|---|---|---|---|---|---|
| Bracket, `--mount bolts` | today ($k$ = 1.25 mm) | 95 | 116 | 117 | 69.5 g |
| | 2 mm fillet | 100 | 107 | 118 | 69.4 g |
| | 3 mm fillet | 100 | 112 | 119 | 70.1 g |
| Bracket, default | today ($k$ = 1.25 mm) | 104 | 121 | 122 | 69.8 g |
| | 2 mm fillet | 116 | 115 | 125 | 69.7 g |
| | 3 mm fillet | 104 | 112 | 119 | 70.3 g |

| Part | Blend | 2 mm | 1.43 mm | Mass, finest grid |
|---|---|---|---|---|
| Motor mount, four cases | today ($k$ = 1.67 mm) | 106 | 110 | 184.6 g |
| | 2 mm fillet | 106 | 109 | 182.9 g |
| | 3 mm fillet | 107 | 115 | 184.0 g |

Here $k$ is stored in the shape and does not shrink with the check's voxel.
The motor mount was not checked at 1.1 mm: the run did not finish in half an
hour.

Why the fillet does little on the brackets:

- **The joins are shallow.** Near the joins the median angle between the
  normals is about 30°, and 95% are below 70°: the density filter has
  already blended material into the solids. At 30° a 2 mm ball fills a gap
  only about 0.07 mm deep.
- **Other peaks take over.** At 1 mm the bolted bracket's peak is out on a
  strut with all three blends, and reads 117 to 119 MPa.

**A side effect of today's blend:** where a generated face coincides with a
fixed solid's face, the polynomial moves the surface out by up to $k/4$
(0.26 mm on average here). The rolling ball adds nothing there.

## 5. What it costs

- **Time.** One analysis of the parametric bracket at 1.5 mm takes 34 s
  against 21 s with the polynomial; at 2.5 mm, 7.2 s against 2.9 s.
- **Derivatives are simple.** At the solution only the solids' own
  derivatives matter (the envelope theorem, (4.4)), not those of their
  normals. This removes the objection first raised here to using it in the
  shape stage. There, though, $\phi(\mathbf x)$ would depend on
  $\phi_{\text{gen}}$ at the ball's centre $\mathbf y$, not at $\mathbf x$, so
  (11.9) would need a second set of sample points.
- **Old files.** JSON saved before the change has no `method` field and
  loads with the polynomial, so saved parts keep their shape.

## 6. Decisions

- **D1. Parametric blends switch to the rolling ball: yes.** `blend` is the
  fillet radius in mm. The polynomial's effective radius depended on the
  angle: at 90°, $k$ has the depth of $r = 0.85k$; at 30°, of $r \approx 7k$.
  The parametric bracket's strut meets its arm at a shallow angle, so there
  its 8 mm blend used to be a far larger fillet.
- **D2. Generated parts switch as well: not yet.** No clear gain on three
  parts.
- **D3. Restate P8 for generated parts: yes.** The open problem there is
  the roughness of the generated surface, which the shape stage addresses
  ([shape-stage.md](shape-stage.md)), rather than the radius of the join.

## References

- Rossignac, J. R., Requicha, A. A. G. (1986). Offsetting operations in
  solid modelling. *Computer Aided Geometric Design* 3, 129–148.
- Yuille, A. L., Rangarajan, A. (2003). The concave-convex procedure.
  *Neural Computation* 15, 915–936.
- Peterson's stress concentration factors, stepped flat bar with shoulder
  fillets in tension (edition and chart to be confirmed).
