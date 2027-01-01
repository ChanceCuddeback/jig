# Jig theory manual: the mathematics of generative design

**Version:** describes jig 0.2.0. **Status:** living document. When the
code's mathematics changes, change this document in the same commit.

**Scope.** This manual states, in one notation, every mathematical model that
`jig.generate` and the analyses it relies on use:

- the elasticity problem and its voxel discretization;
- the two material models: finite cell for explicit shapes, SIMP for density fields;
- the responses and their sensitivities;
- density filtering, projection and continuation;
- the optimizer (MMA);
- the stress constraint machinery;
- the conversion of a density field into a shape;
- the shape check-and-correct loop.

It also records what each model is known to get right, what it does not, and
which open problems remain (§13).

**Conventions.** The notation follows the topology optimization literature
where a convention exists. The main sources are:

- Bendsøe & Sigmund (2003) for SIMP;
- Wang, Lazarov & Sigmund (2011) for filtering and projection;
- Le et al. (2010) for stress aggregation;
- Svanberg (1987, 2007) for MMA;
- Parvizian, Düster & Rank (2007) and Schillinger & Ruess (2015) for the
  finite cell method.

Where the code departs from a convention, the departure is stated. §14 maps
each symbol to its identifier in the code.

---

## Contents

1. [Notation](#1-notation)
2. [Problem statements](#2-problem-statements)
3. [Linear elasticity and its discretization](#3-linear-elasticity-and-its-discretization)
4. [Geometry: signed distance functions](#4-geometry-signed-distance-functions)
5. [Material model A: finite cell method for explicit shapes](#5-material-model-a-finite-cell-method-for-explicit-shapes)
6. [Material model B: SIMP for density fields](#6-material-model-b-simp-for-density-fields)
7. [Responses and sensitivities](#7-responses-and-sensitivities)
8. [Stress: aggregation, relaxation, normalization, recovery](#8-stress-aggregation-relaxation-normalization-recovery)
9. [Design parametrization for generation: interfaces, filter, projection](#9-design-parametrization-for-generation-interfaces-filter-projection)
10. [Optimizers](#10-optimizers)
11. [From density to shape](#11-from-density-to-shape)
12. [Check and correct: closing the model-to-shape gap](#12-check-and-correct-closing-the-model-to-shape-gap)
13. [Verification status and open problems](#13-verification-status-and-open-problems)
14. [Symbol-to-code map](#14-symbol-to-code-map)
15. [References](#15-references)

---

## 1. Notation

Scalars are italic ($E$, $h$). Vectors and matrices over degrees of freedom
(DOFs) or elements are bold ($\mathbf u$, $\mathbf K$, $\boldsymbol\rho$).
A subscript $e$ denotes an element-level quantity ($\mathbf u_e \in \mathbb
R^{24}$, $\rho_e$). Units are mm, N, MPa and kg/m³ throughout.

| Symbol | Meaning |
|---|---|
| $D \subset \mathbb R^3$ | Analysis domain, an axis-aligned box (`Domain`) |
| $\Omega(\boldsymbol\theta) \subseteq D$ | The part (material region) |
| $\Gamma_D,\ \Gamma_N$ | Supported and loaded boundary regions |
| $h$ | Voxel edge length; elements are cubes of side $h$ |
| $N_e,\ N_n$ | Number of elements and nodes of the voxel grid |
| $n_{\text{dof}} = 3N_n$ | Number of displacement DOFs |
| $\mathbf u,\ \mathbf f$ | Global displacement and load vectors |
| $\ell,\ n_\ell$ | Load case index and number of load cases; $\mathbf u^{(\ell)},\ \mathbf f^{(\ell)}$ per case (§3.7) |
| $\mathcal L_R$ | The load cases a response $R$ reads (§3.7) |
| $\mathbf F,\ \boldsymbol{\mathcal M},\ \mathbf x_p$ | A load's total force, moment and point of application (§3.4) |
| $N_\Gamma,\ \bar{\mathbf x}_\Gamma,\ \mathbf r_a,\ \mathbf J_\Gamma$ | A load region's node count, node centroid, node offsets from it, and polar inertia tensor (3.4a) |
| $\bar{\mathbf u}_\Gamma,\ \boldsymbol\vartheta_\Gamma$ | A region's mean displacement and least-squares rotation (7.3a) |
| $T_\Gamma,\ \boldsymbol\gamma,\ \mathbf x_c,\ T_0$ | Reaction a region's supports take (force or moment), its DOF weights, the moment axis's point, and a constant added to it (7.5) |
| $k_{\Gamma,i},\ \mathbf k_s,\ \mathbf K_s$ | A spring support's total stiffness along axis $i$, every DOF's spring stiffness, and $\operatorname{diag}(\mathbf k_s)$ (3.4b) |
| $F_{\text{pre}},\ \hat{\mathbf n}$ | A screw's or bolt's preload, and a heat-set insert's axis (§9.1) |
| $k_b,\ E_{\text{bolt}},\ \Phi,\ F_A$ | A bolt's axial stiffness and modulus, the joint's load factor, and the load pulling the joint apart (§9.1) |
| $d_n,\ d_3,\ A_N,\ A_3,\ A_s$; $L_{\text{grip}},\ l_{\text{head}},\ l_{\text{end}}$ | A bolt's nominal and minor diameters, their areas, its stress area; clamp length and head and nut substitute lengths (9.1a) |
| $\chi,\ S_{\text F},\ \mu_{\text f}$ | Fraction of the preload left after creep, a joint's safety factor, friction of the part on the wall (§9.1) |
| $\Delta T_i,\ \Delta F_i,\ \mathbf F_{\parallel i},\ M_{\perp i},\ \pi_i$ | What the load adds to bolt $i$'s tension and takes off its clamp force, its face's shear and moment, and its preload over the mean (§9.1) |
| $p_i,\ A_{\text{bear}},\ \sigma_i,\ \sigma_{\text{proof}},\ L_{\text{boss}}$ | Mean pressure under a head, its annulus, a bolt's mean stress, the proof stress, the boss's depth (9.1b) |
| $F_{\text{need}}$; $\dot{\mathbf x},\ \dot\vartheta,\ \bar v_i,\ a_i,\ b_i$ | Least preload that holds the joint; its slipping motion, and the mean, centre and rim speeds of face $i$'s bore edge (9.1c)–(9.1e) |
| $\tilde{\mathbf K},\ \mathcal H$ | Full stiffness matrix with no supports applied, and the set of held DOFs (7.5) |
| $d_{\text{cl}},\ d_{\text{head}},\ d_{\text{bear}},\ d_{\text{tool}}$ | A bolt's clearance hole, head, bearing (head or washer) and tool diameters (§9.1) |
| $t_{\text{boss}},\ t_{\text{seat}}$ | Boss wall round the clearance hole, and least margin round the bearing face (§9.1) |
| $\mathbf K$ | Global stiffness matrix (free-free block after constraints) |
| $\mathbf L,\ \hat{\mathbf L}$ | Cholesky factor of $\mathbf K_{ff}$, in double and in single precision (§3.6) |
| $\mathbf D_0 = E_0 \hat{\mathbf D}$ | Elasticity matrix (Voigt, grid axes), $E_0$ reference modulus, $\hat{\mathbf D}$ unit elasticity |
| $\nu$ | Poisson's ratio of an isotropic material |
| $E_k,\ \nu_{kl},\ G_{kl}$ | Orthotropic moduli and Poisson's ratios in material axes $k, l \in \{1,2,3\}$ (§3.1) |
| $\mathbf C$ | Compliance matrix in material axes |
| $\boldsymbol\Pi$ | Re-indexing of a Voigt matrix from material to grid axes (§3.1) |
| $\mathbf B(\boldsymbol\xi)$ | Strain–displacement matrix at natural point $\boldsymbol\xi \in [-1,1]^3$ |
| $\mathbf V$ | Von Mises quadratic form, $\sigma_{\text{vm}}^2 = \boldsymbol\sigma^{\mathsf T}\mathbf V\boldsymbol\sigma$ |
| $X_k,\ X_{kl}$ | Strengths: uniaxial along material axis $k$ (tension; both senses if symmetric), shear in plane $kl$ |
| $X_k^{\text{c}}$ | Compressive strength along material axis $k$ (magnitude); $X_k^{\text{c}} = X_k$ if not given |
| $\mathbf T$ | Diagonal strength scaling of the failure index (§8.1) |
| $\mathbf Y,\ \mathbf w,\ \sigma^{\text{fi}}$ | Failure index: quadratic form, linear term (Tsai–Wu, §8.1) and value |
| $\mathbf M,\ \mathbf m,\ \sigma^{\text{m}}$ | A response's stress measure: quadratic form, linear term and value (8.1): $(\mathbf V, \mathbf 0)$ or $(\mathbf Y, \mathbf w)$ |
| $\phi(\mathbf x;\boldsymbol\theta)$ | Signed distance function (SDF), negative inside $\Omega$ |
| $\boldsymbol\theta \in \mathbb R^{n_\theta}$ | CAD design parameters (parametric studies) |
| $n_c$ | Finite-cell sub-cells per voxel edge; $Q = n_c^3$ sub-cells per element |
| $k \in \{1,\dots,Q\}$ | Sub-cell index; $\boldsymbol\xi_k$ sub-cell centre, $\mathbf x_{ek}$ its position in element $e$ |
| $\alpha_{ek}$ | Fill (inside-ness) of sub-cell $k$ of element $e$ |
| $\phi_I,\ \beta_{ek},\ m$; $\beta_e,\ m_e$ | An inclusion's SDF, fill and stiffness weight $E_I/E_0$; their element means (§5.5, (6.3)) |
| $\alpha^{\text{p}}_{ek}$ | The part's fill outside the inclusions, $\min(\alpha_{ek}, 1-\beta_{ek})$ (5.6) |
| $\boldsymbol\rho \in [0,1]^{n}$ | Design variables, one per free voxel (generation) |
| $\tilde{\boldsymbol\rho}$ | Filtered density |
| $\bar{\boldsymbol\rho}$ | Physical (projected) density |
| $r$ | Filter radius |
| $r_b$; $\mathbf n_i,\ \lambda_i,\ u_i,\ \mathbf G$ | Radius of the ball that rolls a fillet; normals, multipliers, clearances and normals' Gram matrix of its search (§4) |
| $\beta,\ \eta$ | Projection sharpness and threshold ($\eta = 1/2$) |
| $p$ | SIMP penalization exponent ($p = 3$) |
| $E_{\min}$ | Void stiffness, $E_{\min} = \epsilon E_0$, $\epsilon = 10^{-6}$ |
| $q$ | Stress relaxation exponent ($q = 1/2$) |
| $P$ | P-norm exponent of the stress aggregate ($P = 8$) |
| $c$ | Stress normalization factor (adaptive) |
| $\kappa_e \in \{0,1\}$ | Stress mask: whether element $e$ counts in a stress response |
| $\mathcal B_e,\ \mathbf n_e$; $\mathbf u'$ | Well-filled elements under a sliver's surface and its outward normal; the displacement it is read from (§8.7) |
| $g_i,\ \bar g_i$ | Constraint response $i$ and its limit |
| $\hat g_i$ | Internal target the density model aims at (§12) |
| $\sigma_i,\ v_i,\ \bar s_i$ | Constraint $i$'s sense ($+1$ for $\le$, $-1$ for $\ge$), its violation (§12.2) and its scale (10.0) |
| $\lambda$ | Adjoint vector |
| $\tau$ | Iso-level at which a density field is cut into a shape |
| $h_m$ | Sampling spacing of a realized mesh (`resolution`, §11.1) |
| $h_t,\ \delta_w,\ \vartheta_f$ | Body-fitted check (§11.3): target tetrahedron edge (`size`), fTetWild's envelope, feature angle |
| $L_1..L_4$; $N_a$ | Volume coordinates of a tetrahedron; its quadratic shape functions (11.12) |
| $\bar{\boldsymbol\sigma}_a,\ E_a$ | Averaged nodal stress at node $a$, and the elements sharing it (11.16) |
| $\mathbf K_\sigma,\ \lambda_b,\ \mu_b$ | Geometric stiffness of a case's stress, its buckling factor and $1/\lambda_b$ (§11.4) |
| $B_3,\ h_s,\ \varphi_{\mathbf m}$ | Shape stage (§11.2): cubic B-spline, coefficient spacing, coefficient at node $\mathbf m$ |
| $\mathbf B_s$ | The spline's basis at the sub-cell centres, (11.11) |
| $\phi'_{ek}$ | Derivative of the composed SDF with respect to the spline at sample $(e,k)$ (11.9) |
| $\lambda_{\text{oc}},\ \zeta$ | Optimality-criteria multiplier and damping exponent (§10.3) |
| $\varrho_i$ | GCMMA's conservatism weight for function $i$ (Svanberg's $\rho_i$, §10.4) |
| $\Theta(\mathbf x),\ \boldsymbol\Theta$; $\Theta_0$ | Temperature (°C) and its nodal values; the stress-free temperature (§3.8, §7.6) |
| $\mathbf k = k_0\hat{\mathbf k}$ | Conductivity matrix (diagonal in grid axes), its largest entry $k_0$ and unit matrix (3.8) |
| $\mathbf K_\Theta,\ \hat{\mathbf G}_k,\ s^\Theta_{ek}$ | Global conduction matrix, its sub-cell basis and its weights (3.9) |
| $\mathbf q,\ \mathbf C_\Theta,\ \Theta_\infty,\ h_\infty$ | Nodal heat input, nodal film conductances (diagonal), ambient temperature, film coefficient (3.9) |
| $\boldsymbol\alpha_T$ | Thermal expansion coefficients as a Voigt strain per kelvin (the fills $\alpha_{ek}$ are unrelated) |
| $\mathbf f_\Theta,\ \mathbf g_{ka}$ | Load of thermal strain, and its basis: the load per kelvin of node $a$ over sub-cell $k$ (7.6a) |
| $\mathbf X_s,\ \boldsymbol\Psi$ | A physics' states and the material fields, where physics are chained (§7.8) |
| $A_{ek},\ \mathbf A_{ek}$ | Area of the part's own surface in sub-cell $(e,k)$, and the same as a vector into the material (§5.6) |
| $\Delta_{\mathbf c},\ \hat\alpha$ | Jump of the fill across sub-cell corner $\mathbf c$ (a vector); the fill of any material, $\alpha^{\text{p}} + \beta$ (5.7) |
| $p_\Gamma,\ \mathbf f_\Gamma,\ C_p$ | Pressure on the surface, its nodal forces, pressure coefficient (3.10) |
| $\phi_O,\ \hat{\mathbf n}_j,\ \delta_j,\ A_j,\ \mathbf N_j$ | An obstacle's SDF; at contact point $j$ its normal, the gap, the area and the interpolation of the displacement (3.11) |
| $p^{\text c}_j,\ \mathbf t_j,\ \mathbf t^*_j$; $k_{\text n},\ k_{\text t},\ k_O$; $\mathbf c$ | Contact pressure, traction on the part and trial shear; penalty, stick and obstacle stiffness; the contacts' nodal forces (3.12) |
| $\mathbf u^0,\ \mathbf f_{\text{pre}},\ \boldsymbol\lambda^0$ | Displacements once the bolts are tightened, the preload's nodal forces, and that state's adjoint (3.13), (3.15) |
| $\mathbf C,\ \mathbf C_{\text f},\ \mathbf P_{\text f},\ S$ | The contacts' stiffness, the one in the factored matrix, that matrix, and the unknowns that touch (3.14) |
| $\mathbf u_1, \mathbf u_2$; $\mathbf N_{j1}, \mathbf N_{j2}$ | Displacements of the part and of another elastic body, and their interpolations at contact point $j$ (3.17) |
| $e_b, \ \mathbf K_b, \ \bar{\mathbf w}_1, \bar{\mathbf w}_2$ | Stretch and stiffness of a bolt between two bodies, and the shares of its seats (3.18) |
| $\varphi(\Theta)$ | Fraction of the strength left at temperature $\Theta$ (§8.8) |
| $\hat{\mathbf b},\ \psi_{\text{oh}}$ | Build direction of a print; overhang angle of a surface, from the vertical (9.5) |
| $\xi_e,\ s_e,\ \mathcal N_e$ | Printed density of a voxel, how well it is held up, and the five voxels that hold it up (§9.6; unrelated to the natural coordinates $\boldsymbol\xi$) |
| $P_\xi,\ Q_\xi,\ c_\xi$ | Constants of the AM filter's smooth maximum and minimum (9.6), (9.7) |
| $\mathbf R_{mc},\ \mathbf P_{mc},\ \mathbf J,\ \mathbf r_m,\ \kappa_{\text m}$ | Mount $m$'s reaction in case $c$, and in an evenly stiff group; the group's inertia, the mount's place from its centre, and the least share (9.1f) |
| $\Delta_i,\ t$ | Error of a voxel check's value of $g_i$, and the least thickness of the part's members (12.4) |
| $\mathcal S_\downarrow,\ U$ | Required solids that generated material has to hold up, and their shortfall (9.9) |

---

## 2. Problem statements

Jig solves two families of design problems on one analysis core.

### 2.1 Parametric shape optimization (`jig.optimize`)

Given a CAD shape $\Omega(\boldsymbol\theta)$ defined by its SDF, with box
bounds $\boldsymbol\theta^{\min} \le \boldsymbol\theta \le \boldsymbol\theta^{\max}$:

$$
\begin{aligned}
\min_{\boldsymbol\theta}\quad & f\big(\mathbf u(\boldsymbol\theta),\boldsymbol\theta\big)\\
\text{s.t.}\quad & g_i\big(\mathbf u(\boldsymbol\theta),\boldsymbol\theta\big) \le \bar g_i,\quad i=1,\dots,m,\\
& \mathbf K(\boldsymbol\theta)\,\mathbf u(\boldsymbol\theta) = \mathbf f,\\
& \boldsymbol\theta^{\min} \le \boldsymbol\theta \le \boldsymbol\theta^{\max}.
\end{aligned}
\tag{2.1}
$$

$n_\theta$ is small ($\lesssim 50$). The stiffness comes from material model A
(§5).

### 2.2 Requirements-driven generation (`jig.generate`)

A `Part` gives:

- the domain $D$;
- the interfaces, which fix some voxels solid ($\mathcal S$) and some void ($\mathcal V$);
- the material, loads and supports;
- an objective and constraints.

The design is one density variable per free voxel,
$\mathcal F = \{1..N_e\} \setminus (\mathcal S \cup \mathcal V)$, $n = |\mathcal F|$:

$$
\begin{aligned}
\min_{\boldsymbol\rho \in [0,1]^n}\quad & f\big(\bar{\boldsymbol\rho}(\boldsymbol\rho)\big)\\
\text{s.t.}\quad & g_i\big(\bar{\boldsymbol\rho}(\boldsymbol\rho)\big) \le \hat g_i,\quad i=1,\dots,m,\\
& \mathbf K(\bar{\boldsymbol\rho})\,\mathbf u = \mathbf f.
\end{aligned}
\tag{2.2}
$$

The stiffness comes from material model B (§6). The map
$\boldsymbol\rho \mapsto \bar{\boldsymbol\rho}$ is the filter and projection
chain of §9. The targets $\hat g_i$ start at the user's limits $\bar g_i$.
They are then moved by the check-and-correct loop (§12), so that the
*extracted shape* $\Omega_\tau(\tilde{\boldsymbol\rho})$ (§11), analysed with
model A, satisfies the user's limits:

$$
g_i^{A}\big(\Omega_\tau(\tilde{\boldsymbol\rho})\big) \le \bar g_i\ (1 + t_{\text{check}}),\qquad t_{\text{check}} = 0.02 .
\tag{2.3}
$$

The constraints the user wrote are never changed; only the internal targets
$\hat g_i$ are.

The relation between (2.2) and (2.3) is the central modelling issue of the
generative tool:

- (2.2) is the problem the optimizer can differentiate;
- (2.3) is the statement about the part.

§12 is the bridge between them.

---

## 3. Linear elasticity and its discretization

### 3.1 Continuous problem

Small-strain linear elasticity, static, solved once per load case (§3.7)
on the same supports. The material is
isotropic or orthotropic with its axes along the grid axes (below). Find
$\mathbf u \in \mathcal U = \{\mathbf v \in H^1(D)^3 : \mathbf v = 0 \text{ on } \Gamma_D\}$
such that

$$
a(\mathbf u, \mathbf v) = \ell(\mathbf v)\quad\forall\,\mathbf v \in \mathcal U,
\qquad
a(\mathbf u,\mathbf v) = \int_D E(\mathbf x)\, \boldsymbol\varepsilon(\mathbf v)^{\mathsf T}\hat{\mathbf D}\,\boldsymbol\varepsilon(\mathbf u)\,\mathrm d\mathbf x,
\qquad
\ell(\mathbf v) = \int_{\Gamma_N} \mathbf t\cdot\mathbf v\,\mathrm dS .
\tag{3.1}
$$

The geometry enters only through the modulus field $E(\mathbf x)$. In the
fictitious-domain (immersed) setting this field is $E_0$ in $\Omega$ and
$E_{\min}$ in $D \setminus \Omega$. Jig never meshes $\Omega$.

**Voigt convention.** Strain and stress are ordered
$[xx,\ yy,\ zz,\ yz,\ xz,\ xy]$ with *engineering* shear strains
($\gamma_{yz} = 2\varepsilon_{yz}$). Then

$$
\hat{\mathbf D} = \frac{1}{(1+\nu)(1-2\nu)}
\begin{bmatrix}
1-\nu & \nu & \nu & & & \\
\nu & 1-\nu & \nu & & & \\
\nu & \nu & 1-\nu & & & \\
& & & \tfrac{1-2\nu}{2} & & \\
& & & & \tfrac{1-2\nu}{2} & \\
& & & & & \tfrac{1-2\nu}{2}
\end{bmatrix},
\qquad
\mathbf V = \begin{bmatrix}
1 & -\tfrac12 & -\tfrac12 & & & \\
-\tfrac12 & 1 & -\tfrac12 & & & \\
-\tfrac12 & -\tfrac12 & 1 & & & \\
& & & 3 & & \\ & & & & 3 & \\ & & & & & 3
\end{bmatrix}.
\tag{3.2}
$$

$\mathbf D_0 = E_0\hat{\mathbf D}$ and
$\sigma_{\text{vm}}(\boldsymbol\sigma) = \sqrt{\boldsymbol\sigma^{\mathsf T}\mathbf V\boldsymbol\sigma}$.
For an isotropic material (`Material`) $E_0$ is Young's modulus and
$\hat{\mathbf D}$ is the matrix in (3.2).

**Orthotropic material** (`OrthotropicMaterial`). Material axes $1, 2, 3$
carry the moduli $E_k$, shear moduli $G_{kl}$ and Poisson's ratios
$\nu_{kl}$, with $\nu_{kl}$ the contraction along $l$ under uniaxial stress
along $k$ ($\varepsilon_l = -\nu_{kl}\sigma_k/E_k$). In material Voigt order
$[11, 22, 33, 23, 13, 12]$ the compliance is

$$
\mathbf C = \begin{bmatrix}
\frac1{E_1} & -\frac{\nu_{12}}{E_1} & -\frac{\nu_{13}}{E_1} & & & \\
-\frac{\nu_{12}}{E_1} & \frac1{E_2} & -\frac{\nu_{23}}{E_2} & & & \\
-\frac{\nu_{13}}{E_1} & -\frac{\nu_{23}}{E_2} & \frac1{E_3} & & & \\
& & & \frac1{G_{23}} & & \\
& & & & \frac1{G_{13}} & \\
& & & & & \frac1{G_{12}}
\end{bmatrix},
\qquad
E_0 = \max_k E_k,
\qquad
\hat{\mathbf D} = \boldsymbol\Pi\big[(E_0\mathbf C)^{-1}\big] .
\tag{3.2a}
$$

Nine constants; the reciprocal ratios follow from the symmetry of
$\mathbf C$ ($\nu_{lk}/E_l = \nu_{kl}/E_k$). The material is refused unless
$\mathbf C$ is positive definite, which needs among others
$\nu_{kl}^2 < E_k/E_l$. Transverse isotropy about axis 3 is the special case
$E_1 = E_2$, $\nu_{13} = \nu_{23}$, $G_{13} = G_{23}$,
$G_{12} = E_1/(2(1+\nu_{12}))$, and isotropy the case of equal constants with
$G = E/(2(1+\nu))$, which reproduces (3.2) exactly.

The axes lie along grid axes: `axes` names the grid axis of material
axes 1, 2, 3, any of the six permutations of $xyz$. $\boldsymbol\Pi$ moves
each entry of a Voigt matrix from its material index to its grid index:
normal component $k$ to the grid axis of $k$, shear $kl$ to the shear of
the grid plane holding axes $k$ and $l$. A permutation of the axes moves
entries without changing their sign, so $\boldsymbol\Pi$ is exact, and
$\hat{\mathbf D}$ has no coupling between normal stress and shear in grid
axes. For a planar FFF print the convention is axis 1 along the rasters,
2 across them in the layer, 3 the build direction
(`OrthotropicMaterial.oriented(raster, build)`).

Nothing after (3.2a) depends on the material model: §3.3 onward sees only
$E_0$ and $\hat{\mathbf K}_k$, built from $\hat{\mathbf D}$
(`ElasticMaterial.elasticity`).

### 3.2 Voxel grid and the trilinear hexahedron

$D$ is covered by $n_x \times n_y \times n_z$ cubes of side $h$. The grid
starts at the domain's lower corner and may overshoot the upper corner by
less than one voxel. Each element is an 8-node trilinear hexahedron
($Q_1$). In natural coordinates $\boldsymbol\xi \in [-1,1]^3$, with node
$a$ at $\hat{\boldsymbol\xi}_a \in \{-1,1\}^3$:

$$
N_a(\boldsymbol\xi) = \tfrac18 \prod_{j=1}^3 \big(1 + \hat\xi_{a,j}\,\xi_j\big),
\qquad
\frac{\partial N_a}{\partial x_j} = \frac{2}{h}\,\frac{\partial N_a}{\partial \xi_j},
\qquad
\det\mathbf J = (h/2)^3 .
\tag{3.3}
$$

$\mathbf B(\boldsymbol\xi) \in \mathbb R^{6\times 24}$ maps the element DOFs
$\mathbf u_e$ to Voigt strain, and the stress at a point is
$\boldsymbol\sigma = \mathbf D_0 \mathbf B(\boldsymbol\xi)\mathbf u_e$.
The unit-modulus element stiffness is

$$
\hat{\mathbf K}^0 = \int_{[-1,1]^3} \mathbf B^{\mathsf T}\hat{\mathbf D}\mathbf B\ \det\mathbf J\ \mathrm d\boldsymbol\xi ,
\tag{3.4}
$$

integrated with $2\times2\times2$ Gauss points. Every element is the same
cube, so $\hat{\mathbf K}^0$ is computed once.

### 3.3 Stiffness as a weighted basis

Both material models (§5, §6) write each element's stiffness as a weighted
sum of fixed unit-modulus basis matrices:

$$
\mathbf K_e = E_0 \sum_{k=1}^{Q} s_{ek}\,\hat{\mathbf K}_k ,
\qquad
\mathbf K = \mathop{\mathsf A}_{e=1}^{N_e} \mathbf K_e .
\tag{3.5}
$$

Here $\mathsf A$ is standard assembly. Model B is the case $Q = 1$,
$\hat{\mathbf K}_1 = \hat{\mathbf K}^0$. Model A uses the finite-cell basis
of §5. Because the weights $s_{ek}$ enter linearly,

$$
\frac{\partial \mathbf K}{\partial s_{ek}} = E_0\,\mathsf A_e\big(\hat{\mathbf K}_k\big),
\qquad
\mathbf a^{\mathsf T}\frac{\partial\mathbf K}{\partial s_{ek}}\mathbf b = E_0\,\mathbf a_e^{\mathsf T}\hat{\mathbf K}_k\mathbf b_e .
\tag{3.6}
$$

This one contraction (`LinearElastic.contract`) is all the physics needed
for every sensitivity in §7.

### 3.4 Boundary conditions

- **Supports** (`Fixed`) set the selected DOFs of every grid node inside a
  support region's selector shape to zero (homogeneous Dirichlet). They
  must stop every rigid motion, or $\mathbf K_{ff}$ is singular. A rigid
  motion $(\mathbf t, \boldsymbol\omega)$ moves node $a$ by
  $\mathbf t + \boldsymbol\omega\times(\mathbf x_a - \bar{\mathbf x})$, with
  $\bar{\mathbf x}$ the centroid of the held nodes. Stack that component for
  each held DOF into a matrix $\mathbf R$ ($n_\text{held}\times 6$, the
  rotation columns scaled by the nodes' extent). The supports stop every
  rigid motion exactly when $\operatorname{rank}\mathbf R = 6$; the
  symmetry plane's held normal DOFs count. Analysis refuses a lower rank,
  and names the free motions from the null space of $\mathbf R$: a slide
  along an axis, or a turn about some axis parallel to one. Without the
  check, PARDISO fails on the singular matrix, and SuperLU without pivoting
  returns finite numbers that are wrong.
- **Springs** (`Spring`) tie a region's nodes to the ground. A total
  stiffness $k_i$ along axis $i$ (N/mm) is spread evenly, as a `Force` is,
  so node $a$ takes $k_i/N_\Gamma$ and the solved system is

$$
\big(\mathbf K + \mathbf K_s\big)_{ff}\,\mathbf u_f = \mathbf f_f,
\qquad
\mathbf K_s = \operatorname{diag}(\mathbf k_s),
\quad
(\mathbf k_s)_{3a+i} = \sum_{\Gamma \ni a} k_{\Gamma,i}\,w_a .
\tag{3.4b}
$$

  $w_a$ are the shares of §3.5 ($1/N_\Gamma$ without symmetry), so a rigid
  translation $\mathbf d$ of the region takes a force $k_i d_i$ along each
  axis. $\mathbf K_s$ does not depend on the design. It adds to diagonal
  entries $\mathbf K_{ff}$ already has, so the sparsity pattern is
  unchanged. Spring DOFs stop rigid motions as held DOFs do: they join
  $\mathbf R$ in the rank check. A spring is linear: it pulls as well as it
  pushes.
- **Loads** (`Force`) spread a total force $\mathbf F$ evenly over the
  $N_\Gamma$ nodes of the region, $\mathbf f_a = \mathbf F / N_\Gamma$, which
  pulls through the nodes' centroid. Where that is off the line through the
  region's own by more than $0.02h$, the force is applied as a remote load
  (3.4a) at the region's centroid instead. The centroid is that of the
  region inside $D$, by quadrature with the fill (5.2) at $h/6$; across a
  face's one layer of nodes the nodes' position is kept. Uncorrected, a 10
  mm round bar pulled at up to 0.35 mm off its axis read 11 to 26% too much
  peak stress. Too few nodes to carry the moment are reported.
- **Remote loads** (`RemoteLoad`) apply a force $\mathbf F$ and a moment
  $\boldsymbol{\mathcal M}$ at a point $\mathbf x_p$, which need not lie on
  the part. The region's nodes carry them by the equal-weight form of the
  RBE3 interpolation element (MSC Nastran): with $\bar{\mathbf x}_\Gamma$
  the nodes' centroid and $\mathbf r_a = \mathbf x_a - \bar{\mathbf x}_\Gamma$,

$$
\mathbf f_a = \frac{1}{N_\Gamma}\Big(\mathbf F + \big(\mathbf J_\Gamma^{-1}\bar{\boldsymbol{\mathcal M}}\big)\times\mathbf r_a\Big),
\qquad
\bar{\boldsymbol{\mathcal M}} = \boldsymbol{\mathcal M} + (\mathbf x_p - \bar{\mathbf x}_\Gamma)\times\mathbf F,
\qquad
\mathbf J_\Gamma = \frac{1}{N_\Gamma}\sum_a \big(\lvert\mathbf r_a\rvert^2\mathbf I - \mathbf r_a\mathbf r_a^{\mathsf T}\big).
\tag{3.4a}
$$

  $\bar{\boldsymbol{\mathcal M}}$ is the moment moved to the centroid and
  $\mathbf J_\Gamma$ the nodes' polar inertia tensor. Because
  $\sum_a \mathbf r_a = \mathbf 0$ and
  $\sum_a \mathbf r_a \times (\mathbf a \times \mathbf r_a) = N_\Gamma\mathbf J_\Gamma\mathbf a$,
  the nodal forces add up to $\mathbf F$ and their moment about
  $\mathbf x_p$ is $\boldsymbol{\mathcal M}$, exactly. Each node takes an even
  share of the force plus a share of the moment that grows linearly with
  its distance from the centroid. $\mathbf J_\Gamma$ is singular only for
  nodes on a line, which cannot carry a moment along it; such a load is
  refused. Without a moment, and with $\mathbf x_p = \bar{\mathbf x}_\Gamma$,
  (3.4a) is the even spread of a `Force`.

These are nodal, not consistent, traction loads. All three are
idealizations with singular stress at the region's edge (§8.5).

**Region selection.** A region selects the nodes $\mathbf x_a$ with
$\phi_{\text{sel}}(\mathbf x_a) \le 10^{-6} + 0.01h$. If none qualify, the
tolerance falls back to the nearest node layer within $h/2$: with $d$ the
smallest $\phi_{\text{sel}}$ over the nodes, the region selects every node
with $\phi_{\text{sel}} \le d + 0.01h$, so two layers that are within
$0.01h$ of equally near are both taken. A `Fixed` support keeps one of the
two (`held_nodes`) where the region is thin, $d > 0.375h$: holding both
stops the part from turning about the region, which bent the four-point beam
(§13.1) 22% and 44% too little at $h$ = 2 and 3.33 mm. A support moved by
more than $0.1h$ is reported. With symmetry (§3.5), this
fallback searches both halves together. (`Discretization._select`,
`tests/test_regions.py`.) The selection is made once, before the design
moves, and so are the `within` masks (§8.2) and the inclusion fills (§5.5).
None of them may depend on a design parameter: the node set would jump as
the region crossed a layer, and has no derivative. A study where one does
is refused (`placing_params`).

### 3.5 Mirror symmetry

With `Domain(symmetry="y")`, only the half $y \ge y_0$ (the domain's
mid-plane) is discretized. A model qualifies only if it is symmetric: the
loads and the supports, taken as wholes, must equal their mirror images.
This is verified, not assumed; a non-symmetric model is refused. The
material is always symmetric about the plane: it is isotropic, or
orthotropic with axes along the grid axes (§3.1), whose $\hat{\mathbf D}$
and $\mathbf Y$ have no normal–shear coupling, and whose Tsai–Wu linear term
$\mathbf w$ (8.1b) acts on normal stress only, which the mirror leaves
unchanged. A material rotated off the
grid axes would break this and would have to be refused (§13.3, P7). The reduced
problem then holds:

- **Plane condition:** $u_y = 0$ on the plane $y = y_0$.
- **Load shares:** a region with $N_\Gamma^{\text{full}}$ nodes over the
  *whole* part puts $\mathbf F\,w_a$ on each analysed node $a$, with
  $w_a = \tfrac12 / N_\Gamma^{\text{full}}$ on the plane and
  $1/N_\Gamma^{\text{full}}$ off it. The half-model therefore carries
  exactly half the load wherever the region sits. A remote load (3.4a) is
  spread over the whole part's nodes; analysed nodes take their
  $\mathbf f_a$, halved on the plane.
- **Spring shares:** springs (3.4b) take the same shares $w_a$ as loads, so
  the half model holds half the full stiffness. A spring's stiffness does
  not reverse under the mirror, and the springs as a whole must equal their
  mirror image node by node, or the model is refused.
- **Per load case:** each load case (§3.7) must be symmetric by itself. A
  case that is antisymmetric about the plane (a side load across it, a
  twist about an axis in it) needs the full model.
- **Extensive responses** (mass, volume, compliance) are multiplied by
  $\varsigma = 2$.
- **Mean displacements** (§7.3) average over the full region; a mirrored
  node contributes its mirror displacement, with the sign of $u_y$ reversed.
- **Reactions** (§7.5) are the full region's: a mirrored node's reaction is
  the mirror of its source's, and the plane's own normal reaction is left out.

### 3.6 Linear solve

$\mathbf K_{ff}$ (the free-free block) is symmetric positive definite, and
it is factored once per analysis. Its sparsity pattern depends only on the
grid and the supports, so the pattern of $\mathbf K_{ff}$, the map from
element-matrix entries to its nonzeros, and the fill-reducing ordering are
computed once and reused for every design. With MKL PARDISO installed the
factorization is a supernodal Cholesky
$\mathbf K_{ff} = \mathbf L\mathbf L^{\mathsf T}$ on a METIS
nested-dissection ordering, and only its numeric phase repeats. Otherwise
SuperLU factors $\mathbf K_{ff}$ without pivoting, in a geometric
nested-dissection order of the grid's nodes (split the node box across its
longest axis by a one-node plane, order both halves recursively, then the
plane), which on 3D grids leaves 26–39% less fill than minimum degree.
Pivoting is unnecessary for an SPD matrix, and partial pivoting on the
$E_{\min}$-scale diagonals of void regions blew up fill-in by up to 25×.
Both solvers are exact to round-off; they differ only in time. Both are
also deterministic: the solution is bitwise the same on every run and on any
number of threads (PARDISO with a serial METIS and MKL's conditional
numerical reproducibility, `iparm(34)`). Gradient-based optimization is not
stable to round-off: over hundreds of iterations, last-bit differences in
$\mathbf u$ grow into a different design, so a solver whose rounding depends
on thread scheduling would make runs unrepeatable. Every
adjoint solve reuses the factors, all of them in one call (§7.4). PARDISO
takes the columns of that block one at a time: its reproducible mode holds
for one right-hand side, while the way it splits a block, and so the last
bits, depends on the number of threads.

**Memory: single precision and out of core.** The factor fills in faster
than the grid grows (nested dissection on a 3D grid: $O(n^{4/3})$ entries for
$n$ unknowns), so on fine grids $\mathbf L$, not $\mathbf K_{ff}$, is what
exhausts memory. On the bracket $\mathbf L$ has 0.83, 2.06 and 3.67 billion
entries at $h$ = 1, 0.8 and 0.7 mm, and PARDISO's estimate of its peak
memory at 0.7 mm is 30.7 GiB in double precision. Its analysis phase makes
that estimate before any numeric work, and the solver takes the first of
three modes whose estimate fits a budget (60% of physical memory by
default; the rest is for $\mathbf K_{ff}$, the element matrices and the
fields):

1. `double`: $\mathbf L$ in double precision, as above.
2. `single`: $\hat{\mathbf L}$, the Cholesky factor computed in single
   precision, half the memory. Alone it solves to a relative residual of
   about $10^{-3}$, so it serves instead as the preconditioner of conjugate
   gradients on $\mathbf K_{ff}$ in double precision:

   $$
   \mathbf z_k = \big(\hat{\mathbf L}\hat{\mathbf L}^{\mathsf T}\big)^{-1}\mathbf r_k,
   \qquad \mathbf r_k = \mathbf f - \mathbf K_{ff}\mathbf u_k,
   \qquad \text{until } \lVert\mathbf r_k\rVert \le 10^{-12}\lVert\mathbf f\rVert.
   \tag{3.6a}
   $$

   The preconditioned operator
   $(\hat{\mathbf L}\hat{\mathbf L}^{\mathsf T})^{-1}\mathbf K_{ff}$ differs
   from the identity by about the factor's error, so CG converges in 2 to 4
   iterations, each one product with $\mathbf K_{ff}$ (from its stored upper
   triangle) and one pair of triangular solves. The result matches the
   double-precision factor to its own round-off (relative difference
   $10^{-12}$ in $\mathbf u$ on the bracket at 2 mm). This is mixed-precision
   iterative refinement for SPD systems (Higham & Pranesh 2021), with CG
   itself as the outer iteration rather than refinement steps. Plain
   refinement also converges on the bracket (to $4\times10^{-12}$ in three
   steps at 2 mm); CG costs the same per step and tolerates a poorer
   factor, which matters as $E_{\min}$ voids worsen the conditioning.
3. `ooc`: $\hat{\mathbf L}$ in single precision, held on disk (MKL's
   out-of-core mode), solved as in (3.6a). Its size is then limited by disk,
   not memory.

Modes 1 and 2 are bitwise reproducible on any number of threads (checked on
1 to 32): both solve one right-hand side at a time, and in mode 2 every
reduction in (3.6a) is NumPy's. Mode 3 is not: MKL's
out-of-core factorization ignores `iparm(34)`, and its solutions differ
across thread counts at about $10^{-12}$. The price of one column at a time
is speed: MKL solves a block of 64 in a fourth to a tenth of the time.

Where the ladder starts depends on the right-hand sides. Mode 2 factors
faster than mode 1 (half the data: 33 s against 65 s on the 1 mm bracket),
but its solves cost one preconditioner application per column per CG
iteration, where mode 1 needs one solve per column. A shape
check solves one right-hand side per load case, so checks (`verify`, and
the check rounds of `optimize` and `generate`) start at mode 2 on models
of 100k unknowns or more: the 1 mm bracket check takes 55 s instead of
85 s, median of three, with every response equal to 10 significant
figures. An optimization step sends every response's adjoints (§7.4), tens
to hundreds of columns, so optimization starts at mode 1. Under the automatic ladder a mode 2
factor that fails, a zero pivot or CG that does not reach (3.6a)'s
tolerance in 50 iterations, is replaced by a mode 1 factor of the same
$\mathbf K_{ff}$.

### 3.7 Load cases

A part usually has to survive more than one load: a service load, a side
load, a misuse case. Each load carries a case name, and the loads of case
$\ell \in \{1,\dots,n_\ell\}$ assemble into their own load vector
$\mathbf f^{(\ell)}$. Every case shares the supports, so one factorization
serves them all:

$$
\mathbf K\,\mathbf u^{(\ell)} = \mathbf f^{(\ell)}, \qquad \ell = 1,\dots,n_\ell .
\tag{3.7}
$$

The cost of a case is a back-substitution, not a factorization. The direct
solvers take all $n_\ell$ right-hand sides in one call. A study whose loads name no case has $n_\ell = 1$, and with one case
the code takes exactly the single-vector path, so its results are bitwise
those of a study without cases.

Each response reads a set of cases $\mathcal L_R$: one case if it names
one, otherwise every case. A mean displacement (7.3) reads one case and
must name it when $n_\ell > 1$. Compliance (7.2) sums over its cases, and a
stress aggregate (8.3) takes all of its cases' samples into one P-norm, so
it bounds the worst case. Optimizing the sum of compliances is the standard
multiple-load formulation (Bendsøe & Sigmund 2003). A layout that is
optimal for a single load is typically a mechanism for loads in other
directions; the cases are what make it robust to them.

Supports per case (a part held differently in different cases) would need a
factorization per case. They are not supported (§13.2).

### 3.8 Steady heat conduction

A study with a thermal condition (`FixedTemperature`, `HeatSource`,
`Convection`) also solves for the temperature $\Theta$:

$$
-\nabla\!\cdot(\mathbf k\nabla\Theta) = 0\ \text{ in }\Omega,
\qquad
\Theta = \bar\Theta\ \text{ on } \Gamma_\Theta,
\qquad
\mathbf n\!\cdot\mathbf k\nabla\Theta =
\begin{cases}
\dot q & \text{where heat enters},\\
-h_\infty(\Theta - \Theta_\infty) & \text{on a film},\\
0 & \text{elsewhere}.
\end{cases}
\tag{3.8}
$$

$\mathbf k = k_0\hat{\mathbf k}$ is diagonal in grid axes: isotropic, or
one value per material axis (§3.1). It is constant: no property depends on
temperature. Radiation, transients and heat generated inside the part are
not modelled.

**Units.** Declarations are in W, W/(m K), W/(m² K) and °C. Inside, with mm
and N, power is in mW (N mm/s): a conductivity keeps its number, since
1 W/(m K) = 1 mW/(mm K), and a power or a conductance in W/K is multiplied
by 1000.

**Discretization.** The temperature is trilinear on the same grid, one
unknown per node, with the sub-cell integration of §5.1:

$$
\big(\mathbf K_\Theta + \mathbf C_\Theta\big)\boldsymbol\Theta = \mathbf q + \mathbf C_\Theta\Theta_\infty,
\qquad
\mathbf K_\Theta = k_0\sum_e\sum_{k=1}^{Q} s^\Theta_{ek}\,\mathsf A_e\big(\hat{\mathbf G}_k\big),
\qquad
\hat{\mathbf G}_k = \int_{\text{sub-cell }k}\nabla\mathbf N^{\mathsf T}\,\hat{\mathbf k}\,\nabla\mathbf N\,\mathrm dV .
\tag{3.9}
$$

The weights follow the material as the stiffness weights do, with a void
ratio of their own, $\epsilon_\Theta = 10^{-6}$ (`HeatConduction.void_ratio`):
$s^\Theta_{ek} = \epsilon_\Theta + (1-\epsilon_\Theta)\,\alpha^{\text{p}}_{ek}$
for a shape (5.3) and
$s^\Theta_{e1} = \epsilon_\Theta + (1-\epsilon_\Theta)\,\bar\rho_e^{\,p}$
for a density (6.1), the interpolation Bendsøe & Sigmund (2003) use for
conduction. An inclusion adds $\beta_{ek}\,\bar k_I/k_0$, with $\bar k_I$ the
mean of its conductivities, as in (5.6) and (6.3).

**Conditions** act on regions, which select nodes as in §3.4:

- a held region's nodes take $\bar\Theta$. The system is solved for the
  other nodes with $\mathbf K_\Theta\bar{\boldsymbol\Theta}$ moved to the
  right-hand side;
- a source's power is spread evenly over its region's nodes, by the shares
  $w_a$ of §3.5;
- a film's total conductance $h_\infty A$ is spread the same way onto the
  diagonal $\mathbf C_\Theta$. The area $A$ is the user's, because a region
  selects nodes, not faces. It does not follow the design. Without an area
  the film is on the part's own surface (§3.9).

Something must take the heat out: without a held region or a film,
$\mathbf K_\Theta$ is singular (constant $\Theta$), and the study is refused.
Sources may differ between load cases (§3.7); held temperatures and films
are shared by all, so one factorization serves every case. With symmetry,
the conditions of each kind must equal their mirror image, or the study is
refused; the plane is adiabatic, which is the natural condition.

A shape that cuts a source off from every sink still has a finite, very
high temperature, carried by the void's $\epsilon_\Theta$. The load-path
test of a shape check (§12.2) therefore also asks that heated nodes reach a
held or film node through material.

The solver behind (3.9) is `LinearVoxelSolver`, which takes any element
matrices and conditions. Every field equation of this form (electrical
conduction, diffusion, Darcy flow) uses it unchanged.

### 3.9 Films and pressure on the part's own surface

The film of (3.9) has an area the user gives, and stays where it is. A
`Convection` without an area, and every condition of this section and the
next two, acts instead on the surface the design has at the moment, inside
a region that only selects which part of it. §5.6 defines the surface's
area in each sub-cell, $A_{ek}$, and the same as a vector that points into
the material, $\mathbf A_{ek}$. Both follow the shape and have derivatives.

**Films.** A fluid at $\Theta_f$ with film coefficient $h_f$, both allowed to
vary over the surface, adds

$$
\mathbf C_\Gamma = \sum_{e,k} h_{f,ek}A_{ek}\,\mathbf N_{ek}\mathbf N_{ek}^{\mathsf T},
\qquad
\mathbf q_\Gamma = \sum_{e,k} h_{f,ek}A_{ek}\,\Theta_{f,ek}\,\mathbf N_{ek}
$$

to the matrix and the right-hand side of (3.9), where $\mathbf N_{ek}$ holds the
shape functions of element $e$ at sub-cell centre $k$. The rule has one point
per sub-cell, beside the surface and within a sub-cell of it.

**Pressure.** A pressure $p_\Gamma$, positive into the part, gives the nodal forces

$$
\mathbf f_{\Gamma,a} = \sum_{e\ni a}\sum_k N_a(\boldsymbol\xi_k)\,p_{\Gamma,ek}\,\mathbf A_{ek} .
\tag{3.10}
$$

`Pressure` takes $p_\Gamma$ as a number or as a piecewise linear profile along
an axis. `AeroPressure` is $p_\Gamma = \tfrac12\varrho_f u^2 C_p$ with a coefficient
$C_p$ that the user supplies. jig computes no external flow, so $C_p$ does not
change when the shape does.

A uniform pressure on a closed surface has zero resultant exactly, because
the $\mathbf A_{ek}$ of a closed surface add up to zero. Where the domain
cuts the part, there is no surface, and no pressure acts on the cut.

**Inputs from other physics.** The forces (3.10) reach elasticity as the nodal
input `force_input` (N), and heat can be put into conduction as `heat_input`
(mW). Any physics may provide either. They are summed, and the sum is added
to $\mathbf f$ in §3.4 or $\mathbf q$ in (3.9).

### 3.10 Contact, friction and preload

A `Contact` is a rigid obstacle that the part may press on, slide along and
leave: a wall, a pin, a rail. It is any shape of §4, with signed distance
$\phi_O$, and belongs to no particular kind of part. A `Spring` with a
`preload` is a bolt that is tightened before the load comes on.

**Contact points.** The surface that may touch is sampled at points $j$, each
with an area $A_j$, the obstacle's outward normal
$\hat{\mathbf n}_j = \nabla\phi_O$, a gap $\delta_j^0 = \phi_O$ before anything moves,
and the interpolation $\mathbf N_j$ of its displacement from the nodes'. On
the tetrahedra they are the quadrature points of the boundary faces that lie
within `reach` of the obstacle and face it; $\delta_j^0$ is corrected by the
distance between the mesh and the shape it follows. On the voxel grid they
are the sub-cells whose centres lie within one sub-cell outside the obstacle,
with $A_j = \alpha_{ek}\,(h/n_c)^2$ for a shape and the full area for a density,
whose void is too soft to push, and $\delta_j^0 = 0$. The voxel model thus takes the part to
fit the obstacle: it sees no clearance and no interference. The tetrahedra do.

**Law.** Displacements are small, so points and normals stay where they are:

$$
\delta_j = \delta_j^0 + \hat{\mathbf n}_j\cdot\mathbf N_j\mathbf u, \qquad
p^{\text c}_j = k_{\text n}\max(-\delta_j, 0), \qquad k_{\text n} = 10\,E_0/h .
\tag{3.11}
$$

$1/k_{\text n}$ is the give of a tenth of an element. An obstacle with a
`stiffness` $k_O$ (MPa/mm) of its own gives $1/k_{\text n} + 1/k_O$. Friction is
Coulomb's, with an elastic stick of stiffness $k_{\text t} = 0.4\,k_{\text n}$: with
$\mathbf P_j = \mathbf I - \hat{\mathbf n}_j\hat{\mathbf n}_j^{\mathsf T}$, and
$\mathbf t^0_j$ the shear at the displacements $\mathbf u^0$ that it was last computed at,

$$
\mathbf t^*_j = \mathbf t^0_j - k_{\text t}\mathbf P_j\mathbf N_j(\mathbf u - \mathbf u^0), \qquad
\mathbf t_j = p^{\text c}_j\hat{\mathbf n}_j + \mathbf t^*_j\min\!\Bigl(1, \frac{\mu_{\text f}\,p^{\text c}_j}{\lvert\mathbf t^*_j\rvert}\Bigr),
\qquad
\mathbf c(\mathbf u;\mathbf u^0) = \sum_j A_j\mathbf N_j^{\mathsf T}\mathbf t_j .
\tag{3.12}
$$

**Tightening, then loading.** Friction remembers, so the order matters. The
bolts pull first, with a force $\mathbf f_{\text{pre}}$ that a wrench controls, and
only then does the load come on, against the springs as they were set:

$$
\mathbf K\mathbf u^0 = \mathbf f_{\text{pre}} + \mathbf c(\mathbf u^0;\mathbf 0), \qquad
(\mathbf K + \mathbf K_s)\,\mathbf u = \mathbf f + \mathbf f_{\text{pre}} + \mathbf K_s\mathbf u^0 + \mathbf c(\mathbf u;\mathbf u^0) .
\tag{3.13}
$$

A bolt's tension is $\mathbf f_{\text{pre}} - \mathbf K_s(\mathbf u - \mathbf u^0)$ summed over its
seat, prying included. Without a preload there is only the second equation,
with $\mathbf u^0 = \mathbf 0$. Each load case is one step from the tightened state: a load that
comes and goes, or several in turn, is not followed.

**Solution.** Newton's method, with $\mathbf C = -\partial\mathbf c/\partial\mathbf u$, needs a
new matrix at each step, but only the unknowns $S$ that touch change. With
$\mathbf P_{\text f} = \mathbf K + \mathbf K_s + \mathbf C_{\text f}$ factored for some
earlier state of the contacts and $\mathbf E = \mathbf C - \mathbf C_{\text f}$,

$$
\mathbf x + \bigl(\mathbf P_{\text f}^{-1}\mathbf E\,\mathbf x\bigr)_S = \bigl(\mathbf P_{\text f}^{-1}\mathbf b\bigr)_S, \qquad
\mathbf u = \mathbf P_{\text f}^{-1}(\mathbf b - \mathbf E\mathbf x),
\tag{3.14}
$$

is solved for $\mathbf x = \mathbf u_S$ by GMRES (Saad & Schultz 1986), one solve per
iteration, and $\mathbf P_{\text f}$ is factored again when that takes more than 40.
Once it has taken half as many solves as $S$ has unknowns, or did for the last
design, the block $(\mathbf P_{\text f}^{-1})_{SS}$ is solved for whole instead
(static condensation). (3.14) is then a dense system of the size of $S$, solved
exactly for every state of the contacts and every adjoint without another
factor. On the design grid of a bracket $S$ has a few hundred unknowns.
Where the dense matrix's reciprocal condition number is below $10^{-11}$ GMRES
takes over again.
Where every point slides at once Newton can lose its way. The fallback holds
friction's limit at $\mu_{\text f}$ times the last pressure. Equilibrium is then
the least of a convex energy, which Newton steps with an exact line search
reach, and the limits are updated in turn. It starts from the last design's solution,
and again from the tightened state if that fails. If that energy falls without end,
nothing holds the part, and jig refuses the model instead of returning a
displacement. A joint that slides off therefore has no result rather than a
bad one: a safety factor on slip goes on $\mu_{\text f}$.

**Sensitivities.** Exact for the discrete equations wherever no point is just
at the edge of touching or slipping. With $\boldsymbol\lambda$ the adjoint of
the loaded state and $\boldsymbol\lambda^0$ that of the tightened one,

$$
(\mathbf K + \mathbf K_s + \mathbf C^{\mathsf T})\,\boldsymbol\lambda = \frac{\partial R}{\partial\mathbf u}, \qquad
(\mathbf K + \mathbf C_0^{\mathsf T})\,\boldsymbol\lambda^0 = \mathbf K_s\boldsymbol\lambda + \Bigl(\frac{\partial\mathbf c(\mathbf u;\mathbf u^0)}{\partial\mathbf u^0}\Bigr)^{\!\mathsf T}\boldsymbol\lambda,
\tag{3.15}
$$

$$
\mathrm dR = \partial R - \boldsymbol\lambda^{\mathsf T}\mathrm d\mathbf K\,\mathbf u
- \boldsymbol\lambda^{0\mathsf T}\mathrm d\mathbf K\,\mathbf u^0
+ \sum_j \mathrm dA_j\bigl(\mathbf t_j\cdot\mathbf N_j\boldsymbol\lambda + \mathbf t_j(\mathbf u^0)\cdot\mathbf N_j\boldsymbol\lambda^0\bigr) .
\tag{3.16}
$$

$\mathbf C$ is not symmetric where points slip. The last sum is the shape
model's, whose $A_j$ follow the fill. The chain to the design is that of §5
or §6.

**Validity.** Rigid obstacles; §3.11 takes elastic ones. A part that touches
itself is not modelled. Small sliding: a point that moves far along
a curved obstacle keeps its first normal. On the voxel grid a sub-cell that is
nearest to an edge of the obstacle, and not to a face, is no contact point.

### 3.11 Contact between elastic bodies

A `Body` is a second elastic body of given shape, with its own material,
supports and loads: a panel, a bar, the other half of a clamp. It does not
change with the design.

**Each body has its own displacements**, on its own mesh or grid, also where
two of them share a voxel. With $\mathbf u = (\mathbf u_1, \mathbf u_2, \dots)$ the part's and then the others',
$\mathbf K$ is block diagonal, and the bodies meet only in the contacts. A
contact point on body 1 that faces body 2 moves relative to it by

$$
\mathbf N_j\mathbf u = \mathbf N_{j1}\mathbf u_1 - \mathbf N_{j2}\mathbf u_2 ,
\tag{3.17}
$$

where $\mathbf N_{j2}$ interpolates body 2 at the point of its surface nearest to $j$. With this
$\mathbf N_j$ all of §3.10 holds as it stands: the law, the solution and the
sensitivities, where only $\mathbf K_1$ depends on the design.
$\mathbf N_j^{\mathsf T}\mathbf t_j$ in (3.12) puts the traction on one body and its opposite on the other,
so forces balance exactly, and moments up to the gap between the two surfaces.
The meshes need not match. The penalty is that of both bodies in series,
$1/k_{\text n} = h_1/(10E_1) + h_2/(10E_2)$.

*Tetrahedra.* The gap and the normal are those of body 2's shape, and
$\mathbf N_{j2}$ those of the nearest face of its mesh. *Voxels.* The other
bodies are explicit shapes (§5) on grids that continue the part's lattice, so
that one nested dissection orders the unknowns of all. Their elements without
material are left out. Their stiffness is assembled once.

**Bolts between bodies.** A `Spring` with an `anchor` on a body pulls the two
together. With $\bar{\mathbf w}_1$ and $\bar{\mathbf w}_2$ the evenly shared
weights of its two seats along its axis, its stretch and what it adds are

$$
e_b = (\bar{\mathbf w}_1 - \bar{\mathbf w}_2)^{\mathsf T}\mathbf u, \qquad
\mathbf K_b = k_b\,(\bar{\mathbf w}_1 - \bar{\mathbf w}_2)(\bar{\mathbf w}_1 - \bar{\mathbf w}_2)^{\mathsf T},
\tag{3.18}
$$

in the place of $\mathbf K_s$ in (3.13), and its preload pulls on both with
$\pm\mathbf f_{\text{pre}}$. $\mathbf K_b$ has rank one and enters the factor by the Woodbury formula.
The head and the nut press evenly and follow the mean of their seats: they do
not resist a tilt, as a stiff washer would.

**Validity.** As §3.10. A body that a body touches is solved, not designed:
to design it, make it the part. Heat does not cross a contact, and a study
with bodies has no temperature.

---

## 4. Geometry: signed distance functions

A shape is a tree of primitives and Boolean operations evaluated to an SDF
$\phi(\mathbf x;\boldsymbol\theta)$. $\phi < 0$ inside, and $|\phi|$ is (at
least near the surface) the distance to $\partial\Omega$. Sharp Booleans
are $\min$ / $\max$. A blended Boolean has one of two forms: a rolling-ball
fillet (4.2), the default, or the polynomial smooth minimum (4.1), which
`generate` still joins its shapes with (11.2).

**Rolling-ball fillet.** Filleting a solid by a radius $r_b$ is growing it by
$r_b$ and then shrinking it by $r_b$ (Rossignac & Requicha 1986, §2.5), which
fills every place a ball of radius $r_b$ cannot reach from outside. For the
union of solids with distances $f_1, \dots, f_n$ that is

$$
\phi(\mathbf x) = r_b - \min_{\mathbf y}\big\{\,\|\mathbf y - \mathbf x\| \;:\; f_i(\mathbf y) \ge r_b,\ i = 1, \dots, n \,\big\},
\tag{4.2}
$$

where $\mathbf y$ is the centre of the ball. The concave edges become
circular arcs of radius $r_b$ at any angle between the faces, a corner of
three faces becomes a sphere, and $|\nabla\phi| = 1$. Intersection and
difference apply (4.2) to the complements, which rounds their convex edges.

Moved off the solid nearest to $\mathbf x$ until it clears that one, a ball
often clears the others too. Then $\mathbf y$ is found and $\phi$ is the
sharp value. Elsewhere jig searches once from each solid within $3r_b$,
starting with $\mathbf y$ moved off that one alone, and keeps the shortest
result that clears them all. One search is not enough, because the places a
ball fits are not a convex set. Starting outside also keeps the normals away
from the kinks in the solids' middles. Each step replaces the constraints by
their linearization at the current $\mathbf y$:

$$
\mathbf y \leftarrow \mathbf x + \sum_i \lambda_i \mathbf n_i,
\qquad
\mathbf n_i = \frac{\nabla f_i}{|\nabla f_i|}(\mathbf y),
\qquad
u_i = r_b - f_i(\mathbf y) + \mathbf n_i\cdot(\mathbf y - \mathbf x),
\tag{4.3}
$$

with $\boldsymbol\lambda \ge 0$ the multipliers of the nearest point to
$\mathbf x$ in the linearized set. On the set $S$ of touched solids
$\boldsymbol\lambda_S = \mathbf G_S^{-1}\mathbf u_S$, $G_{ij} = \mathbf n_i\cdot\mathbf n_j$.
At most three can be independent in space, so every set of one, two or three
is tried, and the one with $\boldsymbol\lambda_S > 0$ and the largest
$\mathbf u_S^{\mathsf T}\boldsymbol\lambda_S = \|\mathbf y - \mathbf x\|^2$ is the solution.
Where the faces are flat the first step is exact. For convex solids the $f_i$
are convex, so every step lands on a feasible point and no step is longer
than the one before: the concave-convex procedure (Yuille & Rangarajan
2003). For other solids this is not guaranteed. jig takes at most 16 steps:
within 1 mm of the surface of an L-shaped union and of the parametric
bracket, both with $r_b = 8$ mm, they leave $\phi$ within $2\cdot10^{-5}$ mm
of its value after 200. The flush ends of the L, where the ball also rolls
in from the side, converge slowest.

At the solution, to first order only the constraints move it (the envelope
theorem), so the derivative needs none of $\mathbf y$ or $\mathbf n_i$:

$$
\frac{\partial\phi}{\partial\theta}
= \frac{\partial r_b}{\partial\theta}
- \sum_i \frac{\lambda_i}{\|\mathbf y - \mathbf x\|}
\left(\frac{\partial r_b}{\partial\theta} - \frac{\partial f_i}{\partial\theta}(\mathbf y)\right).
\tag{4.4}
$$

Approximations: faces whose normals are more than 170° apart are treated as
at 170°, where $\mathbf G$ is close to singular; points deeper than $r_b$
inside keep the sharp value, where the fill is already 1 unless $r_b$ is near
the width of its ramp. Faces within 0.08° of parallel are flush and count as
one.

The search is local, so it can miss a shorter way out that no start leads
to. Against a brute-force closing (distance transforms on a 0.4 mm grid) of
the parametric bracket's joins, $\phi$ agreed to the grid's own error except
in two places. Within about 0.3 mm of a fillet's free end, such as the
plate's top edge, the ball could also roll in from beyond the end and scoop
the fillet; jig's runs straight to the end. Between the strut and the arm
$\phi$ was up to 0.5 mm lower, so slightly more is filled. Deep inside a
solid $\phi$ can also jump midway between two faces. That moves no surface,
and can change the fill only where a member is thinner than about two ramp
widths.

**Polynomial smooth minimum.** With width $k > 0$:

$$
\operatorname{smin}_k(a,b) = b(1-\chi) + a\chi - k\,\chi(1-\chi),
\qquad
\chi = \operatorname{clamp}\!\Big(\tfrac12 + \tfrac{b-a}{2k},\,0,\,1\Big),
\qquad
\operatorname{smax}_k(a,b) = -\operatorname{smin}_k(-a,-b).
\tag{4.1}
$$

Union is $\operatorname{smin}$, intersection is $\operatorname{smax}$, and
difference is $\operatorname{smax}(a,-b)$. Its zero set is not circular, the
fillet's size depends on the angle between the faces, $|\nabla\phi| < 1$
inside it (§13.2 item 13), and where two faces are flush it moves the
surface out by $k/4$.

**Remarks.**

- Booleans of SDFs are *not* SDFs in general. Away from the surface they
  bound the distance from below, and they have kinks on medial surfaces
  (points equidistant from two faces). Both matter for §5: the fill uses
  $\phi$ only within one sub-cell of the surface, where it is accurate. At a
  medial kink, the derivative in $\boldsymbol\theta$ is one-sided (§13.2).
- **Derivatives in $\boldsymbol\theta$** come from forward-mode dual numbers (`ad.Dual`).
  Forward mode costs $O(n_\theta \times N_e Q)$, which suits few parameters
  and many points.
- A `SampledField` is an SDF stored on a regular grid and interpolated
  trilinearly. Generated designs (§11) are stored in this form.
- **Turned, swept and repeated shapes.** `Revolve` is the exact distance to a
  polygon in the half plane of axial position and radius. `Sweep` and
  `RectSweep` are distances to a polyline less a radius or a half-height;
  with a varying radius they are to the nearest section of the centreline,
  which is first order in the taper. Each finds the nearest section from
  plain values and differentiates that one alone, since the derivative of a
  minimum is that of whichever is least. `PolarArray` turns a point into
  the sector of its nearest copy.
- **Gyroid.** With $\mathbf q = 2\pi\mathbf x/a$ and
  $g = \sin q_1\cos q_2 + \sin q_2\cos q_3 + \sin q_3\cos q_1$, the wall of
  thickness $t$ is $\phi = |g|/|\nabla g| - t/2$, the distance to first
  order. A wall of $t/a = 0.1$ comes out about 4% thin (§13.1).

---

## 5. Material model A: finite cell method for explicit shapes

Used by `Analysis.run`: parametric studies, `verify`, and the shape check of
`generate`. It is a finite cell method (FCM; Parvizian, Düster & Rank 2007)
with a smoothed indicator, chosen so that every response is $C^1$ in
$\boldsymbol\theta$.

### 5.1 Sub-cell basis

Each element is divided into $Q = n_c^3$ congruent sub-cells (default
$n_c = 3$, so $Q = 27$). Sub-cell $k$ has centre $\boldsymbol\xi_k$ and
occupies $\square_k \subset [-1,1]^3$. Its unit-modulus stiffness is

$$
\hat{\mathbf K}_k = \int_{\square_k} \mathbf B^{\mathsf T}\hat{\mathbf D}\mathbf B\ \det\mathbf J\ \mathrm d\boldsymbol\xi,
\qquad
\sum_{k=1}^Q \hat{\mathbf K}_k = \hat{\mathbf K}^0 ,
\tag{5.1}
$$

integrated with $2\times2\times2$ Gauss points inside $\square_k$. The
integrand is a polynomial of degree at most 2 in each $\xi_j$, so this rule
is exact. The identity in (5.1) therefore holds to rounding error: a fully
solid element recovers the standard element exactly.

### 5.2 Smoothed fill

Each sub-cell gets a fill $\alpha_{ek} \in [0,1]$ from the SDF at its
centre $\mathbf x_{ek}$:

$$
\alpha_{ek} = H\!\Big(\!-\frac{\phi(\mathbf x_{ek};\boldsymbol\theta)}{w}\Big),
\qquad
H(t) = \begin{cases}
0 & t \le -1\\
\tfrac12(1+t)^2 & -1 < t \le 0\\
1 - \tfrac12(1-t)^2 & 0 < t < 1\\
1 & t \ge 1
\end{cases},
\qquad
w = \frac{h}{n_c}.
\tag{5.2}
$$

$H$ is the integral of the hat function $\Lambda(t) = \max(0, 1-|t|)$, so it
is $C^1$ and piecewise quadratic. The ramp half-width $w$ is one sub-cell
(`Settings.projection_width = 1`).

**Proposition 5.1 (volume is linear in a flat face's position).** Take a
column of sub-cell centres at spacing $w$, and a flat face crossing it at
position $s$, with $\phi = x - s$ along the column. Then

$$
\frac{\mathrm d}{\mathrm ds}\sum_k \alpha_k\,w = \sum_k \Lambda\Big(\frac{s - x_k}{w}\Big) = 1 ,
$$

because integer-shifted hat functions form a partition of unity. The
discrete volume $\sum_k \alpha_k w$ therefore moves exactly with the face,
and its derivative never jumps when the face crosses a sample. Corollary:
volume follows the geometry with no staircase error for faces away from the
domain boundary. A face *on* the domain boundary loses the outer half of its
ramp, which costs about 1–2% of volume (§13.1).

Earlier ramps failed this test, which is why $H$ was chosen:

- tanh is not a partition of unity;
- a linear ramp is $C^0$, so derivatives disagree at ties;
- smoothstep has zero slope where faces align with samples, so the gradient vanishes there.

**Provenance.** The fill is adapted from the finite cell method, and kept
(§13.4). The FCM (Parvizian, Düster & Rank 2007) weights each integration
point by a sharp indicator, 1 inside and 0 outside. That indicator is not
differentiable in $\boldsymbol\theta$, and parametric optimization (§2.1)
needs gradients; $H(-\phi/w)$ is the smoothed replacement
(`Discretization.inside`). It assumes $|\nabla\phi| = 1$ near the surface.
Where $|\nabla\phi| < 1$ the ramp widens and the fill credits material that
is not in $\{\phi \le 0\}$. Generated shapes are therefore made distances
before they are analysed: a density result is reinitialized (11.1b), and
the shape stage's spline is divided by its slope (11.11a). What is left is
the inside of a polynomial blend (§13.2 item 13), which reads light.

### 5.3 Model fields

From the fills, model A defines three element fields:

$$
v_e = \frac1Q\sum_k \alpha_{ek}\ \ (\text{volume fraction}),
\qquad
s_{ek} = \epsilon + (1-\epsilon)\,\alpha_{ek}\ \ (\text{stiffness weights in (3.5)}),
\qquad
\omega_{ek} = \max\!\Big(H\!\big(1 - \tfrac{\phi(\mathbf x_{ek})}{w}\big),\ 10^{-9}\Big)\ \ (\text{stress-sample weights}).
\tag{5.3}
$$

There is no penalization: a half-filled sub-cell has half the stiffness
where it is. The stress weight $\omega$ uses the ramp shifted outward by one
width. A sample exactly on the surface therefore counts fully, and a sample
one sub-cell inside counts fully. The floor of $10^{-9}$ keeps
$\omega^{q-1}$ finite in (8.4).

### 5.4 Derivatives with respect to the parameters

By the chain rule through (5.2):

$$
\frac{\partial\alpha_{ek}}{\partial\boldsymbol\theta} = -\frac{1}{w}\,\Lambda\!\Big(\!-\frac{\phi_{ek}}{w}\Big)\,\frac{\partial\phi_{ek}}{\partial\boldsymbol\theta},
\qquad
\frac{\partial s_{ek}}{\partial\boldsymbol\theta} = (1-\epsilon)\frac{\partial\alpha_{ek}}{\partial\boldsymbol\theta},
\qquad
\frac{\partial v_e}{\partial\boldsymbol\theta} = \frac1Q\sum_k\frac{\partial\alpha_{ek}}{\partial\boldsymbol\theta},
\tag{5.4}
$$

and similarly for $\omega$. Every response $R$ is a function of the fields
$(\mathbf v, \mathbf s, \boldsymbol\omega)$ and of $\mathbf u$. The backend
computes the partials $\partial R/\partial(\mathbf v,\mathbf s,\boldsymbol\omega)$,
including the adjoint term (§7). It then contracts them with (5.4):

$$
\frac{\mathrm dR}{\mathrm d\boldsymbol\theta}
= \sum_e \frac{\partial R}{\partial v_e}\frac{\partial v_e}{\partial\boldsymbol\theta}
+ \sum_{e,k}\frac{\partial R}{\partial s_{ek}}\frac{\partial s_{ek}}{\partial\boldsymbol\theta}
+ \sum_{e,k}\frac{\partial R}{\partial \omega_{ek}}\frac{\partial \omega_{ek}}{\partial\boldsymbol\theta}.
\tag{5.5}
$$

This separation of geometry (fields) from physics (field partials) is the
architectural core: the physics never sees $\boldsymbol\theta$.

**What is left out.** An element none of whose stress samples has a weight
$\omega$ above $10^{-3}$ holds no material: it leaves the system, and with it the
nodes that only such elements touch, which are at rest. Its stress is not
sampled either and its partials are 0. The test is on $\omega$ and not on
$\mathbf v$, because an element that is almost empty can still have its stress
read, which would be far off without its stiffness. Elements where a load, a
spring or a preload acts, and no other element holds, stay in with $\epsilon$, so
that a load on nothing shows as a huge displacement. Where the
elements left in fall into pieces that share no face, a spring of $10^{-9}E_0h$ on
every unknown stands in for the void on those whose own supports leave them free to move: they
would make $\mathbf K$ singular, and a Cholesky factorization stops there. Next to $\epsilon = 10^{-6}$ the
omission changes a response by less than $2\times10^{-4}$, and on a generated
bracket it leaves a quarter to a third of the unknowns. The density model keeps every
element: its gradient in the void is what grows material there.

### 5.5 Inclusions

An inclusion is a fixed body of another material inside the part: a
heat-set insert, a pressed-in bushing (`Inclusion`, in `Study.inclusions`).
It has no design parameters. Its fill $\beta_{ek} = H\big(-\phi_I(\mathbf x_{ek})/w\big)$
uses the part's ramp (5.2), and its stiffness weight is
$m = E_I/E_0$, its modulus over the part's reference modulus (the
stiffest wins where inclusions overlap). The part's own material is what
lies outside the inclusion, and the fields (5.3) become

$$
\alpha^{\text{p}}_{ek} = \min(\alpha_{ek},\ 1-\beta_{ek}),
\qquad
v_e = \frac1Q\sum_k\alpha^{\text{p}}_{ek},
\qquad
s_{ek} = \epsilon + (1-\epsilon)\,\alpha^{\text{p}}_{ek} + \beta_{ek}\,m,
\qquad
\omega_{ek} = \max\!\big(\min(\omega^0_{ek},\ 1-\beta_{ek}),\ 10^{-9}\big),
\tag{5.6}
$$

with $\omega^0$ the weight of (5.3). An insert sits in a hole of the part,
so at the hole's wall $\alpha = 1-\beta$ (the hat ramps of the hole and of
the inclusion are complementary). Then $\alpha^{\text{p}} = \alpha$, and the
two fills add up to one: there is no soft layer between them. An insert of
the part's own material gives back the solid part, to $\epsilon\beta$. Where
the part is solid under an inclusion ($\alpha = 1$), the inclusion replaces
it. The inclusion's mass and stress are not the part's, so $v$ and $\omega$
leave it out.

**Derivatives.** $\partial\alpha^{\text{p}}/\partial\boldsymbol\theta = \partial\alpha/\partial\boldsymbol\theta$
where $\alpha < 1-\beta$ and 0 elsewhere, and likewise for $\omega$; (5.4)
and (5.5) are otherwise unchanged. The min has a kink where
$\alpha = 1-\beta$, which happens where the part's surface coincides with
the inclusion's: the wall of an insert's hole. That hole comes from an
interface, not a parameter, so no gradient crosses the kink. A
parametrized face moving through an inclusion would see a one-sided
derivative there.

**Approximations.**

1. The inclusion's elasticity is $m E_0\hat{\mathbf D}$, the part's own
   scaled. This is exact for an isotropic part with the inclusion's
   Poisson's ratio. Otherwise the inclusion takes the part's anisotropy.
   That matters little when it is many times stiffer (brass in a print:
   $m \approx 28$), since it then deforms little.
2. In the one sub-cell layer either side of an inclusion's face, the
   stiffnesses add in proportion to the fills. That is exact for load
   along the face and too stiff for load across it, and the difference
   grows with $m$. On a bar in series (§13.1) it is 1.4–3.4% of the brass
   segment's effect at $h = 2$ mm (five voxels across) and 0.1% at
   $h = 1$ mm. A sharp inside test removes it for faces between sub-cells,
   but it jumps a whole sub-cell when a face passes through sub-cell
   centres (17% in the same test), and it leaves a $\tfrac78$-stiff layer
   round an insert. The smoothed fill is used.
3. Where an inclusion's face lies on the part's outer face (an insert
   flush with a mating face), both ramps are there: the outermost
   sub-cells keep $\tfrac18$ of the part's stiffness next to the
   inclusion's. That adds at most $\tfrac18 E_0$ in one sub-cell layer of
   that face, small beside $m E_0$.

### 5.6 The part's surface

The conditions of §3.9 need the surface's area in each sub-cell. In the
continuum, the gradient of a smoothed indicator is a layer whose integral
across the surface is the unit normal. The same is done here with the fill of
any material, $\hat\alpha = \alpha^{\text{p}} + \beta$ (there is no surface
between a part and its inclusion).

At every corner $\mathbf c$ of the sub-cell grid, let $\Delta_{\mathbf c,i}$ be
the jump of $\hat\alpha$ across $\mathbf c$ along axis $i$: the difference of the
means of the four sub-cells on either side. Each corner's jump is handed back
to the eight sub-cells around it in proportion to $\hat\alpha^2$:

$$
\mathbf A_{ek} = \Big(\frac{h}{n_c}\Big)^{2}\sum_{\mathbf c\ni(e,k)}\frac{\hat\alpha_{ek}^2}{\sum_{k'\ni\mathbf c}\hat\alpha_{k'}^2}\,\Delta_{\mathbf c},
\qquad
A_{ek} = \Big(\frac{h}{n_c}\Big)^{2}\sum_{\mathbf c\ni(e,k)}\frac{\hat\alpha_{ek}^2}{\sum_{k'\ni\mathbf c}\hat\alpha_{k'}^2}\,\lVert\Delta_{\mathbf c}\rVert_\delta,
\tag{5.7}
$$

with $\lVert\mathbf a\rVert_\delta = \sqrt{\lVert\mathbf a\rVert^2+\delta^2} - \delta$ and
$\delta = 10^{-4}$, which is differentiable at zero.

- **Exact vector area.** Along an axis the jumps telescope, so across a
  face they add up to exactly 1, and the vector area of a closed surface is
  zero.
- **Why $\hat\alpha^2$.** The load must land on material. In equal shares,
  half of a pressure would act on sub-cells that are nearly empty, at nodes held
  only by the void stiffness. On the pressurised tube of §13.1 that raised
  the compliance by 60%. The exponents 1 and 4 were tried, and neither
  is better overall.
- **The domain's boundary is not surface.** Beyond it the last sub-cell is
  repeated, so no jump is seen where the domain cuts the part, or at a
  symmetry plane.
- **Edges are cut.** The scalar area loses about a tenth of a sub-cell at
  each sharp edge, because a corner's jump there is the diagonal of the two
  faces' (§13.1).

This is jig's own construction. Finite-cell codes integrate over a
reconstructed surface instead, which needs a cut-cell mesh per design.
It needs $\hat\alpha$ at sub-cells, so it has no counterpart for the density
model: there, one value per element says nothing about where the surface
lies, and surface conditions are refused.

**Derivatives.** (5.7) is an explicit function of $\boldsymbol\alpha$ and its transpose is
applied exactly (`area_vjp`, `vector_vjp`). The chain to
$\boldsymbol\theta$ is (5.4).

---

## 6. Material model B: SIMP for density fields

Used by `Analysis.run_density`, which is what `generate` optimizes. This is
the modified SIMP model (Bendsøe 1989; Sigmund 2007):

$$
E(\bar\rho_e) = E_{\min} + \bar\rho_e^{\,p}\,(E_0 - E_{\min})
\quad\Longleftrightarrow\quad
s_{e1} = \epsilon + (1-\epsilon)\,\bar\rho_e^{\,p},\quad Q=1,
\tag{6.1}
$$

with $p = 3$. The other fields are $v_e = \bar\rho_e$ and
$\omega_{e1} = \bar\rho_e$, with one stress sample at the element centre
($\boldsymbol\xi = \mathbf 0$). The field partials of §7 are therefore
reused unchanged; only the chain to the variables differs:

$$
\frac{\mathrm dR}{\mathrm d\bar\rho_e} = \frac{\partial R}{\partial v_e} + (1-\epsilon)\,p\,\bar\rho_e^{\,p-1}\frac{\partial R}{\partial s_{e1}} + \frac{\partial R}{\partial \omega_{e1}} .
\tag{6.2}
$$

**Inclusions** (§5.5) enter at element level, with $\beta_e$ the element
mean of $\beta_{ek}$ and $m_e$ its fill-weighted mean modulus ratio. Here
$\bar\rho_e$ is the density of the element's volume outside the inclusion:

$$
s_{e1} = (1-\beta_e)\big(\epsilon + (1-\epsilon)\,\bar\rho_e^{\,p}\big) + \beta_e\,m_e,
\qquad
v_e = (1-\beta_e)\,\bar\rho_e,
\qquad
\omega_{e1} = \max(v_e,\ 10^{-9}),
\tag{6.3}
$$

and each term of (6.2) takes a factor $1-\beta_e$. There is no hole ramp in
a density field to double-count, so no min is needed. An insert's hole is a
void interface, so $\bar\rho_e = 0$ there and the element is the
inclusion's.

Penalization is correct for *design*: it makes intermediate densities
uneconomical and drives the design toward 0/1. It is wrong for *analysing* a
shape: penalized cut cells are too soft, 25–60% in our validation before
v0.2. That is why model A exists. The two models deliberately disagree on
grey material, and §12 handles the consequence.

---

## 7. Responses and sensitivities

Let $\varsigma$ be the symmetry factor (1, or 2 with a symmetry plane), and
$V_e = h^3$. All gradients below are partials with respect to the model
fields; (5.5) or (6.2) completes them.

### 7.1 Mass and volume

$$
M = \varsigma\, \varrho\, 10^{-9} \sum_e V_e\, v_e\ \ [\text{kg}],
\qquad
\mathcal V = \varsigma \sum_e V_e\, v_e\ \ [\text{mm}^3],
\qquad
\frac{\partial M}{\partial v_e} = \varsigma\,\varrho\,10^{-9} V_e .
\tag{7.1}
$$

The factor $10^{-9}$ converts mm³·kg/m³ to kg.

### 7.2 Compliance

$$
C = \varsigma\sum_{\ell\in\mathcal L_R}\mathbf f^{(\ell)\mathsf T}\mathbf u^{(\ell)},
\qquad
\frac{\partial C}{\partial s_{ek}} = -\varsigma\,E_0\sum_{\ell\in\mathcal L_R}\mathbf u_e^{(\ell)\mathsf T}\hat{\mathbf K}_k\mathbf u_e^{(\ell)} .
\tag{7.2}
$$

This is self-adjoint ($\boldsymbol\lambda^{(\ell)} = \mathbf u^{(\ell)}$).
With one case it is the classic $\varsigma\,\mathbf f^{\mathsf T}\mathbf u$.

### 7.3 Mean displacement of a region

$$
\delta = \mathbf l^{\mathsf T}\mathbf u^{(\ell)},
\qquad
\mathbf K\boldsymbol\lambda = \mathbf l,
\qquad
\frac{\partial\delta}{\partial s_{ek}} = -E_0\,\boldsymbol\lambda_e^{\mathsf T}\hat{\mathbf K}_k\mathbf u_e^{(\ell)} .
\tag{7.3}
$$

$\mathbf l$ averages the displacement along a unit direction $\mathbf d$
over the region's nodes, the mirror image included under symmetry (§3.5).
$\ell$ is the response's one load case (§3.7). A limit in every case is one
constraint per case, which keeps each exact rather than aggregating them.

**Displacement of a point tied to the region.** Something mounted on the
part (a motor's centre of mass, a shaft) moves with the region it is bolted
to, rotation included, and may lie outside the part. With `point`
$\mathbf x_p$, $\mathbf l$ is the nodal pattern (3.4a) of a unit force
$\mathbf d$ at $\mathbf x_p$:

$$
l_a = \frac{1}{N_\Gamma}\Big(\mathbf d + \big(\mathbf J_\Gamma^{-1}\big((\mathbf x_p - \bar{\mathbf x}_\Gamma)\times\mathbf d\big)\big)\times\mathbf r_a\Big),
\qquad
\delta_p = \mathbf l^{\mathsf T}\mathbf u^{(\ell)} = \mathbf d\cdot\big(\bar{\mathbf u}_\Gamma + \boldsymbol\vartheta_\Gamma\times(\mathbf x_p - \bar{\mathbf x}_\Gamma)\big),
\tag{7.3a}
$$

with $\bar{\mathbf u}_\Gamma = \frac{1}{N_\Gamma}\sum_a\mathbf u_a$ the mean motion
and $\boldsymbol\vartheta_\Gamma = \mathbf J_\Gamma^{-1}\frac{1}{N_\Gamma}\sum_a\mathbf r_a\times\mathbf u_a$
the least-squares rotation of the region's nodes. The second form follows
from the first with $(\mathbf a\times\mathbf r)\cdot\mathbf u = \mathbf a\cdot(\mathbf r\times\mathbf u)$
and $\mathbf J_\Gamma$ symmetric: it is the motion of an RBE3 reference
point, the transpose of its force distribution (reciprocity). For a rigid
motion of the region it is exact, and with $\mathbf x_p = \bar{\mathbf x}_\Gamma$
it is the mean displacement. It is linear in $\mathbf u$, so (7.3) applies
unchanged. Under symmetry, image nodes enter with the sign of their normal
component reversed, as for the mean.

### 7.4 General adjoint form

For any response $R(\mathbf u, \mathbf s, \boldsymbol\omega)$ with explicit
partials, solve one adjoint system per response and contract:

$$
\mathbf K\boldsymbol\lambda = \frac{\partial R}{\partial\mathbf u},
\qquad
\frac{\mathrm dR}{\mathrm ds_{ek}} = \frac{\partial R}{\partial s_{ek}} - E_0\,\boldsymbol\lambda_e^{\mathsf T}\hat{\mathbf K}_k\mathbf u_e .
\tag{7.4}
$$

The cost is one back-substitution per response with the existing factors.
Both backends solve every response's adjoint system in one solver call, as
one block of right-hand sides $[\partial R_1/\partial\mathbf u, \dots]$: with
PARDISO, a block of 64 costs 6 to 7 times less per right-hand side than 64
separate calls (80k to 170k DOFs), and the result is the same to round-off.
Without gradients no adjoint is solved. Responses are registered per backend
(`@NumpyBackend.implements`); a new response needs only $R$ and its partials.

A response of several load cases, $R(\{\mathbf u^{(\ell)}\}_{\ell\in\mathcal L_R}, \mathbf s, \boldsymbol\omega)$,
has one adjoint per case, all with the same factors, and the contractions add:

$$
\mathbf K\boldsymbol\lambda^{(\ell)} = \frac{\partial R}{\partial\mathbf u^{(\ell)}},
\qquad
\frac{\mathrm dR}{\mathrm ds_{ek}} = \frac{\partial R}{\partial s_{ek}} - E_0\sum_{\ell\in\mathcal L_R}\boldsymbol\lambda_e^{(\ell)\mathsf T}\hat{\mathbf K}_k\mathbf u_e^{(\ell)} .
\tag{7.4a}
$$

The material fields do not depend on the case, so a partial with respect to
them ($\partial R/\partial\omega_{ek}$ in (8.4), say) also sums over the cases.
(7.4a) is exact. The loads do not depend on the design, so no
$\partial\mathbf f/\partial\mathbf s$ term appears.

### 7.5 Reaction at a support

What a part puts on a support: a bolt's or insert's pull-out, the clamp
force on a mating face, the torque on an insert. Let $\tilde{\mathbf K}$ be
the full stiffness matrix with no supports applied, and $\mathcal H$ the
held DOFs (§3.4). At a held DOF, $\tilde{\mathbf K}\mathbf u - \mathbf f$ is
the force the support puts on the part; at a free DOF it is zero
(equilibrium). The part puts the opposite on the support, so

$$
T_\Gamma = \boldsymbol\gamma^{\mathsf T}\big(\mathbf f^{(\ell)} - \tilde{\mathbf K}\mathbf u^{(\ell)}\big),
\qquad
\boldsymbol\gamma_a =
\begin{cases}
\mathbf d & \text{force along } \mathbf d\ \ [\text{N}],\\
\mathbf d\times(\mathbf x_a - \mathbf x_c) & \text{moment about the axis through } \mathbf x_c \text{ along } \mathbf d\ \ [\text{N·mm}],
\end{cases}
\tag{7.5}
$$

for the nodes $a$ of the region $\Gamma$, restricted to $\mathcal H$
($\boldsymbol\gamma$ is zero at every other DOF). The moment form follows
from $\mathbf d\cdot\big((\mathbf x_a - \mathbf x_c)\times\mathbf R_a\big) = \mathbf R_a\cdot\big(\mathbf d\times(\mathbf x_a - \mathbf x_c)\big)$.
$\ell$ is the response's one load case, as for (7.3). A constant
$T_0$ (`offset`) may be added to $T_\Gamma$; `BoltHole.tension()` puts the
bolt's preload there (§9.1).

**Springs.** $\boldsymbol\gamma$ also covers the region's DOFs that have a
spring (3.4b). They are free, and $\tilde{\mathbf K}$ leaves the springs
out, so by (3.4b) $\mathbf f - \tilde{\mathbf K}\mathbf u = \mathbf K_s\mathbf u$
there: the force the part stretches the springs by, the same quantity as
at a held DOF. In the derivation below, equilibrium at the free DOFs is
then $\big((\tilde{\mathbf K} + \mathbf K_s)\mathbf u - \mathbf f\big)_f = \mathbf 0$
and $\mathbf K_{ff}$ is $(\tilde{\mathbf K} + \mathbf K_s)_{ff}$. The derivation needs
$\mathbf u = \mathbf 0$ only on $\mathcal H$, and $\mathbf K_s$ does not
depend on the design, so (7.5a) holds as written with $\boldsymbol\gamma$
nonzero on free DOFs.

**Sensitivity.** The supports hold $\mathbf u_{\mathcal H} = \mathbf 0$ for every design, and
$(\tilde{\mathbf K}\mathbf u - \mathbf f)_f = \mathbf 0$ gives
$\mathbf K_{ff}\,\partial\mathbf u_f/\partial s_{ek} = -\big(\partial\tilde{\mathbf K}/\partial s_{ek}\,\mathbf u\big)_f$. Then

$$
\frac{\mathrm dT_\Gamma}{\mathrm ds_{ek}}
= -E_0\,\boldsymbol\gamma_e^{\mathsf T}\hat{\mathbf K}_k\mathbf u_e - E_0\,\boldsymbol\lambda_e^{\mathsf T}\hat{\mathbf K}_k\mathbf u_e,
\qquad
\mathbf K_{ff}\boldsymbol\lambda_f = -\big(\tilde{\mathbf K}\boldsymbol\gamma\big)_f,\quad \boldsymbol\lambda_{\mathcal H} = \mathbf 0 .
\tag{7.5a}
$$

This is (7.4) with an explicit partial ($-\boldsymbol\gamma^{\mathsf T}\partial\tilde{\mathbf K}\mathbf u$)
and the adjoint load $-\tilde{\mathbf K}\boldsymbol\gamma$, which is nonzero
only at the free DOFs next to the region. It is exact. With one support the
reaction is fixed by statics and the gradient is zero; with several
supports, or a support and a symmetry plane, it says how the stiffness moves
load between them.

**Symmetry.** The reaction at a node's mirror image is the mirror of its
own. So an image at $\mathbf x_a'$ adds $\operatorname{diag}(1,-1,1)\,\boldsymbol\gamma(\mathbf x_a')$
to node $a$'s weight (for `symmetry="y"`; the reversed component is the
plane's normal). A node on the plane is its own image. The half model carries
half of its in-plane reaction, which therefore counts twice. Its normal
reaction is left out: in the full part it is zero by symmetry, and in the
half model it belongs to the plane's constraint, not to a support.

The adjoint load $-\tilde{\mathbf K}\boldsymbol\gamma$ does not depend on
$\mathbf u$.

### 7.6 Thermal strain

When a study has a temperature (§3.8) and its material expands, the strain
that makes stress is the total strain less the thermal one:

$$
\boldsymbol\sigma = \mathbf D\big(\mathbf B\mathbf u_e - \boldsymbol\alpha_T(\Theta - \Theta_0)\big),
\qquad
\Theta - \Theta_0 = \sum_{a=1}^{8} N_a\,(\Theta_a - \Theta_0),
\tag{7.6}
$$

with $\boldsymbol\alpha_T = (\alpha_x, \alpha_y, \alpha_z, 0, 0, 0)$ and $\Theta_0$
`Elasticity.stress_free_temperature`, 20 °C by default. Equilibrium then
has a second load:

$$
\mathbf K\mathbf u = \mathbf f + \mathbf f_\Theta,
\qquad
\mathbf f_{\Theta,e} = \sum_{k}\sum_{a=1}^{8} s_{ek}\,(\Theta_a - \Theta_0)\,\mathbf g_{ka},
\qquad
\mathbf g_{ka} = \int_{\text{sub-cell }k} N_a\,\mathbf B^{\mathsf T}\mathbf D_0\boldsymbol\alpha_T\,\mathrm dV .
\tag{7.6a}
$$

The load carries the stiffness weight $s_{ek}$, so it depends on the design
and vanishes with the material, down to the same $\epsilon$ as the
stiffness. In a density model it is penalized as $\mathbf K$ is
($\bar\rho^{\,p}$), so a free, uniformly heated element expands by
$\boldsymbol\alpha_T(\Theta-\Theta_0)$ at any density and carries no
stress. This is the thermal stress coefficient of Rodrigues & Fernandes
(1995) and Gao & Zhang (2010).

An inclusion has its own $\boldsymbol\alpha_T$. Its part of the weight,
$\beta_{ek} m$, multiplies its own $\mathbf D_0\boldsymbol\alpha_T^I$; that
load per kelvin is constant, since an inclusion is not designed.

**Which temperature.** $\Theta$ in (7.6) is the trilinear field itself, at
each integration and stress sample. Its gradient is one order higher than
the strain of a trilinear displacement can follow, so a linear temperature,
which a free body takes without stress, leaves a spurious stress inside each
element. The usual remedy is to use the element's mean temperature. Here it
is worse: on a free bar four elements deep with a linear temperature
through its depth, the tip deflection is +0.9% off with the trilinear
temperature and −10.6% with the mean, and the spurious stress is about a
fifth lower with the trilinear one. What is left falls in proportion to $h$
(§13.1).

**Sensitivity.** $\mathbf f_\Theta$ depends on the weights and on the
temperature, so the adjoint form (7.4) gains two terms. With
$\mathbf K\boldsymbol\lambda = \partial R/\partial\mathbf u$,

$$
\frac{\mathrm dR}{\mathrm ds_{ek}}\Big|_{\Theta}
= \frac{\partial R}{\partial s_{ek}} - E_0\,\boldsymbol\lambda_e^{\mathsf T}\hat{\mathbf K}_k\mathbf u_e
+ \sum_a(\Theta_a - \Theta_0)\,\boldsymbol\lambda_e^{\mathsf T}\mathbf g_{ka},
\qquad
\frac{\mathrm dR}{\mathrm d\Theta_a}
= \frac{\partial R}{\partial\Theta_a}
+ \sum_{e\ni a}\sum_k s_{ek}\,\boldsymbol\lambda_e^{\mathsf T}\mathbf g_{ka},
\tag{7.6b}
$$

summed over load cases as in (7.4a). The second is the source of the
temperature's own adjoint (§7.8).

**Responses that change.**

- *Compliance* stays $\mathbf f^{\mathsf T}\mathbf u$, the work of the
  mechanical loads, without $\mathbf f_\Theta$. It is then no longer
  self-adjoint. Its adjoint load is $\mathbf f$, so (7.2) gains the two
  terms above with $\boldsymbol\lambda$ the displacement under $\mathbf f$
  alone. It can be negative, when heat pushes against a load, so it is a
  poor measure of stiffness in a part whose thermal load dominates.
- *Reactions* (7.5) count the thermal load:
  $T_\Gamma = \boldsymbol\gamma^{\mathsf T}(\mathbf f + \mathbf f_\Theta - \tilde{\mathbf K}\mathbf u)$.
- *Stress* (8.1) is that of (7.6) at every sample, so (8.4) also has a
  partial with respect to $\boldsymbol\Theta$. The recovered surface stress
  (8.5) subtracts the thermal stress at each moved sample.

All are exact, apart from $c$ as before (§8.3).

### 7.7 Temperature responses

`MeanTemperature` is $\mathbf l^{\mathsf T}\boldsymbol\Theta^{(\ell)}$, with
$\mathbf l$ the average over a region's nodes. With one source and
every sink at one temperature, the mean rise where the heat enters is
proportional to the conductive compliance $\mathbf q^{\mathsf T}\boldsymbol\Theta$,
which is the standard objective for conduction (Bendsøe & Sigmund 2003).

`MaxTemperature` is a peak, aggregated as a stress is (8.3), over the rise
above the coldest temperature the conditions impose, $\Theta_{\min}$. It is
read at the points where stress is read, the sub-cell centres of a shape and
the element centres of a density:

$$
S_\Theta = \Theta_{\min} + c\,\Big(\sum_{\ell,e,k}\big(\alpha_{ek}^{\,q}\,\max(\Theta_{ek}^{(\ell)} - \Theta_{\min},\,0)\big)^P\Big)^{1/P},
\qquad
\Theta_{ek} = \sum_a N_a(\boldsymbol\xi_k)\,\Theta_a .
\tag{7.7}
$$

The weight $\alpha_{ek}^{\,q}$ plays the part of the stress relaxation (8.2):
the void has a temperature too, which should not count. The rise is used, not
the temperature, so that the result does not depend on where the scale has
its zero. Without a negative source nothing is colder than $\Theta_{\min}$
(the maximum principle), and the max does nothing. $c$ is recalibrated by
(8.3a). The reported peak is the hottest sample with $\alpha_{ek} \ge 1/2$
for a shape, and the largest term of (7.7) for a density.

Nodes are not read. Beside a heated surface the nodes just outside the
material carry on the gradient inside it, and read hotter than anything in
the part, even hotter than the gas that heats it.

### 7.8 Chained physics

Each physics takes the material fields $\boldsymbol\Psi = (\mathbf v, \mathbf s, \boldsymbol\omega, \boldsymbol\alpha)$ and the states of the
physics before it, and solves for its own state $\mathbf X_s$. When no two
need each other's states they can be put in an order $s = 1..n_s$, and the
gradient of any response follows by going through that order backwards.
Start from the response's own partials, $\bar{\mathbf X}_s = \partial R/\partial\mathbf X_s$
and $\bar{\boldsymbol\Psi} = \partial R/\partial\boldsymbol\Psi$, and for
$s = n_s, \dots, 1$:

$$
\mathbf A_s^{\mathsf T}\boldsymbol\lambda_s = \bar{\mathbf X}_s,
\qquad
\bar{\mathbf X}_r \mathrel{+}= -\Big(\frac{\partial\boldsymbol{\mathcal R}_s}{\partial\mathbf X_r}\Big)^{\!\mathsf T}\boldsymbol\lambda_s\quad (r < s),
\qquad
\bar{\boldsymbol\Psi} \mathrel{+}= -\Big(\frac{\partial\boldsymbol{\mathcal R}_s}{\partial\boldsymbol\Psi}\Big)^{\!\mathsf T}\boldsymbol\lambda_s,
\tag{7.8}
$$

where $\boldsymbol{\mathcal R}_s(\mathbf X_s, \mathbf X_{r<s}, \boldsymbol\Psi) = \mathbf 0$ is
the physics' discrete equation and
$\mathbf A_s = \partial\boldsymbol{\mathcal R}_s/\partial\mathbf X_s$. At the end
$\bar{\boldsymbol\Psi} = \mathrm dR/\mathrm d\boldsymbol\Psi$, and the chain to the
design variables (§5.4, §9.4) goes on from there. This is exact: it is
reverse-mode differentiation of the sequence of solves.

One step of (7.8) is one call of `PhysicsSolver.vjp`, so a physics only
has to know its own equation. For thermal stress the order is conduction,
then elasticity. Elasticity's step gives (7.6b), and conduction's takes
$\bar{\boldsymbol\Theta}$ and solves
$(\mathbf K_\Theta + \mathbf C_\Theta)\boldsymbol\lambda_\Theta = \bar{\boldsymbol\Theta}$
with zero at the held nodes, giving
$\mathrm dR/\mathrm ds^\Theta_{ek} \mathrel{+}= -k_0\,\boldsymbol\lambda_{\Theta,e}^{\mathsf T}\hat{\mathbf G}_k\boldsymbol\Theta_e$.

Physics that need each other's states (a fluid and the wall it heats) have
no such order. They have to be one physics that provides both states; jig
refuses the pair.

### 7.9 Films and pressure

The surface conditions are steps of (7.8), with the fill as the only design
field they read.

**Pressure.** The forces (3.10) have no equation to solve, so their step is the
transpose of (3.10). With $\bar{\mathbf f} = \boldsymbol\lambda$ from
elasticity,

$$
\frac{\partial R}{\partial\mathbf A_{ek}} = p_{\Gamma,ek}\sum_a N_a(\boldsymbol\xi_k)\,\boldsymbol\lambda_a,
\qquad
\frac{\partial R}{\partial p_{\Gamma,ek}} = \mathbf A_{ek}\cdot\sum_a N_a(\boldsymbol\xi_k)\,\boldsymbol\lambda_a,
\tag{7.9a}
$$

and both go on to the fill: the first by the transpose of (5.7), the second,
where a condition's pressure depends on the shape, by that condition's own.

**Films.** With $\mathbf A_\Theta\boldsymbol\lambda = \bar{\boldsymbol\Theta}$, and
$\Theta_{ek}$, $\lambda_{ek}$ the temperature and its adjoint at a sub-cell centre,

$$
\frac{\mathrm dR}{\mathrm d(h_fA)_{ek}} = \lambda_{ek}\,(\Theta_{f,ek} - \Theta_{ek}),
\qquad
\frac{\mathrm dR}{\mathrm d\Theta_{f,ek}} = \lambda_{ek}\,(h_fA)_{ek} .
\tag{7.9b}
$$

---

## 8. Stress: aggregation, relaxation, normalization, recovery

Stress is the hardest response. Jig follows the established route:

- **Relaxation**, to remove the singular optimum (Cheng & Guo 1997; the
  qp-approach of Bruggi 2008).
- **P-norm aggregation**, to replace a local maximum with one smooth
  function (Duysinx & Sigmund 1998).
- **Adaptive normalization**, to make the aggregate track the true peak
  (Le et al. 2010).
- **Regional constraints**, to restore locality (París et al. 2010; Le et
  al. 2010).

On top of that comes a shape-specific *recovery* of the reported peak.

### 8.1 Stress samples

Model A samples stress at the sub-cell centres. Model B samples it at the
element centre. In both cases the sample stress is the solid-material stress:

$$
\boldsymbol\sigma_{ek} = \mathbf D_0\mathbf B(\boldsymbol\xi_k)\,\mathbf u_e,
\qquad
\sigma^{\text{m}}_{ek} = \tfrac12\Big(\mathbf m^{\mathsf T}\boldsymbol\sigma_{ek}
+ \sqrt{(\mathbf m^{\mathsf T}\boldsymbol\sigma_{ek})^2
+ 4\,\boldsymbol\sigma_{ek}^{\mathsf T}\mathbf M\boldsymbol\sigma_{ek}}\Big) .
\tag{8.1}
$$

This is the "microscopic" stress of the stress-based topology optimization
literature: the stress the solid material would carry under that strain.
Each stress response (`StressResponse`) has its own measure
(`StressResponse.measure`, a `StressMeasure`): a positive semi-definite
quadratic form $\mathbf M$ and a linear term $\mathbf m$. With
$\mathbf m = \mathbf 0$, (8.1) is
$\sigma^{\text{m}} = \sqrt{\boldsymbol\sigma^{\mathsf T}\mathbf M\boldsymbol\sigma}$.

- `MaxVonMises`: $(\mathbf M, \mathbf m) = (\mathbf V, \mathbf 0)$, so
  $\sigma^{\text{m}} = \sigma^{\text{vm}}$ (MPa), for any material.
- `MaxFailureIndex`: $(\mathbf M, \mathbf m) = (\mathbf Y, \mathbf w)$ of the
  material (`ElasticMaterial.strength_measure`), so
  $\sigma^{\text{m}} = \sigma^{\text{fi}}$, dimensionless, 1 at strength.

For every $(\mathbf M, \mathbf m)$, (8.1) is non-negative, convex and
homogeneous of degree one in $\boldsymbol\sigma$: the square root is a
seminorm (of $\mathbf m\mathbf m^{\mathsf T} + 4\mathbf M$) and is never
less than $|\mathbf m^{\mathsf T}\boldsymbol\sigma|$. That is all §8.2–§8.7
need, so they apply to every measure unchanged.

**Failure index.** For an isotropic material with yield strength
$\sigma_y$ (`yield_strength`), $\mathbf Y = \mathbf V/\sigma_y^2$ and
$\mathbf w = \mathbf 0$, so $\sigma^{\text{fi}} = \sigma^{\text{vm}}/\sigma_y$.
For an orthotropic one, with tensile strengths $X_k$, compressive strengths
$X_k^{\text{c}}$ (magnitudes) and shear strengths $X_{kl}$, in material axes,

$$
\mathbf Y = \boldsymbol\Pi\big[\mathbf T\mathbf V\mathbf T\big],
\qquad
\mathbf T = \operatorname{diag}\Big(\frac1{\sqrt{X_1X_1^{\text{c}}}},\
\frac1{\sqrt{X_2X_2^{\text{c}}}},\ \frac1{\sqrt{X_3X_3^{\text{c}}}},\
\frac1{\sqrt3\,X_{23}},\ \frac1{\sqrt3\,X_{13}},\ \frac1{\sqrt3\,X_{12}}\Big),
\tag{8.1a}
$$

$$
\mathbf w = \boldsymbol\Pi\Big[\Big(\frac1{X_1} - \frac1{X_1^{\text{c}}},\
\frac1{X_2} - \frac1{X_2^{\text{c}}},\ \frac1{X_3} - \frac1{X_3^{\text{c}}},\
0,\ 0,\ 0\Big)\Big] .
\tag{8.1b}
$$

$\mathbf w^{\mathsf T}\boldsymbol\sigma + \boldsymbol\sigma^{\mathsf T}\mathbf Y\boldsymbol\sigma = 1$
is the Tsai–Wu criterion (Tsai & Wu 1971) with the interaction terms
$F_{kl} = -\tfrac12\sqrt{F_{kk}F_{ll}}$ that Tsai & Hahn (1980) recommend:
$\mathbf w$ holds Tsai–Wu's $F_k$, and $\mathbf Y$ its $F_{kk}$, $F_{kl}$ and
shear terms. That left side is not homogeneous, so jig does not aggregate
it. It reports the **inverse strength ratio** instead: the stress
$\boldsymbol\sigma$ reaches the criterion when multiplied by $\lambda > 0$
with $\lambda\,\mathbf w^{\mathsf T}\boldsymbol\sigma + \lambda^2\boldsymbol\sigma^{\mathsf T}\mathbf Y\boldsymbol\sigma = 1$,
and $1/\lambda$ is (8.1) with $(\mathbf M, \mathbf m) = (\mathbf Y, \mathbf w)$.
So $\sigma^{\text{fi}} = 1$ exactly where Tsai–Wu reads failure, and
$\sigma^{\text{fi}} = 0.5$ means the load can double. With
$X_k^{\text{c}} = X_k$, $\mathbf w = \mathbf 0$ and
$\sigma^{\text{fi}} = \sqrt{\boldsymbol\sigma^{\mathsf T}\mathbf Y\boldsymbol\sigma}$,
the von Mises measure of the stress scaled component by component by the
strengths. Its properties:

- **It reads each strength.** Uniaxial tension $\sigma$ along axis $k$ gives
  $\sigma/X_k$, compression $|\sigma|/X_k^{\text{c}}$, and shear in plane
  $kl$ gives $|\tau|/X_{kl}$: for uniaxial stress
  $(\mathbf w^{\mathsf T}\boldsymbol\sigma)^2 + 4\boldsymbol\sigma^{\mathsf T}\mathbf Y\boldsymbol\sigma
  = \sigma^2(1/X_k + 1/X_k^{\text{c}})^2$.
- **It reduces to von Mises.** With $X_k = X_k^{\text{c}} = \sigma_y$ and
  $X_{kl} = \sigma_y/\sqrt3$, $\mathbf Y = \mathbf V/\sigma_y^2$ and
  $\mathbf w = \mathbf 0$ exactly.
- **$\mathbf Y$ is positive semi-definite for any strengths**, because
  $\mathbf V$ is. Its null direction is
  $\boldsymbol\sigma \propto (\sqrt{X_1X_1^{\text{c}}}, \sqrt{X_2X_2^{\text{c}}}, \sqrt{X_3X_3^{\text{c}}}, 0, 0, 0)$
  in material axes, where $\sigma^{\text{fi}} = \max(\mathbf w^{\mathsf T}\boldsymbol\sigma, 0)$.
  With symmetric strengths it reads zero there, as hydrostatic stress does
  under von Mises. With $X_k < X_k^{\text{c}}$ on every axis (a printed
  polymer), triaxial tension in that direction now fails, as it should, and
  triaxial compression in it still reads zero.
- **Transverse isotropy is kept.** With $X_1 = X_2$,
  $X_1^{\text{c}} = X_2^{\text{c}}$ and $X_{12} = \sqrt{X_1X_1^{\text{c}}/3}$,
  $\sigma^{\text{fi}}$ does not change when a stress state turns about axis 3.
- **The mirror about y is kept** (§3.5): $\mathbf w$ has no shear terms.

*Why not Hill's criterion.* Hill (1948) with an isotropic layer plane
fixes the in-plane shear strength from $X_1$ and $X_3$, and its form is
positive semi-definite only if $X_3 \ge X_1/2$. A printed polymer is often
weaker than that across its layers. Then Hill reads zero or an imaginary
index for in-plane states such as $(\sigma, -\sigma, 0)$, so it would never
see them fail. (8.1a) has no such bound.

*Assumptions.* The Tsai–Hahn interaction is a default, not a measurement:
biaxial tests would fix $F_{kl}$, and few exist for printed polymers. The
criterion is fitted to uniaxial and shear strengths only, so under
combined stress it is an interpolation. Compressive strength is the
material's, not a buckling load: thin compressed members can buckle first
(§11.4). There is no damage, creep or temperature. Strength is a
material constant, not a function of the local layer quality.

### 8.2 Relaxation and mask

$$
\sigma_{ek}^{\text{r}} = \kappa_e\,\omega_{ek}^{\,q}\,\sigma^{\text{m}}_{ek},
\qquad q = \tfrac12 .
\tag{8.2}
$$

The factor $\omega^q$ makes void carry no stress, which removes the
singular-optima problem. $\kappa_e = 0$ in two cases:

- The element centre is within $\delta_{\text{bc}}$ (`ignore_near_bcs`) of a
  support or load node. These are the singular zones of §8.5.
- The element centre lies outside the `within` shape (regional constraints, §8.6).

### 8.3 P-norm aggregate with adaptive normalization

$$
S = c\,\Big(\sum_{e,k} \big(\sigma^{\text{r}}_{ek}\big)^P\Big)^{1/P},
\qquad P = 8 .
\tag{8.3}
$$

With several load cases (§3.7) the sum runs over the samples of every case
in $\mathcal L_R$ too, $\sum_{\ell\in\mathcal L_R}\sum_{e,k}(\sigma^{\text{r}(\ell)}_{ek})^P$:
one aggregate of the worst case, not one per case. The
reported peak $\sigma^\star$ is likewise the largest over those cases.

For numerical safety, (8.3) is evaluated as
$S = c\,\sigma^{\text{r}}_{\max}\big(\sum(\sigma^{\text{r}}/\sigma^{\text{r}}_{\max})^P\big)^{1/P}$.
The P-norm over-estimates the maximum by up to a factor $N^{1/P}$ (with $N$
the number of samples). The normalization $c$ corrects this. After each
evaluation, $c$ is reset so that $S$ equals the reported peak
$\sigma^{\star}$ (§8.4):

$$
c^{(t)} = (1-\gamma)\,c^{(t-1)} + \gamma\,\frac{\sigma^\star}{S/c}\Big|_{t},
\qquad
\gamma = \begin{cases} 1 & \text{parametric (between SLSQP rounds), verify, final report}\\ \tfrac12 & \text{generate (every iteration)}\end{cases}
\tag{8.3a}
$$

$c$ is treated as a constant when differentiating. The resulting gradient is
inconsistent by $\partial c/\partial(\cdot)$, which is standard practice
(Le et al. 2010) and acceptable because $c$ changes slowly. Because $S$ is
linear in $c$, rescaling needs no new solve. $c$ is solver state, held on
the `Analysis` (`stress_scales`), not on the response declaration.

### 8.4 Sensitivity of the aggregate

Write $A = \sum (\sigma^{\text{r}})^P$. Then
$\partial S / \partial\sigma^{\text{r}}_{ek} = c\,A^{1/P-1}(\sigma^{\text{r}}_{ek})^{P-1} =: \psi_{ek}$, and

$$
\frac{\partial S}{\partial\omega_{ek}} = \psi_{ek}\,\kappa_e\,q\,\omega_{ek}^{\,q-1}\sigma^{\text{m}}_{ek},
\qquad
\frac{\partial S}{\partial\mathbf u_e} = \sum_k \psi_{ek}\,\kappa_e\,\omega_{ek}^{\,q}\ \mathbf B_k^{\mathsf T}\mathbf D_0\,
\frac{\partial\sigma^{\text{m}}}{\partial\boldsymbol\sigma}\Big|_{\boldsymbol\sigma_{ek}} .
\tag{8.4}
$$

The stiffness partials then follow from the adjoint (7.4). With several
cases, (8.4) holds for each case's samples: $\partial S/\partial\omega_{ek}$
sums over the cases (the fill is shared), and each case gets its own
adjoint, (7.4a). The measure's
gradient comes from differentiating
$(\sigma^{\text{m}})^2 - (\mathbf m^{\mathsf T}\boldsymbol\sigma)\,\sigma^{\text{m}} - \boldsymbol\sigma^{\mathsf T}\mathbf M\boldsymbol\sigma = 0$,
of which (8.1) is the non-negative root:

$$
\frac{\partial\sigma^{\text{m}}}{\partial\boldsymbol\sigma}
= \frac{\sigma^{\text{m}}\,\mathbf m + 2\mathbf M\boldsymbol\sigma}{2\sigma^{\text{m}} - \mathbf m^{\mathsf T}\boldsymbol\sigma},
\qquad
\frac{\partial\sigma^{\text{m}}}{\partial\boldsymbol\sigma}\Big|_{\mathbf m = \mathbf 0}
= \frac{\mathbf M\boldsymbol\sigma}{\sigma^{\text{m}}} .
\tag{8.4a}
$$

The denominator is the square root in (8.1), positive wherever the stress
is not zero. The code evaluates the right-hand form when
$\mathbf m = \mathbf 0$, so von Mises and the symmetric index are computed
exactly as before (`StressMeasure.gradient`). (8.4) is exact for every
measure, apart from $c$ (§8.3).

### 8.5 Singularities and what $\delta_{\text{bc}}$ means

A rigid clamp or a uniformly spread nodal load is a stress singularity at
the region's edge: the peak there grows without bound as $h \to 0$. No layout
of material removes it. Excluding a zone of radius $\delta_{\text{bc}}$
(typically one voxel) is a modelling decision, not a numerical one. The
physical fix is a joint model (bolt preload, contact, or distributed
coupling); see §13.3.

### 8.6 Regional constraints

One aggregate over the whole part gives MMA a poor model of local stress. So
`generate` splits each global stress constraint into $K_r = 8$ regional ones:

- **Regions:** boxes $\{R_j\}$ formed by recursive bisection of the
  non-void element centres across their widest extent, with equal element
  counts. Cut planes fall between element layers, so the boxes partition the
  elements.
- **Constraints:** each region gets the mask $\kappa_e^{(j)} = \kappa_e\,[\mathbf x_e \in R_j]$,
  its own normalization $c_j$, and the same target $\hat g$.
- **Empty regions:** a region with $\kappa_e^{(j)} = 0$ on every element that
  can hold material gets no constraint (`split_stress`): it has no stress to
  limit, and without samples (8.3) reads $0/0$. This happens where
  $\delta_{\text{bc}}$ is about the size of a region, such as around a bolt.
  The elements are those of the grid the constraint is analysed on, which
  for the shape stage (§11.2) is not the density grid the boxes come from.
  The other regions are unchanged. If $\kappa_e = 0$ on the whole part, the
  constraint limits nothing and is refused (`ModelError`).
- **Reporting:** the global response is kept as a monitored quantity, used
  for reporting and for the check.

### 8.7 Reported peak: surface recovery (model A only)

The constrained aggregate is differentiable. The number *reported*, and
targeted by (8.3a), is a recovered peak $\sigma^\star$. For an explicit
shape it is computed in four steps.

1. **Projection to the surface.** Take each sample with
   $|\phi(\mathbf x_{ek})| < h/n_c$. Move it to the surface along the SDF
   normal and clamp it to its element:

   $$
   \mathbf x'_{ek} = \mathbf x_{ek} - \phi(\mathbf x_{ek})\,\mathbf n,
   \qquad
   \mathbf n = \frac{\nabla\phi}{\|\nabla\phi\|},
   $$

   with $\nabla\phi$ by central differences (step $10^{-3}h$). Then evaluate
   $\boldsymbol\sigma = \mathbf D_0\mathbf B(\boldsymbol\xi'_{ek})\mathbf u_e$
   there. Samples with $\phi \le 0$ keep their own point; all others are
   discarded.
2. **Anchoring rule.** A node is *anchored* if some element touching it has
   $v_e \ge 0.05$. An element is *readable* if all 8 of its nodes are
   anchored. A node held only by $E_{\min}$ moves arbitrarily, so the strain
   of an element that reaches such a node is meaningless.
3. **Slivers.** A readable element with $v_e < \tfrac14$ that lies on a member
   at least 2.5 elements deep is read from a corrected displacement, (8.5a)
   to (8.5d) below.
4. **Peak.**
   $$
   \sigma^\star = \max_e\ \kappa_e\,[e\ \text{readable}]\ \max_k \sigma^{\text{m}}(\mathbf x'_{ek}) .
   \tag{8.5}
   $$

**Why slivers need it.** The sub-cells of a face oblique to the grid are a
staircase, and a uniform stress along the face is not in balance with it. The
rest is small, but it acts on *outer* nodes, which only slivers touch and
little material holds, and moves them. In uniform tension on a flat face 17°
off the grid, elements 5 to 10% full read 21% high, 10 to 15% full 11% high, and
those over 25% full at most 3%. Leaving slivers out is no remedy: with two
elements to its radius, the peak at a hole's edge is in them, and without
them it read up to 25% low.

**The correction** (`Slivers`, `physics/slivers.py`) works on the solved
$\mathbf u$ and changes what is read, not the solution. Let $\mathbf n_e$ be
the outward unit normal of sliver $e$, from the linear fit of $\phi$ over its
sub-cells. Its *base* $\mathcal B_e$ is the elements $b$ with $v_b \ge \tfrac14$
among the 26 around it that lie under its surface, within 60° of
$-\mathbf n_e$. A trilinear element carries every quadratic displacement but
the nine pure terms $u_{i,jj}$ (Wilson's incompatible modes). They are
recovered for each base element from the strain gradient,

$$
u_{i,ii} = \partial_i\varepsilon_{ii},
\qquad
u_{i,jj} = \partial_j\gamma_{ij} - \partial_i\varepsilon_{jj}\quad (j \ne i),
\tag{8.5a}
$$

where $\boldsymbol\varepsilon$ is the linear function that best fits, with
weights $v_{b'}$, the strains at the centres of the elements $b'$ around $b$
with $v_{b'} \ge \tfrac14$. The element centre is where a trilinear element's
strain is most accurate (Zienkiewicz, Taylor & Zhu 2013). Along a direction
those centres do not span, the gradient is zero. An outer node $a$ is then
put where its nearest base elements, carried on past themselves, put it:

$$
u'_{a,i} = \sum_{b} w_{ab}\Big[\sum_{c=1}^{8} N_c(\boldsymbol\xi^b_a)\,u_{c,i}
+ \frac{h^2}{8}\sum_{j=1}^3 u^{(b)}_{i,jj}\big((\xi^b_{a,j})^2 - 1\big)\Big],
\qquad w_{ab} = \frac{v_b}{\sum_{b'} v_{b'}},
\tag{8.5b}
$$

with $\boldsymbol\xi^b_a$ the natural coordinates of $a$ in $b$, outside
$[-1,1]^3$. This is the discrete extension operator of the aggregated finite
element method (Badia, Verdugo & Martín 2018), with the quadratic terms
added, and applied after the solve instead of inside it. The sliver is read
with the terms its own shape functions lack,

$$
\boldsymbol\varepsilon(\boldsymbol\xi) = \mathbf B(\boldsymbol\xi)\,\mathbf u'_e
+ \Delta\boldsymbol\varepsilon(\boldsymbol\xi),
\qquad
\Delta u_{i,j} = \frac h2\,\bar u_{i,jj}\,\xi_j ,
\tag{8.5c}
$$

with $\bar u_{i,jj}$ the $v_b$-weighted mean over $\mathcal B_e$. (8.5b) and
(8.5c) reproduce every quadratic displacement exactly where the centres span
all three directions, whatever the outer nodes did. They use strain, not
stress, so they hold for every elasticity, and the thermal stress is
subtracted afterwards as before.

*Which slivers.* One is corrected only if $\mathcal B_e$ is not empty and

$$
\phi(\mathbf x_e^\Gamma - s\,h\,\mathbf n_e) < 0
\quad\text{for } s = 0.5, 1, \dots, 2.5,
\tag{8.5d}
$$

with $\mathbf x_e^\Gamma$ the point of the surface nearest its centre. In a
thinner member the elements under one face are cut by the other and know no
better: corrected all the same, a sheet two elements thick at 45° read its
bending stress 22% low instead of 1%. A sheet of slivers alone, and the root
of a thin rib, whose block is beside its surface and not under it, keep
their own reading. So do nodes that a support or an inclusion holds, and
nodes an uncorrected sliver shares. Across a symmetry plane the images count
as elements, so the half model reads what the whole does.

*Consistency.* $\sigma^\star$ has no gradient, before or after: it enters
through $c$ in (8.3a), which is not differentiated (§8.3). The threshold
$\tfrac14$ is not sharp: over 14 random placements of a 4 mm fillet at
$h = 1$ the error's root mean square was 4.0 to 4.2% for thresholds of 15 to
35%, against 8.6% uncorrected (measured on a prototype without (8.5d)).

For model B, $\sigma^\star = \max_{e,k} \sigma^{\text{r}}_{ek}$ (the relaxed
centre stress). This is the root of the model gap discussed in §12–13.

### 8.8 Strength that falls with temperature

A material whose `Thermal` has a `strength` table keeps the fraction
$\varphi(\Theta)$ of its strength at temperature $\Theta$: linear between the
table's points and constant beyond them. The fraction is the same in every
direction and sense. Where the study has a temperature, `MaxFailureIndex`
divides the index (8.1) by it at every sample:

$$
\sigma^{\text{fi}}_{ek} \leftarrow \frac{\sigma^{\text{fi}}_{ek}}{\varphi(\Theta_{ek})},
\qquad
\frac{\partial\sigma^{\text{fi}}_{ek}}{\partial\Theta_{ek}} = -\sigma^{\text{fi}}_{ek}\,\frac{\varphi'(\Theta_{ek})}{\varphi(\Theta_{ek})} .
\tag{8.6}
$$

This is right for every criterion of §8.1, because the index is homogeneous:
scaling every strength by $\varphi$ divides it by $\varphi$. The derivative adds to
the partial with respect to $\boldsymbol\Theta$ in §7.6; $\varphi'$ jumps at the
table's points. The recovered peak (8.5) uses the temperature at the moved
sample. `MaxVonMises` is a stress and does not change. The elastic constants
stay those of the cold material.

A failure index in a study with a temperature but no table is reported as
judged on the cold strength, as is one whose part leaves the table's range.

---

## 9. Design parametrization for generation: interfaces, filter, projection

This follows the three-field scheme of Wang, Lazarov & Sigmund (2011):
design variables $\boldsymbol\rho$, filtered $\tilde{\boldsymbol\rho}$,
physical $\bar{\boldsymbol\rho}$.

### 9.1 Interfaces and passive elements

Each interface compiles to a solid region, a void region, and boundary
conditions:

- **`BoltHole`:** boss solid, bore and head access void, mating annulus
  clamped. The `Fastener` sizes them. The boss radius is
  $\max(d_{\text{cl}}/2 + t_{\text{boss}},\ d_{\text{bear}}/2 + t_{\text{seat}})$,
  with $d_{\text{cl}}$ the clearance hole, $d_{\text{bear}}$ the head's or
  washer's outside diameter and $t_{\text{seat}}$ the seat margin (1 mm), so
  what bears on the seat always has material under it. The access void
  starts at the seat with diameter
  $\max(d_{\text{bear}},\ d_{\text{head}},\ d_{\text{tool}}) + 2$ mm, where a
  hex head's tool is a drive socket and a key-driven head's fits inside it.
  It runs on without end, or for the head height plus the tool's reach. A
  countersunk head sinks into the seat: the void adds a 90° cone from
  $d_{\text{head}}$ at the seat to $d_{\text{cl}}$ at depth
  $(d_{\text{head}} - d_{\text{cl}})/2$, and the boss must be at least
  $t_{\text{seat}}$ deeper than that.

  **The bolt.** With `stiffness` $k_b$ the bolt is a spring (3.4b) along
  the axis, its total $k_b$ spread over the seat (the annulus from
  $d_{\text{cl}}$ to $d_{\text{bear}}$ at the boss's inner end). The spring
  is grounded: the bolt's other end, in the wall's thread or a nut, is
  taken as rigid. The face stays held, the bonded stand-in for contact
  with the wall, valid while it is in compression. A load $F_A$ pulling
  the part off the wall then splits as the joint diagram says (VDI 2230).
  The bolt's tension rises by $\Phi F_A$, and the face's clamp force falls
  by $(1-\Phi)F_A$. Their difference is exactly $F_A$, by equilibrium. The
  load factor $\Phi$ comes out of the analysis, from the part's stiffness
  and where the load enters it, rather than from an assumed
  load-introduction factor. An M6 bolt through an 8 mm aluminium boss,
  pulled at the block's far face, gives $\Phi = 0.059$.

  The preload $F_{\text{pre}}$ is the bolt's tension once tightened.
  Tightening is force-controlled: the boss squeezes while the bolt turns,
  and only then does the bolt's length lock. Applied as a force on the
  seat, the preload would instead be partly taken back by the spring,
  which resists that squeeze (26% for the block above). The joint is
  linear, so the tightened state adds to the loaded one. Tension and clamp
  are therefore (7.5) reactions on the seat's spring and on the face, each
  plus $T_0 = F_{\text{pre}}$, and the preload is not a load. The boss's own
  squeeze under the head is not in the stress responses. It lies within
  the stress mask's support margin $\delta_{\text{bc}}$ (§8.5) of the seat.

  `Fastener.axial_stiffness(grip)` gives $k_b$ from the simplified
  resilience model of VDI 2230 Part 1. Each length of the bolt is taken at
  its own section:

$$
k_b = E_{\text{bolt}} \Big/ \left(\frac{l_{\text{head}} + l_{\text{end}}}{A_N}
      + \frac{L_{\text{grip}} + 0.5\,d_n}{A_3}\right),
\qquad A_N = \tfrac{\pi}{4} d_n^2,\quad A_3 = \tfrac{\pi}{4} d_3^2 .
\tag{9.1a}
$$

  Here $d_n$ is the nominal diameter and $d_3$ the minor diameter (ISO 724).
  The head counts as $l_{\text{head}} = 0.5\,d_n$ for a hex head and
  $0.4\,d_n$ for the others. The nut counts as $l_{\text{end}} = 0.4\,d_n$,
  or a tapped hole as $0.33\,d_n$, and the engaged thread as $0.5\,d_n$ at
  $A_3$. The grip is taken as fully threaded, the softest case. The proof
  load is the property class's proof stress (ISO 898-1; ISO 3506-1 for
  stainless) times the stress area $A_s$ of ISO 898-1. `BoltHole.tension()`
  is limited against it, and `clamp()` against a residual clamp force
  above zero.

  **The joint's checks** (`BoltHole.checks`, `jig.Joint.checks`). A joint in
  plastic can fail in four ways. Each is a function of reactions (7.5), so
  its sensitivity is (7.5a) with $\boldsymbol\gamma$ the sum of the
  reactions' $\boldsymbol\gamma$, weighted by the function's derivatives.
  Let bolt $i$ have the preload $F_{\text{pre},i}$. The load adds
  $\Delta T_i$ to its tension, takes $\Delta F_i$ off its face's clamp
  force, and puts the shear $\mathbf F_{\parallel i}$ and the moment
  $M_{\perp i}$ (about the bolt's axis) on its face.

  *What is left of the preload.* Plastic creeps under the head, and the
  bolt, which is much stiffer, hardly follows, so the preload falls to
  $\chi F_{\text{pre},i}$. The joint is judged at both ends of its life:
  the head's pressure and the bolt at $F_{\text{pre}}$, slip and opening at
  $\chi F_{\text{pre}}$. The default $\chi = 0.5$ (`preload_left`) is what
  screws driven into unfilled PA6 kept after 100 h at 20 °C and 50%
  humidity: about 0.5 kN of 1 kN. At 80 °C they kept a quarter (Tome 2000,
  §5.5.2). Those are plastic threads, not a clamped boss, and the preload
  goes on falling after 100 h. For printed PLA the one test found measures
  torque: M6 bolts loosened at 3.3% less than they were tightened with
  after 7 days at 23 °C (Amza et al. 2021, two PLA samples), and a torque is
  not a clamp force. So for PLA $\chi = 0.5$ is an assumption, probably on
  the safe side at room temperature and unproven near its softening at
  59 °C.

  *Crushing.* The mean pressure and the bolt's mean stress are

$$
p_i = \frac{F_{\text{pre},i} + \Delta T_i}{A_{\text{bear}}} \le \frac{X^{\text{c}}}{S_{\text F}},
\quad A_{\text{bear}} = \tfrac{\pi}{4}\big(d_{\text{bear}}^2 - d_{\text{cl}}^2\big),
\qquad
\sigma_i = \frac{F_{\text{pre},i} + \Delta T_i}{A_s} \le \frac{\sigma_{\text{proof}}}{S_{\text F}} .
\tag{9.1b}
$$

  $X^{\text{c}}$ is the strength in compression along the bolt's grid axis,
  read off the failure index (8.1), so a material without a compressive
  strength is judged with its tensile one. A hex head counts as the circle
  inside its flats. If $F_{\text{pre}}$ alone breaks either limit, no shape
  of the part can pass, and `checks` raises `ModelError` instead of
  returning constraints. A `Part` does so where the pressure is over
  $X^{\text{c}}$ itself.

  *Opening.* The face must stay shut under $S_{\text F}$ times the load,
  $S_{\text F}\,\Delta F_i \le \chi F_{\text{pre},i}$, which `clamp_left`
  states as a clamp force $\ge \chi F_{\text{pre},i}(1 - 1/S_{\text F})$.

  *Slip.* Write it as a preload that is needed, rather than as shear over
  friction, whose denominator vanishes and turns negative as the joint
  opens. One bolt in shear needs

$$
F_{\text{need}} = \frac{|\mathbf F_\parallel|}{\mu_{\text f}} + \Delta F
\ \le\ \frac{\chi F_{\text{pre}}}{S_{\text F}} ,
\tag{9.1c}
$$

  which is the statement that $S_{\text F}$ times the load does not slip,
  and grows steadily through $\Delta F = \chi F_{\text{pre}}$, where the
  face opens. The share of the friction in use is
  $S_{\text F}F_{\text{need}}/(\chi F_{\text{pre}})$.

  A joint slips as a group: friction at a face that has reached its limit
  stays there while the others take more. At fixed clamp forces that is
  perfect plasticity, so limit analysis applies. Let the wall-plane motion of
  the part be a velocity $\dot{\mathbf x}$ and a rate of turn
  $\dot\vartheta$, let $\mathbf F_\parallel$ and $M_\perp$ be the faces'
  total force and moment, and $\pi_i$ the bolts' preloads over their mean.
  The joint holds if no motion gains more work from the load than friction
  takes up, and it must stay shut:

$$
F_{\text{need}} = \max\left(\max_i \frac{\Delta F_i}{\pi_i},\ \
\max_{\dot{\mathbf x},\,\dot\vartheta}
\frac{\mathbf F_\parallel\cdot\dot{\mathbf x} + M_\perp\dot\vartheta + \mu_{\text f}\sum_i \Delta F_i\,\bar v_i}
{\mu_{\text f}\sum_i \pi_i\,\bar v_i}\right).
\tag{9.1d}
$$

  $\bar v_i(\dot{\mathbf x}, \dot\vartheta)$ is the mean speed of the face's
  friction. Friction is put on the edge of the bore, a circle of radius
  $d_{\text{cl}}/2$. A convex function's mean over a circle grows with the
  radius, so any pressure spread evenly round the bolt resists turning at
  least as well. With $a_i$ the speed of the circle's centre and
  $b_i = |\dot\vartheta| d_{\text{cl}}/2$,

$$
\bar v_i = \tfrac{2}{\pi}(a_i + b_i)\,E(m_i), \qquad m_i = \frac{4 a_i b_i}{(a_i + b_i)^2},
\tag{9.1e}
$$

  with $E$ the complete elliptic integral of the second kind of parameter
  $m_i$. For one bolt without a moment (9.1d) is (9.1c). Where every face is
  shut, the motions whose quotient exceeds a given value form a convex
  cone, so the maximum has no rivals; `least_preload` climbs to it from the
  best of 401 directions. By the envelope theorem the derivatives are the
  quotient's at the maximizing motion held fixed:
  $\dot{\mathbf x}/(\mu_{\text f}\sum\pi_i\bar v_i)$ with respect to
  $\mathbf F_\parallel$, $\dot\vartheta/(\mu_{\text f}\sum\pi_i\bar v_i)$ to
  $M_\perp$ and $\bar v_i/\sum\pi_j\bar v_j$ to $\Delta F_i$. They are exact,
  with kinks where the two branches meet and at zero shear, where the
  derivative with respect to the shear is taken as 0.

  `Joint(bolts).checks` judges the group. `bolt.checks` is (9.1d) for one
  bolt with the shear the elastic analysis gives it. If every bolt passes
  alone, the group passes, because those shears balance the load; the
  reverse does not hold.

  *A joint that may slip* (`slips=True`) drops the slip check. The bolt then
  carries its shear, $\sqrt{\sigma_i^2 + 3(|\mathbf F_{\parallel i}|/A_s)^2}
  \le \sigma_{\text{proof}}/S_{\text F}$, and presses on its hole's wall
  with $|\mathbf F_{\parallel i}|/(d_n L_{\text{boss}})$, against the lower
  $X^{\text{c}}$ of the two directions in the plane, where $L_{\text{boss}}$
  is the boss's depth.

  *Where the checks err.*
  - The held face pulls as well as it pushes, and there is no prying. An edge
    that would lift is held, so the bolt's tension reads low and the clamp
    force's total can hide a gap: unsafe near opening. Keep `clamp_left`
    well above zero.
  - $p_i$ is a mean. The pressure peaks at the bore, and the chamfer under
    a head takes some area away: both unsafe. A washer is taken as stiff
    enough to spread the load over its whole face.
  - $\mu_{\text f} = 0.2$ is an assumption, below what was measured dry:
    0.47 to 0.62 for printed PLA on steel at rest, at pressures up to
    0.1 MPa (Kujawa 2025), and about 0.30 for PA6 on smooth steel at 10 MPa
    (*Lubricants* 7(2), 17, 2019), where friction fell as the pressure rose.
    Both are on steel: a painted, oiled or greased wall needs its own number.
  - Friction under the head is left out: safe.
  - Tensile strength for compression is safe. Heat is not looked at:
    strengths, $\chi$ and $\mu_{\text f}$ are those of a cool joint.
  - After slip the bolts share the shear as the elastic model says. In
    clearance holes one bolt can touch first and take more: unsafe.
  - The bolt's torsion from tightening and its bending are left out.

- **`HeatSetInsert`:** boss solid (the insert's radius plus a wall, its
  length plus the pilot hole's extra depth plus a floor), pilot hole void,
  and the insert itself an inclusion (§5.5) filling the hole to the
  insert's length. It is modelled solid: the screw fills its bore. Two
  regions carry its loads, the screw (nodes within the thread's radius,
  along the insert) and the face (the mating annulus round it). As a mount
  (`fixed=True`) the screw is held, and the face too unless
  `clamp_face=False`. As a load (`fixed=False`) the screw's force and moment
  reach the part as a `RemoteLoad` over the screw region. A preload $F_{\text{pre}}$ is
  the pair $F_{\text{pre}}\hat{\mathbf n}$ on the screw and $-F_{\text{pre}}\hat{\mathbf n}$ on the
  face; on a held screw the support supplies the first half, so only the
  face's push is applied. `pull_out()` and `torque_out()` are reactions
  (§7.5) on the screw region, to hold below the insert's rated pull-out
  force and torque. They are a bonded insert's: the model has no slip or
  thread contact.
- **`LoadPad`:** pad solid, face loaded.
- **`KeepOut`:** void.
- **`KeepIn`:** solid.

**Every mount carries a share.** A rigid mount that the design does not need is
left standing by itself: its boss is solid by decree and its face is held. So
`generate` adds a constraint for each required mount $m$ (a fixed `BoltHole` or
`HeatSetInsert`), where the part has two or more:

$$
\Bigl(\frac1{n_c}\sum_c \Bigl(\frac{|\mathbf R_{mc}|}{P_{mc}}\Bigr)^{8}\Bigr)^{1/8} \ge \kappa_{\text m},
\qquad
\mathbf P_{mc} = \frac{\mathbf F_c}{n} + \bigl(\mathbf J^{+}\mathbf M_c\bigr)\times\mathbf r_m,
\quad
\mathbf J = \sum_m |\mathbf r_m|^2\mathbf I - \mathbf r_m\mathbf r_m^{\mathsf T}.
\tag{9.1f}
$$

$\mathbf R_{mc}$ is the mount's reaction in load case $c$ (§7.5), and
$\mathbf P_{mc}$ what it would be if all $n$ mounts were equally stiff pins: the
elastic bolt group of the textbooks, with $\mathbf F_c$ the load, $\mathbf M_c$ its
moment about the mounts' centre, $\mathbf r_m$ the mount's place from there and $+$ the
pseudo-inverse. $P_{mc}$ is $|\mathbf P_{mc}|$, and at least half the mounts' mean, so
that one which statics would leave idle is asked for something. Cases that
load the group less than a tenth as much as the heaviest are left out. The left
side is a smooth maximum over the cases that never reads high.

It is the real load that the mount must carry, so the arm to it is sized by the same
stress limits as the rest of the part. $\kappa_{\text m}$ is `Part.mount_share`, 0.25. On 13
generated parts the mounts that were reached read 0.35 to 1.84, and the three
that nothing reached 0. A joint held by contact (`contact=True`) has no such
constraint, since its bolt's tension is mostly preload; the checks' count of
pieces (§12.2) still applies.

The body-fitted check reads it within 7% on those parts, one hook within 23%. For a mount that
carries only a few percent of the load a random mesh adds sideways reactions
of the same size, which cancel between mounts.

A mount with `required=False` is free of this. The density stage is run ahead
without checks, the optional mounts on a piece of their own are taken out of the part, and
that repeats until none is; then the design starts from what is left.

The constraint can steer the optimizer even where it ends up slack. A column pressed
onto two bolts, both at 1.06, came out at 53.0 g with it and 46.2 g without.

Classification uses element centres $\mathbf x_e$:

$$
\mathcal V = \{e : \min_j \phi_{\text{void},j}(\mathbf x_e) \le 0\} \cup \{e : \phi_{\text{env}}(\mathbf x_e) > 0\},
\qquad
\mathcal S = \{e : \min_j \phi_{\text{solid},j}(\mathbf x_e) \le 0\} \setminus \mathcal V,
\qquad
\mathcal F = \text{rest}.
\tag{9.1}
$$

Void wins over solid. Passive elements hold fixed physical densities
($\bar\rho_e = 1$ on $\mathcal S$, $0$ on $\mathcal V$), and only
$\mathcal F$ carries variables. The full-length vector $\mathbf x$ is
$\rho$ on $\mathcal F$, 1 on $\mathcal S$, 0 on $\mathcal V$.

### 9.2 Density filter

This is the linear "hat" filter (Bruns & Tortorelli 2001; Bourdin 2001):

$$
\tilde\rho_e = \sum_{i} H_{ei}\,x_i,
\qquad
H_{ei} = \frac{\max\big(0,\ r - \|\mathbf x_e - \mathbf x_i\|\big)}{\sum_j \max\big(0,\ r - \|\mathbf x_e - \mathbf x_j\|\big)},
\qquad
r = \max\big(\texttt{min\_feature},\ \texttt{min\_thickness},\ 1.5h\big).
\tag{9.2}
$$

Neighbours outside the grid are dropped, and the weights are renormalized.
Passive elements take part in the filter as fixed values, so material blends
smoothly into bosses and pads. The filter gives:

- mesh-independence;
- no checkerboards;
- an approximate minimum length scale for solid members, about $r$.

It does *not* guarantee a minimum length scale (§13.3).

### 9.3 Projection

This is the smoothed Heaviside of Wang, Lazarov & Sigmund (2011), applied on
$\mathcal F$:

$$
\bar\rho_e = \frac{\tanh(\beta\eta) + \tanh\big(\beta(\tilde\rho_e - \eta)\big)}{\tanh(\beta\eta) + \tanh\big(\beta(1-\eta)\big)},
\qquad
\frac{\partial\bar\rho_e}{\partial\tilde\rho_e} = \frac{\beta\,\operatorname{sech}^2\big(\beta(\tilde\rho_e-\eta)\big)}{\tanh(\beta\eta) + \tanh\big(\beta(1-\eta)\big)},
\qquad \eta = \tfrac12 .
\tag{9.3}
$$

### 9.4 Chain rule to the design variables

With $\mathbf P = \operatorname{diag}(\partial\bar\rho_e/\partial\tilde\rho_e \cdot [e\in\mathcal F])$:

$$
\frac{\mathrm dR}{\mathrm d\boldsymbol\rho} = \Big[\mathbf H^{\mathsf T}\,\mathbf P\,\frac{\mathrm dR}{\mathrm d\bar{\boldsymbol\rho}}\Big]_{\mathcal F}.
\tag{9.4}
$$

This chain is applied in NumPy, outside the backend. Any backend that
returns $\mathrm dR/\mathrm d\bar{\boldsymbol\rho}$ (6.2) supports generation.

### 9.5 Continuation

$\beta$ starts at 1 and doubles, up to $\beta_{\max} = 16$. A doubling
happens after `beta_every` iterations (40 by default), or sooner if
$\max|\Delta\rho| <$ `tol` (0.01). At each doubling:

- the MMA move limit becomes $m = m_0 \min(1, 4/\beta)$;
- the asymptote history is reset (§10.1).

A steep projection turns small steps in $\boldsymbol\rho$ into large jumps
in $\bar{\boldsymbol\rho}$. The run stops when $\beta = \beta_{\max}$ and
$\max|\Delta\rho| <$ `tol`, or at `maxiter`.

**Provenance.** The schedule ($\beta$ doubled, move limit proportional to
$4/\beta$) is jig's choice, made in the manner of Wang, Lazarov & Sigmund
(2011) and later work, which raise $\beta$ in steps during the run. Each
paper uses its own schedule, so there is no standard one to adopt; it is
kept and labelled (§13.4). It lives in `_generate` (the doubling) and in
`MMAOptimizer.phase` and `OCOptimizer.phase` (the move limit).

**Grey level**, reported as a diagnostic:
$\mathcal G = \frac{1}{n}\sum_{e\in\mathcal F} 4\bar\rho_e(1-\bar\rho_e) \in [0,1]$.

### 9.6 Print direction and overhang

`Process(build=...)` names the build direction $\hat{\mathbf b}$, one of the six
axis directions, and `max_overhang` limits how far a surface may lean. The
**overhang angle** of a surface with outward normal $\mathbf n$ is measured
from the vertical,

$$
\psi_{\text{oh}} = \arcsin(-\mathbf n\cdot\hat{\mathbf b}),
\tag{9.5}
$$

so $0°$ is an upright wall and $90°$ a flat ceiling. Only $\psi_{\text{oh}} > 0$ faces
down. An orthotropic material whose axis 3 is not along $\hat{\mathbf b}$ is
refused (`Part`), because its raster direction cannot be guessed.

**The filter** is Langelaar's (2016, 2017). Take the layers of voxels
$k = 0, 1, \dots$ from the plate up. A voxel $e$ in layer $k > 0$ is held up
by the five voxels $\mathcal N_e$ of layer $k-1$: the one below it and that
one's four neighbours. On cubes this is a limit of $45°$ along the two axes
of the layer, and a stricter one, $35°$, along its diagonals. With
$\bar\rho_e$ the *blueprint* density of (9.3) and $\xi_e$ the *printed* one,

$$
s_e = \min\Big(1,\ \Big(\sum_{i\in\mathcal N_e}\xi_i^{P_\xi}\Big)^{1/Q_\xi}\Big),
\qquad P_\xi = 40,\quad Q_\xi = P_\xi + \frac{\ln 5}{\ln 0.5},
\tag{9.6}
$$

$$
\xi_e = \tfrac12\Big(\bar\rho_e + s_e - \sqrt{(\bar\rho_e - s_e)^2 + 4c_\xi\,\bar\rho_e s_e}
 + 4\sqrt{c_\xi}\,\frac{\bar\rho_e s_e}{\bar\rho_e + s_e}\Big),
\qquad c_\xi = 2.5\times10^{-5},
\tag{9.7}
$$

smooth forms of $\max_i \xi_i$ and $\min(\bar\rho_e, s_e)$. $s_e = 1$ in the
layer on the plate. $\xi$ replaces $\bar\rho$ in everything the backend
sees. Two details depart from the papers, whose minimum has a constant
$\varepsilon = 10^{-4}$ in place of $4c_\xi\bar\rho_e s_e$, and
$\sqrt\varepsilon$ in place of the last term:

- That form gives an empty voxel on top of material a density of
  $\sqrt\varepsilon/2 = 0.005$. (9.7) gives exactly 0 there, so what is void
  in the blueprint stays void in the print. The two agree wherever
  $\bar\rho_e = s_e$.
- Five full voxels hold up $5^{1/Q_\xi} = 1.044$, which prints densities up
  to 0.5% above 1 (Langelaar 2017, §3.4.2). The cap at 1 in (9.6) removes that.

**The order** is density filter, projection, AM filter. The AM filter goes
last, as Langelaar (2017, §2.3) says it should: a density filter after it
would smear material over empty voxels, and the result would no longer be
printable. Projecting first also gives (9.6) and (9.7) densities near 0
and 1, where they are close to the exact maximum and minimum.

**Sensitivity**, exact. For $\mathrm dR/\mathrm d\boldsymbol\xi$ from the
backend, sweep from the top layer down, starting with
$\lambda_e = \mathrm dR/\mathrm d\xi_e$:

$$
\frac{\mathrm dR}{\mathrm d\bar\rho_e} = \lambda_e\frac{\partial\xi_e}{\partial\bar\rho_e},
\qquad
\lambda_i \mathrel{+}= \lambda_e\,\frac{\partial\xi_e}{\partial s_e}\,\frac{\partial s_e}{\partial\xi_i}
\quad (i\in\mathcal N_e),
\qquad
\frac{\partial s_e}{\partial\xi_i} = \frac{P_\xi}{Q_\xi}\,\frac{s_e}{\xi_i}\,\frac{\xi_i^{P_\xi}}{\sum_j\xi_j^{P_\xi}},
\tag{9.8}
$$

with $\partial s_e/\partial\xi_i = 0$ where the cap holds. Then (9.4)
applies with $\mathrm dR/\mathrm d\bar{\boldsymbol\rho}$ as given here.

**Passive elements.** Required voids have $\xi_e = 0$ and hold nothing up.
Required solids have $\xi_e = 1$ whatever is below them, and hold up what is
above: the part has them in any case, and support under them can be added by
the slicer. If they were filtered too, a least-mass run would gain by
leaving a boss in the air, because the model would drop its mass while the
shape keeps it. So the driver has to ask for material under them. Let
$\mathcal S_\downarrow$ be the solids with no solid among $\mathcal N_e$, that *can*
be held up: those with $s_e > 0$ when every free voxel is full. Their
shortfall, near the worst one, is

$$
U = \Big(\frac{1}{|\mathcal S_\downarrow|}\sum_{e\in\mathcal S_\downarrow}(1 - s_e)^{8} + 0.05^{8}\Big)^{1/8} - 0.05,
\tag{9.9}
$$

and the optimizer minimizes

$$
f_0 = \frac{\pm R_0}{|R_0^{(0)}|} + U .
\tag{9.10}
$$

This is a penalty and not a constraint, so it works with every optimizer
(optimality criteria take one constraint), and it cannot make a problem infeasible: if a mass limit
is too small to hold a boss up, the boss hangs and the print check says so.
Its weight, 1, is jig's choice. One unsupported voxel in 30 costs
$30^{-1/8} - 0.05 \approx 0.6$ of the starting objective.
Solids that nothing can hold up, because the space under them must stay
empty (a pad over a tool's path), are left out of $U$ and reported
(`PrintCheck.unsupportable`).

**The plate** lies under the lowest layer that has any element outside
$\mathcal V$: the bottom of the design space, wherever the domain begins.
Every piece of generated material then reaches down to it. It is not at the
part's own lowest point, which is known only at the end and jumps as the
design changes. If the part should stand higher, raise the domain's floor or
the envelope's.

**Mirror planes.** If the plane contains $\mathbf b$, the image of a voxel at
the plane is among its five supports, and the half model prints exactly as
half of the whole. If the plane is across $\mathbf b$, the lower half is the upper
half's image, so in the half that is modelled every voxel must be held up
from *both* sides. Two sweeps do that: from the outer face to the plane,
then back. With the exact minimum and maximum the second undoes nothing of
the first. If $w$ holds up $v$ from outside, then $v$ is one of the five that hold
up $w$ from inside, so $w$ stays if $v$ does. Such a part can lean over
neither way, a stricter demand than an unsymmetric one has to meet;
`symmetry=None` lifts it. On the generative bracket on a 5 mm grid lifting
it saved nothing (§13.1).

**The shape** is cut from $\tilde{\boldsymbol\rho}$ (§11), which knows
nothing of the filter. With a limit it is cut from the exact filter's
$\xi$ of $\tilde{\boldsymbol\rho}$ instead. Exact minima and maxima commute
with a cut at any level $\tau$, so the voxels above $\tau$ can be printed,
whatever $\tau$ the volume match (11.3) picks. The zero padding of §11 is
left out on the plate's side, where it would round the part's foot off.

**Other angles.** A cubic voxel's five supports mean $45°$ and nothing
else. A limit above $45°$ is held by keeping to $45°$; one below is refused.

**The print check** (`overhangs`) measures the final surface, not the
density, on a triangle mesh: the area with
$\psi_{\text{oh}} > \texttt{max\_overhang} + 5°$, by connected patch. The part stands
on its own lowest point, and faces wholly within 0.3 mm of it (a first
layer) rest on the plate. The 5° are for the waviness of a surface cut from
voxels. Nothing is excused as a bridge: each patch has its place and its
*reach*, the largest distance from one of its faces to its edge, so a bridge of
span $\ell_b$ has reach $\ell_b/2$. A patch or a point whose surroundings all lie
higher starts in mid-air and is counted. The check is reported and is not
part of `feasible`: the roof of any horizontal bore overhangs, and prints.

---

## 10. Optimizers

In generation the driver and the optimizer split the work. `generate` owns
the problem: the map $\mathbf z \mapsto \bar{\boldsymbol\rho}$ (§9.4), the
analyses, the stress normalization $c$ (§8.3), the continuation in $\beta$
(§9.5) and the targets $\hat g_i$ (§12). Each iteration it hands the
optimizer the normalized problem of §10.1: $f_0$, $f_i$ and their
gradients in $\mathbf z$ at the current design. The optimizer returns the
next design. This is the protocol in `optimizers.py`.

Between iterations the problem can change under the optimizer in two ways:
$\beta$ doubles, or a shape check re-aims $\hat g_i$. Either way, the
history the optimizer has built up (MMA's asymptotes, a quasi-Newton
matrix) no longer describes the problem. `generate` signals both changes,
and the optimizer decides what to discard (`Optimizer.phase`).

An optimizer that needs more than one analysis per iteration (GCMMA's
conservative inner loop, a line search) evaluates trial designs through a
probe $\mathbf z \mapsto (f_0, \mathbf f)$, which runs without gradients and
with $\beta$, $\hat g_i$ and $c$ frozen. Within an iteration the problem is
therefore fixed, which line searches and inner loops assume. Between
iterations $c$ is still recalibrated, and every probe is counted as an
analysis.

### 10.1 MMA (generation)

This is the Method of Moving Asymptotes (Svanberg 1987), in the 2007
formulation, for problem (2.2). The problem is normalized as:

- **objective:** $f_0 = \pm f / |f(\boldsymbol\rho^{(0)})|$ (sign $-$ for `Maximize`);
- **constraints:** with $\sigma_i = +1$ for $\le$ and $-1$ for $\ge$,

$$
f_i =
\begin{cases}
\sigma_i \operatorname{sgn}(\hat g_i)\,\big(g_i/\hat g_i - 1\big) & |\hat g_i| \ge 10^{-3}\,\bar s_i\\[1mm]
\sigma_i\,(g_i - \hat g_i)/\bar s_i & \text{otherwise}
\end{cases}
\qquad
\bar s_i =
\begin{cases}
|\bar g_i| & \bar g_i \ne 0\\
|g_i^{(0)}| & \bar g_i = 0,\ |g_i^{(0)}| > 10^{-6}\\
1 & \text{otherwise.}
\end{cases}
\tag{10.0}
$$

$f_i \le 0$ where the target is met, whatever its sign. Dividing by a
negative $\hat g_i$ turns the inequality round, which
$\operatorname{sgn}(\hat g_i)$ undoes, so a sag $\le 0.1$ mm and an upward
motion $\ge -0.1$ mm are the same $f_i$. A target of zero, or one that §12
has re-aimed to next to nothing, is no scale: the constraint is then
measured against $\bar s_i$, the limit's own magnitude or, for a zero
limit, the response's first value in the run, $g_i^{(0)}$ (so that a clamp
force in kN is not normalized by 1 N). The $10^{-6}$, in the response's
unit, keeps a first value that is only round-off from becoming the scale.

At iterate $\mathbf x^{(t)}$, each function is replaced by the convex,
separable approximation

$$
\tilde f_i(\mathbf x) = \sum_j\Big(\frac{p_{ij}}{U_j - x_j} + \frac{q_{ij}}{x_j - L_j}\Big) + r_i,
\qquad
\begin{aligned}
p_{ij} &= (U_j - x_j^{(t)})^2\big(1.001\,(\partial_j f_i)^+ + 0.001\,(\partial_j f_i)^- + \tfrac{10^{-5}}{x_j^{\max}-x_j^{\min}}\big),\\
q_{ij} &= (x_j^{(t)} - L_j)^2\big(0.001\,(\partial_j f_i)^+ + 1.001\,(\partial_j f_i)^- + \tfrac{10^{-5}}{x_j^{\max}-x_j^{\min}}\big),
\end{aligned}
\tag{10.1}
$$

with $r_i$ chosen so that $\tilde f_i(\mathbf x^{(t)}) = f_i(\mathbf x^{(t)})$.
A constraint with $f_i > 100$, a part cut through for instance, enters as
$100$ with its gradient scaled alike: the same constraint, in the range
Svanberg recommends. At $10^4$ the subproblem's Newton steps broke down.

**Asymptotes.** Let $\Delta = x^{\max} - x^{\min}$.

- First two iterations: $L_j, U_j = x_j \mp 0.5\Delta$.
- After that: $L_j = x_j - \gamma_j(x_j^{(t-1)} - L_j^{(t-1)})$, and $U_j$ likewise.
  The factor $\gamma_j$ is 1.2, 0.7 or 1, according to the sign of
  $(x^{(t)}_j - x^{(t-1)}_j)(x^{(t-1)}_j - x^{(t-2)}_j)$.
- Clamped to $x_j - L_j \in [0.01\Delta,\ 10\Delta]$.

**Move limits.** $x_j \in [\alpha_j,\beta_j]$ with
$\alpha_j = \max(x_j^{\min},\ L_j + 0.1(x_j - L_j),\ x_j - m\Delta)$, and
$\beta_j$ likewise.

**Subproblem.** With the artificial variables $a_0 = 1$, $a_i = 0$,
$c_i = 1000$, $d_i = 1$:

$$
\min_{\mathbf x,\mathbf y,z}\ \tilde f_0(\mathbf x) + a_0 z + \sum_i\big(c_i y_i + \tfrac12 d_i y_i^2\big)
\quad\text{s.t.}\quad \tilde f_i(\mathbf x) - a_i z - y_i \le 0,\ \ \boldsymbol\alpha\le\mathbf x\le\boldsymbol\beta,\ \ \mathbf y, z \ge 0 .
\tag{10.2}
$$

It is solved exactly by a primal-dual interior-point Newton method. The
$m \ll n$ structure means only an $(m+1)\times(m+1)$ dense system is solved.
For feasible problems, $\mathbf y \to 0$.

**Settings.**

- **Move limit:** $m_0 = 0.2$, or $0.05$ when a stress limit is present.
- **Start:** $\boldsymbol\rho^{(0)} = \mathbf 1$ for least-mass problems
  (feasible start, carve away). With a mass or volume budget, start at the
  uniform density that meets the budget. Otherwise start at $0.5$.

### 10.2 SLSQP (parametric)

Problem (2.1) is solved with SciPy's SLSQP, on variables scaled to
$[0,1]$ by their bounds. The objective is normalized by its initial value,
and constraints take the form $-f_i \ge 0$ with $f_i$ from (10.0), which is
$1 - g_i/\bar g_i \ge 0$ for a positive upper limit. Stress constraints
run in `rounds`: $c$ is recalibrated with $\gamma = 1$ between rounds, so
that within a round the constraint function is fixed and smooth, as SLSQP's
line search assumes.

With `check_voxel` $= h_c$, the optimum is analysed again with model A at
$h_c$, and the targets are re-aimed by (12.2), with $g_i^B$ read as the
optimization grid's value $g_i^{A,h}$ and $g_i^A$ as the check's
$g_i^{A,h_c}$. Here $\mu_i$ (12.1) measures the discretization error of the
optimization grid, a few percent for a resolved stress peak, rather than a
change of model. Each re-aimed target starts another `rounds` SLSQP rounds
from the current design; the returned design is the best one that passed a
check, as in §12.2. An optimum sits on its active limits, so an error of a
few percent in $g_i^{A,h}$ decides whether it passes: in the parametric
bracket example, two backends whose round-off differs returned optima
reading 131 and 139 MPa on the 1 mm check against a 133 MPa limit, before
this correction.

### 10.3 Optimality criteria (generation, `optimizer="oc"`)

This is the classic fixed-point update for least compliance under one
material budget (Bendsøe & Sigmund 2003, §1.2), in the variables
$\mathbf z$ of §9.4. With the problem normalized as in §10.1 ($f_0$ the
compliance and $f_1 = g/\hat g - 1$ the volume or mass limit), each step is

$$
z_j^{\text{new}} = \operatorname{clamp}\!\Big(\max(z_j, 10^{-3})\,
\Big(\frac{\max(-\partial_j f_0,\ 0)}{\lambda_{\text{oc}}\,\max(\partial_j f_1,\ 10^{-12})}\Big)^{\zeta},\
\ \max(0, z_j - m),\ \ \min(1, z_j + m)\Big),
\tag{10.3}
$$

with damping $\zeta = 1/2$ (`damping`) and the move limit $m$ of §9.5
($m_0 = 0.2$). The multiplier $\lambda_{\text{oc}}$ is found by bisection
in $\log\lambda_{\text{oc}}$ so that the **linearized** constraint holds:

$$
f_1(\mathbf z) + \nabla f_1\cdot(\mathbf z^{\text{new}} - \mathbf z) \le 0 .
\tag{10.4}
$$

**Assumptions.** The update is the stationarity condition of the
Lagrangian, rearranged as a fixed point. It is valid when $\partial_j f_0
\le 0$ (adding material stiffens) and $\partial_j f_1 > 0$ (adding material
costs). That holds for compliance against volume or mass, and `supports`
refuses every other problem. Filtering and projection can make a few
$\partial_j f_0$ slightly positive. Those variables are moved down to their
lower bound, which is approximate. With projection, $f_1$ is nonlinear in
$\mathbf z$, so (10.4) is met only to first order. In practice the true
volume ends a few per cent under the limit; on the small cantilever of
`tests/test_generative.py` it was −1.9% after 80 iterations.

**Departures from top88** (Andreassen et al. 2011), both kept and
documented (§13.4; `OCOptimizer.step`):

1. **The floor $\max(z_j, 10^{-3})$.** top88 multiplies $z_j$ itself, so a
   variable that reaches 0 stays at 0 for the rest of the run. jig's floor
   lets it grow again when its sensitivity calls for material there. On a
   variable above $10^{-3}$ the floor has no effect.
2. **Bisection on the linearized constraint (10.4).** top88 bisects on the
   volume of the filtered candidate itself. With the density filter alone
   that volume is linear in $\mathbf z$, so (10.4) is exact and the two
   bisections find the same multiplier. With projection (§9.3) $f_1$ is
   nonlinear in $\mathbf z$, and the optimizer sees only $f_1$ and
   $\nabla f_1$ at the current design (the protocol of §10), not the map
   $\mathbf z \mapsto \bar{\boldsymbol\rho}$, so it bisects on their
   linearization. The bisection also runs in $\log\lambda_{\text{oc}}$ over
   $[10^{-12}, 10^{12}]$ to a ratio of $1 + 10^{-9}$, and returns the upper
   end, the side that meets (10.4); top88 bisects $\lambda$ linearly on
   $[0, 10^9]$ to a relative gap of $10^{-3}$.

`test_oc_step_is_top88s_update` holds one step to top88's update with the
density filter, where the two coincide.

### 10.4 GCMMA (generation, `optimizer="gcmma"`)

The globally convergent version of MMA (Svanberg 2007). It builds the same
approximations (10.1), but the fixed regularization $10^{-5}/\Delta$ in
$p_{ij}$ and $q_{ij}$ becomes a weight $\varrho_i/\Delta$ for each function
$i = 0,\dots,m$. ($\varrho_i$ is Svanberg's $\rho_i$, renamed here because
$\rho$ is the density.) An outer iteration at $\mathbf x^{(t)}$ goes as
follows:

1. Start from
   $\varrho_i = \max\big(\tfrac{0.1}{n}\sum_j |\partial_j f_i|\,\Delta,\ 10^{-5}\big)$.
2. Solve subproblem (10.2) for a candidate $\hat{\mathbf x}$.
3. Evaluate every $f_i(\hat{\mathbf x})$, with no gradients, through the
   probe of §10. That is one analysis.
4. If every approximation is conservative,
   $\tilde f_i(\hat{\mathbf x}) \ge f_i(\hat{\mathbf x}) - 10^{-7}\big(1 + |f_i(\hat{\mathbf x})|\big)$,
   accept $\hat{\mathbf x}$. Svanberg (2007), the description of GCMMA
   that jig implements, states the test exactly,
   $\tilde f_i(\hat{\mathbf x}) \ge f_i(\hat{\mathbf x})$; the tolerance is
   jig's, so that rounding in the analysis cannot keep the inner loop
   running. It is kept and documented (§13.4;
   `GCMMA.step`, `conservative_tol`). The functions here are normalized to
   about 1 (§10.1), and for them the floor of 1 in $1 + |f_i|$ makes the
   test an absolute one; a function far from 1 is judged relative to its
   own size. The cantilever of §13.4 holds GCMMA to Svanberg's optimum.
5. Otherwise, for each $i$ that fell short by
   $\delta_i = f_i(\hat{\mathbf x}) - \tilde f_i(\hat{\mathbf x}) > 0$, set

   $$
   \varrho_i \leftarrow \min\!\big(1.1(\varrho_i + \delta_i/d),\ 10\,\varrho_i\big),
   \qquad
   d = \sum_j \frac{(U_j - L_j)(\hat x_j - x_j)^2}{(U_j - \hat x_j)(\hat x_j - L_j)\,\Delta_j},
   \tag{10.5}
   $$

   and return to step 2, with the same asymptotes and the same point.

At most `max_inner` (10) inner iterations are made per step. After the last
one the candidate is accepted whether or not it is conservative, which is
approximate: Svanberg's convergence proof needs the loop to run to the end.

Conservative approximations are what make the method globally convergent.
Every accepted step decreases a merit function. In generation, they also
target MMA's overshoot on the stress aggregates. The subproblem keeps
$\tilde f_i(\hat{\mathbf x}) \le 0$, and a conservative approximation
bounds $f_i(\hat{\mathbf x})$ from above, so an accepted step does not
violate a constraint that the approximation said it met, provided the slack
variables $y_i$ are zero and $c$ is held fixed. Since $c$ moves between
steps, the reported stress can still overshoot a little. The price is one
analysis per inner iteration. The problem is frozen while the inner
iterations run (the probe, §10), so the loop sees a fixed function even
though $c$ is recalibrated between steps. Asymptotes, move limits and
continuation are as for MMA (§10.1, §9.5).

---

## 11. From density to shape

A generated design must become a shape $\Omega_\tau$, so that it can be
exported, re-analysed with model A, and composed with exact interfaces.

1. **Field.** Take the element-centre values of $\tilde{\boldsymbol\rho}$.
   Under symmetry, mirror them across the plane. Pad them with one layer of
   zeros (which closes the part). Let $I[\tilde\rho](\mathbf x)$ be their
   trilinear interpolant.
2. **Pseudo-distance.**
   $$
   \phi_{\text{gen}}(\mathbf x) = 2r\,\big(\tau - I[\tilde\rho](\mathbf x)\big).
   \tag{11.1}
   $$
   Since $\tilde\rho$ ramps from 0 to 1 over about the filter diameter $2r$,
   this has the right sign everywhere and about unit slope near a sharp
   surface. It is not a distance where $\tilde\rho$ is flat: a grey region
   just past the level reads as barely outside. A 6 mm gap with
   $\tilde\rho \approx \tau - 0.05$ and $r = 3.75$ mm reads
   $\phi_{\text{gen}} = 0.375$ mm at its middle. The fill (5.2) of the
   voxel check then credits the gap with material, and a part in two pieces
   passed that check with a compliance of 8.8 N·mm.
2a. **Reinitialization.** So the samples of (11.1) are replaced by the
   signed distance to their zero set (Osher & Fedkiw 2003, ch. 7):
   $$
   \phi_{\text{gen}} \leftarrow
   \begin{cases}
   \operatorname{sgn}(\phi_{\text{gen}})\,\min\!\Big(\dfrac{|\phi_{\text{gen}}|}{|\nabla_h\phi_{\text{gen}}|},\ \min_{\mathbf o}\ \theta_{\mathbf o}\,|\mathbf o|\,h\Big) & \text{a sample of the other sign among the 26 neighbours}\\[1mm]
   \operatorname{EDT}_h(\phi_{\text{gen}}) & \text{otherwise}
   \end{cases}
   \tag{11.1b}
   $$
   $\nabla_h$ is the central difference. The first term is the first-order
   distance, exact for a linear field. The second caps it at the nearest
   crossing found by linear interpolation towards a neighbour of the other
   sign at offset $\mathbf o \in \{-1,0,1\}^3$,
   $\theta_{\mathbf o} = \phi_i / (\phi_i - \phi_{i+\mathbf o})$, the
   initialization of fast marching (Sethian 1999): a point of the surface
   is about that close. The cap matters on the ridge of a thin member, where
   $\nabla_h\phi_{\text{gen}}$ vanishes. Uncapped, a member 0.62 mm thick
   between its crossings came out 3.5 mm thick, and a 2.5 mm design came
   out at 105 g where it was 75 g, because the level search took the
   inflated material back from the other members. On a scaled sphere the
   first line is right to $0.01h$. $\operatorname{EDT}_h$ is the exact
   Euclidean distance transform of the inside region (Maurer, Qi &
   Raghavan 2003), offset by $h/2$ to the boundary between samples, so it is
   right to $h/2$. The gap above then reads 3–3.5 mm at its middle, and its
   elements are empty (`spline.redistance_samples`). The level search of
   step 4 cuts the reinitialized field.
3. **Composition with interfaces.**
   $$
   \phi_\tau = \operatorname{smax}\Big(\operatorname{smin}_{k}\big(\phi_{\text{gen}},\ \min_j\phi_{\text{solid},j}\big),\ -\min_j\phi_{\text{void},j}\Big),
   \qquad k = h/2,
   \tag{11.2}
   $$
   then intersected with the domain box $D$ and with the envelope if there
   is one. Solids are blended in; voids are cut sharply, so bores are exact
   cylinders. The zero padding of step 1 puts the $\tau$ iso-surface of a
   field that is full at a wall up to $(\tfrac12 - \tau)h$ *outside* the
   wall when $\tau < \tfrac12$. Without the cut, a mating face on a wall
   would have material proud of its plane. The analysis has no sub-cells
   outside $D$, so the cut changes the exported shape but not its analysed
   response.
4. **Level by volume matching.** Choose $\tau$ so that the shape holds the
   same material as the density model:
   $$
   \#\{\text{sub-samples } \mathbf y : \phi_\tau(\mathbf y)\le 0\} = 27\sum_e\bar\rho_e ,
   \tag{11.3}
   $$
   counting on a $3\times3\times3$ sub-sampling of every element, solved by
   bisection on $\tau\in[0.02, 0.98]$ (30 steps). Cutting at
   $\tau = \eta = 0.5$ instead loses the partial-voxel edges of thin members
   and produces a part lighter and softer than what was optimized.

The result is stored as a `SampledField` plus the interface primitives
(about 0.3 MB), and it reloads without re-optimizing.

### 11.1 Surface extraction

`realize` turns any shape, parametric or generated, into a triangle mesh.
It samples $\phi$ at the nodes of a grid of spacing $h_m$ (the
`resolution`, independent of the analysis voxel $h$) covering $D$ padded by
$2h_m$, sets the outermost layer of samples to $+h_m$ so the part is
closed, and extracts the zero level set. Every method reads the same
samples; they differ only in where the vertices go and how they are joined.

**Edge crossings.** A grid edge from node $a$ to node $b$ whose samples
differ in sign is crossed at

$$
\mathbf p = \mathbf x_a + t\,(\mathbf x_b - \mathbf x_a),
\qquad t = \frac{\phi_a}{\phi_a - \phi_b},
\tag{11.4}
$$

which is exact when $\phi$ is linear along the edge. Marching cubes uses
(11.4) as it stands; dual contouring refines it to the root of $\phi$ on
the edge (below).

**Marching cubes** (`mc`: Lewiner et al. 2003 tables; `mc-lorensen`:
Lorensen & Cline 1987). One vertex per crossed edge, at (11.4), and
triangles from a table indexed by the signs at a cell's eight corners. The
two tables differ only in ambiguous cells. All vertices lie on grid edges,
so a sharp edge or corner of $\Omega$ that passes through a cell is
replaced by a chamfer. The error is therefore $O(h_m^2)$ on smooth parts of
the surface but $O(h_m)$ at sharp features.

`mc-project` then moves every vertex with two Newton steps toward
$\phi = 0$:

$$
\mathbf x \leftarrow \mathbf x - \frac{\phi(\mathbf x)\,\nabla\phi(\mathbf x)}{|\nabla\phi(\mathbf x)|^2},
\tag{11.5}
$$

each step capped at $h_m/2$ so that a vertex near a medial kink cannot
jump to another part of the surface. $\nabla\phi$ is taken by central
differences with step $10^{-3}h_m$. Dual numbers would not do: they carry
derivatives in $\boldsymbol\theta$, not in $\mathbf x$, and a
`SampledField` has none. Projection removes the vertex error but not the
chamfers, because it moves vertices toward the nearest surface rather than
toward the features.

**Dual contouring** (`dual-contouring`; Ju et al. 2002). Every cell with a
crossed edge gets one vertex. Every crossed edge becomes a quad joining the
vertices of its four cells, wound so that its normal points from the
inside node to the outside one. The quad is split into two triangles along
its shorter diagonal.

*Crossings.* Ju et al. take the exact intersection of the surface with each
crossed edge. jig finds it as the root of
$g(t) = \phi(\mathbf x_a + t(\mathbf x_b - \mathbf x_a))$ on $[0, 1]$ by the
Illinois variant of regula falsi (Dowell & Jarratt 1971). The first step
is (11.4); each later step is a false-position step on the current
bracket, with the function value at an end that has been kept twice in a
row halved, which keeps the root bracketed and the convergence
superlinear where plain false position stalls. An edge stops when
$|g(t)| \le 10^{-9}h_m$, all edges after 16 evaluations. On a sphere of
radius $1.8h_m$ the linear crossing is up to $0.36h_m$ off; 4 steps
bring the median edge to round-off, and the worst, nearly tangent edge
needs 12. An edge to a sample in the outermost layer keeps (11.4), because
that sample was set to $+h_m$ to close the part and is not $\phi$.

*Vertices.* The vertex is the minimizer of the distance to the tangent
planes at the crossings:

$$
E(\mathbf x) = \sum_i \big(\mathbf n_i\cdot(\mathbf x - \mathbf p_i)\big)^2,
\qquad
\mathbf n_i = \frac{\nabla\phi(\mathbf p_i)}{|\nabla\phi(\mathbf p_i)|},
\tag{11.6}
$$

solved about the mass point $\mathbf c$, the centroid of the crossings, as

$$
\mathbf x = \mathbf c + \mathbf A^{+}(\mathbf b - \mathbf A\mathbf c),
\qquad
\mathbf A = \sum_i \mathbf n_i\mathbf n_i^{\mathsf T},
\quad
\mathbf b = \sum_i \mathbf n_i\mathbf n_i^{\mathsf T}\mathbf p_i .
\tag{11.7}
$$

Ju et al. (§2.3) form the pseudo-inverse by truncating the singular values
below 0.1 of the matrix $\mathbf N$ whose rows are the $\mathbf n_i$.
$\mathbf A = \mathbf N^{\mathsf T}\mathbf N$, so its eigenvalues are those
singular values squared, and $\mathbf A^{+}$ drops eigenvalues below
$0.01$. The threshold is absolute: a direction is kept when the normals
spread enough along it, whatever the largest eigenvalue. On a flat face
$\mathbf A$ has rank 1, and the vertex stays at $\mathbf c$ in the tangent
directions. Along an edge it has rank 2, and the vertex moves onto the
edge. At a corner it has rank 3, and the vertex moves onto the corner.
jig then clamps the result to the cell, which Ju et al. do not; the
truncation is their safeguard against a vertex far outside its cell.

Dual contouring is approximate in three ways:

1. **One vertex per cell.** A cell crossed by two sheets of the surface (a
   wall thinner than $h_m$, or two faces near a sharp edge) gets a single
   shared vertex. The mesh then has non-manifold edges, and it is closed
   but is not a 2-manifold. Manifold dual contouring (Schaefer, Ju & Warren
   2007) fixes this by giving such cells one vertex per sheet. jig does not
   implement it. Such a mesh is fine for the body-fitted check, because
   fTetWild accepts non-manifold input (§11.3), but not always for
   printing: mesh Booleans and some slicers reject or repair it.
2. **Corners.** A corner is recovered only if its cell has crossings on all
   three faces that meet there. Otherwise it is clamped short of the
   corner.
3. **Normals at the crossings.** At a crossing next to a medial kink, the
   normal comes from whichever face is nearer.

`benchmarks/surfaces.py` measures these effects against shapes with known
volume, area and edges. `mesh_topology` checks the result: closed means
every edge is used by exactly two faces, in opposite directions.

### 11.2 The shape stage: optimizing a smooth level set

(11.1) follows the voxels: $\tilde\rho$ is nearly 0 or 1 per voxel at the
end of a run, so $\phi_{\text{gen}}$ carries the staircase, and model B never
saw the surface that model A checks (§12). The shape stage (`jig.refine`,
`generate(shape_stage=True)`; design note `docs/design/shape-stage.md`)
replaces $\phi_{\text{gen}}$ by a parametrized level set (van Dijk et al.
2013) and optimizes *that* with
model A, against the part's own objective and constraints. Topology stays
with the density stage: the shape stage can thin a member away or open a
hole, but it has no gradient far from the surface, so it cannot add a
member.

**Representation.** A cubic B-spline level set with coefficients
$\varphi_{\mathbf m}$ on a grid of spacing $h_s$ (default $h_s = h$ of the
density grid):

$$
\phi_{\text{gen}}(\mathbf x) = \sum_{\mathbf m}\varphi_{\mathbf m}\,
B_3\!\Big(\frac{x-x_0}{h_s}-m_1\Big)B_3\!\Big(\frac{y-y_0}{h_s}-m_2\Big)B_3\!\Big(\frac{z-z_0}{h_s}-m_3\Big),
\tag{11.8}
$$

with $B_3$ the cubic B-spline (support $[-2, 2]$). $\phi_{\text{gen}}$ is
$C^2$, so its surface has continuous normals: no staircase and no trilinear
kinks. Each point depends on $4^3$ coefficients and $\phi_{\text{gen}}$ is
linear in $\boldsymbol\varphi$. The coefficient grid extends two nodes past
$D$, and outside it the nearest node is used. Under symmetry the node count
across the plane is even, nodes come in mirror pairs, and only the upper
half are variables. Stored, the result is a `BSplineField`.

**Fitting.** Coefficients through given node values solve the
interpolation conditions with `spline_filter` (exact at interior nodes).
The samples are first continued past each face by odd reflection, which
extends a linear field exactly, so a plane is reproduced to $10^{-6}$ mm up
to the border. Fitted to an exact SDF (a sphere or a cylinder of radius
$3.5h_s$–$5h_s$) the spline is within $0.003h_s$ of the true distance within
$h_s$ of the surface (§13.1).

**Start.** The density stage's shape $\Omega_\tau$ is sampled at spacing
$h_s/4$. What is thinner than $t$ (the minimum thickness below, or $h_s$ if that is
more) is first made that thick about its own middle (`spline.thicken`): it is what
no ball of diameter $t$ inside the shape covers (its opening, Serra 1982), and its
middle the samples deepest in it. The blur and nodes $h_s$ apart would cut it:
an aluminium lever on necks of 0.7 voxels started at 2350 MPa, and made whole at
228 MPa, with the same mass. The signed distance (exact Euclidean distance transforms, right
to $h_s/8$) is then blurred by a Gaussian of standard deviation $h_s/4$ and
fitted. A constant is then added to all $\varphi_{\mathbf m}$ (which shifts
$\phi_{\text{gen}}$ by that constant, since $\sum_{\mathbf m}B_3\cdots = 1$)
so that model A's volume on the stage grid equals that of $\Omega_\tau$.
The blur leaves the density stage's long-wave staircase in place: on a face
tilted at slope 0.37 across the voxels, the surface angle wanders by 3.1°
RMS after the fit, against 4.6° for (11.1). Removing the rest is left to the
optimization.

**Composition.** As (11.2), with the spline in place of (11.1):
$\phi = \mathcal C(\phi_{\text{gen}})$ at every sub-cell centre
$\mathbf x_{ek}$ of the stage grid. Let

$$
\phi'_{ek} = \frac{\partial\phi_{ek}}{\partial\phi_{\text{gen}}(\mathbf x_{ek})} \in [0, 1],
\tag{11.9}
$$

which is 1 where the generated surface is the part's surface, 0 where an
interface solid, void or the envelope decides, and in between in a blend.
It is computed with dual numbers by evaluating $\mathcal C$ on given
$\phi_{\text{gen}}$ values with unit derivative (`refine._Given`).

**Sensitivities.** Model A gives every response's field partials (5.5)
without knowing what the variables are. Through (5.2)–(5.3), the partial
with respect to the SDF at sample $(e, k)$ is

$$
\frac{\partial R}{\partial\phi_{ek}}
= -\frac1w\Lambda\!\Big(\!-\frac{\phi_{ek}}{w}\Big)\Big[\frac1Q\frac{\partial R}{\partial v_e}
+ (1-\epsilon)\frac{\partial R}{\partial s_{ek}}\Big]
\;-\;\frac1w\Lambda\!\Big(1-\frac{\phi_{ek}}{w}\Big)\frac{\partial R}{\partial\omega_{ek}} ,
\tag{11.10}
$$

(`Analysis.run_sdf`), and by (11.8)–(11.9)

$$
\frac{\mathrm dR}{\mathrm d\varphi_{\mathbf m}}
= \sum_{e,k}\frac{\partial R}{\partial\phi_{ek}}\,\phi'_{ek}\,
B_3\big(\cdot - m_1\big)B_3\big(\cdot - m_2\big)B_3\big(\cdot - m_3\big)\Big|_{\mathbf x_{ek}},
\qquad
\nabla_{\boldsymbol\varphi}R = \mathbf B_s^{\mathsf T}\big(\partial R/\partial\boldsymbol\phi\circ\boldsymbol\phi'\big).
\tag{11.11}
$$

The sub-cell centres form a lattice, so $\mathbf B_s$ is the Kronecker
product of three sparse 1D matrices with four entries per row
(`spline.LatticeBasis`), and $\mathbf B_s$ and $\mathbf B_s^{\mathsf T}$ cost
little next to a solve. Under symmetry the gradient is folded onto the upper
half.

**The spline's distance.** (11.11) holds for a $\phi_{\text{gen}}$ that is
itself the spline $\phi_s = \mathbf B_s\boldsymbol\varphi$. The spline's slope
means nothing, since any multiple of it has the same surface, but the fill
(5.2) and the blends of $\mathcal C$ read a distance. What enters
$\mathcal C$ is therefore the first-order distance to its zero level set,

$$
\phi_{\text{gen}} = \frac{\phi_s}{s},\qquad
s = \sqrt{|\nabla\phi_s|^2 + \varepsilon_s^2},\qquad \varepsilon_s = 10^{-3},
\tag{11.11a}
$$

whose surface is the spline's exactly. With $\mathbf B_a$ the basis
differentiated along axis $a$ (as sparse as $\mathbf B_s$) and
$\mathbf q = \partial R/\partial\boldsymbol\phi\circ\boldsymbol\phi'$,

$$
\nabla_{\boldsymbol\varphi}R = \mathbf B_s^{\mathsf T}\frac{\mathbf q}{s}
- \sum_{a}\mathbf B_a^{\mathsf T}\,\frac{\mathbf q\,\phi_s\,\partial_a\phi_s}{s^3} .
\tag{11.11b}
$$

The stage, its check and the exported shape (`BSplineField`) all read
(11.11a). (11.10)–(11.11b) are exact: central differences at a generic design
agree to $10^{-5}$ (mass, compliance, displacement) and $10^{-3}$ (stress
aggregates), with and without symmetry (§13.1).

**Held stress weights.** The stage uses (11.10) *without its last term*:
approximate on purpose. Exact, that term says that moving the surface past
the most stressed samples lowers the P-norm (8.3), because their weights
$\omega_{ek}$ fall to zero, while the stress there in fact rises as the
member thins. With it, MMA cut every surface at its full move limit and the
peak stress went from 281 to over $10^5$ MPa in a few steps on a test
cantilever. Without it, the stress gradient is the adjoint part alone (how
the stress at fixed samples changes), and the recalibrated scale $c$ (8.3)
tracks the samples that enter and leave. Compare the normalization, which
is not differentiated either (§8.4, P4).

**Optimization.** MMA (§10.1) on $\boldsymbol\varphi$ with bounds
$|\varphi_{\mathbf m}| \le 4h_s$ (a coefficient farther from the surface
does not move it) and a move limit of $0.05h_s$ per step, normalized as in
`generate`: objective over its first value, constraint $i$ as in (10.0)
(with $g_i^{(0)}$ the stage's own first value), stress constraints split
into regions (§8.6) with $c$ recalibrated every step with damping $1/2$. A
region that could hold material but holds none at a full recalibration has
$\sigma^\star = 0$, so $c = 0$ and its constraint pulls on nothing; $c$
restarts from 1 at the first step that finds material to read there.

The first targets are the limits tightened by the relative error that the density
stage's last check read, $\hat g_i = G_i/(1 \pm \Delta_i/g_i)$ with $\Delta_i$ of (12.4), $+$
for $\le$ and by no more than a third (`first_targets`). The stage's own
check adds about as much again. Aimed at the limits themselves, its longest
round ended in a design that could not pass: a PLA bracket with a stress limit
stayed at the density stage's 60.2 g, and this way reaches 40.2 g.

The stage returns the best
iterate that meets its targets $\hat g_i$ within `check_tol` on its own
model, or the closest if none does, of the second half of its steps only. The first
ones meet them because they are still heavy, and returning one ends the stage where
it began: a nylon bracket stayed at 57.3 g of the density stage's 57.3. Then the check
and correct of §12 runs on the spline shape, continuing the stage for 20 steps per
round, any of which may be returned. A lean shape a little over its stress limit costs
few grams to mend by its level alone (§12.2).

*Tried and left out:* a trust region. The stress gradient predicts 60 to 80% of the change
over 0.05 mm, but at the steps of 0.1 to 0.25 mm promises up to ten times too much.
Keeping only the steps that lowered a penalized mass made the stage creep
along the stress limit: 57.6 g where bold steps that overshoot and come back reach 34.3. Its
rounds aim 3% inside a violated limit, because the stage optimizes the check's own
model and ends on its target or a hair over.

**Keeping $\phi_s$ a distance.** Coefficient updates let the spline's slope
drift. Before (11.11a), where it fell toward 0, $\phi$ hovered near 0 over a
region that model A then read as partly filled: the level-set form of grey
density. On a test cantilever at a 150 MPa limit the stage and its check
both read 151.6 MPa on a part whose solid was in two pieces; with (11.11a)
the check reads 1683 MPa on that part. What follows predates (11.11a) and is
why reinitialization, the other remedy, is off. `spline.redistance`
resets the spline to the signed distance of its own zero set (Newton
projection onto it within $2.5h_s$, distance transforms beyond) and moves an
exact sphere's or cylinder's surface by less than $0.05h_s$. Applied during
the stage, though, it also snaps every low-slope region to one side, and on
members only $1.5h_s$ thick that made the stress jump from about 150 to 500
MPa at each reinitialization. A trigger on $|\nabla\phi| \notin [0.7, 1.4]$
cannot be used either: at that thickness the 5th percentile of the slope is
below 0.7 even right after a reinitialization. The stage therefore does not
reinitialize by default (`reinit_every=None`); the drift is reported per
step in the history (`slope`, 5th and 95th percentiles).

**Members the grid cannot see.** (11.11a) makes the model read the shape, not
resolve it. With the stage and its check on the same 1 mm grid, MMA thinned
members of the same cantilever until that grid under-read them: a design at
151 MPa on 1 mm read 277, 350 and 426 MPa at 0.8, 0.625 and 0.5 mm, and
over 2000 MPa on the body-fitted mesh (§11.3). Checked on a finer grid than
the stage's (the default, 1 mm after 1.5 mm), the returned design read 130
MPa on both. A stage's result needs a check on a finer grid or the
body-fitted one, and its members a minimum thickness.

**Minimum member thickness** (`thickness.py`). The idea is Allaire, Jouve &
Michailidis' (2016): from a point $\mathbf x$ of the surface, material must
still be there at every depth $\xi \le t$ along the inward normal. The
surface is sampled by the sub-cell centres within $w$ of it where the
generated field decides ($\phi' > \tfrac12$), each with the share
$a = \Lambda(\phi_{\text{gen}}/w)$ of its area (Proposition 5.1), moved onto
it, and looked down from in steps of at most $w$:

$$
\mathbf y_{ij} = \mathbf x_i - \xi_j\mathbf n_i,\qquad
g_t = \frac{1}{0.1}\left(\frac{\sum_{i,j} a_i\,\big(o_{ij}\,\phi(\mathbf y_{ij})/t\big)^8}{K\sum_i a_i}\right)^{1/8} - 1 \le 0 ,
\tag{11.11c}
$$

with $K$ depths. $o_{ij}$ is 1 where a member has ended: $\phi(\mathbf
y_{ij}) > 0$, not in an interface's void within its own solid (a hole's wall in its boss is
as thick as the interface says; beside a screwdriver's channel nothing says so, and
four arms of a lever were left 2 mm thick there, at up to 1750 MPa on tetrahedra where the
voxels read 106), and leaving through a face within 45° of parallel to
the one looked from, $-\nabla\phi\cdot\mathbf n_i > \cos 45°$ (beyond that it
is an edge). Else it is 0. The gradient moves both faces, through (11.11b):

$$
\mathrm d\phi(\mathbf y_{ij}) = \phi'(\mathbf y_{ij})\,\mathrm d\phi_{\text{gen}}(\mathbf y_{ij})
- \nabla\phi(\mathbf y_{ij})\cdot\mathbf n_i\;\mathrm d\phi_{\text{gen}}(\mathbf x_i) .
\tag{11.11d}
$$

It leaves out the turning of $\mathbf n_i$ and the change of $a_i$; with the
latter, the way to have no thin member would be to cut it, as with the
stress weights above. On a plate it is within 10% of a central difference.

$t$ is the part's `Process.min_thickness`, and at least two voxels of the
stage's grid. A mean over the whole surface hides one neck: members asked to
be 5 mm thick came out at 3.6. So the mean is multiplied by the thinnest neck's
shortfall over the mean's (between 1 and 5, averaged with the last step's, not
differentiated), as a stress aggregate is by its peak (8.5). The optimizer sees
the constraint as a fraction of $t$, so that it does not outweigh the part's own
limits where both cannot hold. It is still no guarantee, so
the result reports the thinnest member found, between faces within 25° of
parallel, and whether it is within 10% of $t$. The design above that read
151 MPa at 1 mm had a neck 0.05 mm thick. On the same cantilever (stage 1
mm, check 0.8 mm, three check rounds, 60, 75 and 90 first steps):

| | Returned, at 0.8 mm (limit 150 MPa) | Body-fitted |
|---|---|---|
| No minimum | 4.43 g, 281 MPa; 5.74 g, 130 MPa; 4.42 g, 263 MPa | 1175, 87, 227 MPa |
| $t$ = 2 mm | 4.10 g, 137 MPa; 3.78 g, 151 MPa; 4.26 g, 180 MPa | 137, 149, 150 MPa |

The density stage has no such constraint: there $t$ only raises the filter
radius (9.2).

**What else keeps the part whole.** A leaner shape loses what nobody asked it
to keep. Three rules answer for what was seen on nine generated parts:

- *Interfaces.* Round supports and loads the stress is not read
  (`ignore_near_bcs`, §8.5), so nothing told the optimizer that a load pad
  needs its neck, and it cut one off. The coefficients within that distance of
  an interface's solid (at least $h_s$) may fall below their starting value,
  which adds material, and not rise above it.
- *Buckling.* Each load case's $\mu_b$ (§11.4) is constrained,
  $\ln(\mu_b/\mu_b^{\max}) \le 0$, with $1/\mu_b^{\max}$ 1.3 times the factor to keep;
  the 1.3 stands for the voxel model's error. That factor is
  `min_buckling_factor` where it is above 1. Else it is 3, or what the stage
  started with (over 1.3) if that is less: a bracket bolted to a wall went from
  5.0 to 1.15 without it. A mode that did not converge constrains nothing in
  that step.
- *Its start.* The density stage's design goes through its own check rounds
  (§12.2) first, since a stage that starts from a severed part adds material
  everywhere to recover. If it still drops a load, there is no shape stage.
  If the shape stage's result fails its check, or is no better, the density
  stage's design is returned if that passes.

**Steps.** A coefficient moves at most `move` $h_s$ per step for the first half
of the iterations, half that for the next quarter and a quarter of it at the
end; correction rounds take 0.4 of these. At the full step throughout the design
kept jumping across its limits.

### 11.3 The body-fitted check: 10-node tetrahedra

`validate(study, values, size)` analyses the shape the STL is written from
on a mesh that follows its surface, independently of models A and B. The
element and every step are taken from published methods; nothing in it is
differentiated: it steers an optimization only through the targets of
(12.2). `generate` runs it by default (`validate=True`: size $h/2$, half the analysis voxel, which puts
about five elements through the thinnest member `Process.min_feature`
allows; coarsened to $(10\,V/N_{\max})^{1/3}$ when the shape's volume $V$
would take more than $N_{\max} = 10^5$ tetrahedra, to bound the cost, or
$4\cdot10^4$ with SuperLU, to bound its memory)
on the shape that the voxel check's rounds leave, corrects a shape that
fails (§12.3), and judges the returned one by it.
A shape with a loaded piece that touches no support (see "Loose pieces"
below) fails it, recorded as `validation_failure`, rather than raising.

**Mesh.** With target edge $h_t$ (`size`):

1. The surface of $\Omega$, with its inclusions, by dual contouring
   (11.6)–(11.7) at $h_m = h_t/2$.
2. Linear tetrahedra by fTetWild (Hu et al. 2020), target edge $h_t$,
   output surface within an envelope $\delta_w = h_m/4$ of the input. An
   inclusion's surface is inserted as well, so the elements meet it to
   $\delta_w$; elements are then kept by $\phi$ at their centroids.
3. A node on every edge (10-node elements).
4. The boundary corners are projected by (11.5), with three steps each
   capped at $h_t/4$, and moved onto the sharp features near them by the
   QEF (11.7). Each corner's planes are the tangent planes at its boundary
   faces' centroids, projected onto $\phi = 0$. The QEF is solved about the
   node itself, and eigenvalues below $\tan^2(\vartheta_f/2)$ times the
   largest are dropped, with feature angle $\vartheta_f = 40°$. Two planes
   at angle $\vartheta$ give eigenvalues $1 \pm \cos\vartheta$, so only
   normals more than $\vartheta_f$ apart make an edge. The result is
   projected again, because tangent planes of a curved surface meet off
   it. Each midside node on the boundary goes to the projection of its
   corners' midpoint; every other midside node goes to the midpoint itself.
   Only elements with a boundary face are curved.
5. An element is valid if $\det\mathbf J > 6\cdot10^{-3}V_e$ at its Gauss
   points and corners, where $V_e$ is the straight element's volume. The
   moved nodes of an invalid element go half way back, up to five times,
   then all the way.

Without step 4's snapping, the edges of a 10 mm square beam stay
chamfered by about $\delta_w$. At $h_t = 1$ mm that read its surface stress
4% high. With it, a box's volume is exact to $10^{-6}$ and every boundary
node lies within $10^{-6}$ mm of $\phi = 0$.

**Element.** The quadratic tetrahedron (Zienkiewicz, Taylor & Zhu 2013;
Ansys SOLID187, CalculiX C3D10). In the volume coordinates
$L_1 = 1-\xi-\eta-\zeta$, $L_2 = \xi$, $L_3 = \eta$, $L_4 = \zeta$,

$$
N_i = L_i(2L_i - 1)\quad (i = 1..4),
\qquad
N_{ij} = 4L_iL_j\quad (ij = 12, 23, 31, 14, 24, 34),
\tag{11.12}
$$

with the nodes in that order (the order of CalculiX and Abaqus). The
stiffness is integrated by the 4-point rule, exact for degree 2:

$$
\mathbf K_e = \sum_{g=1}^{4} \tfrac{1}{24}\,
\mathbf B_g^{\mathsf T}\mathbf D\,\mathbf B_g\,\det\mathbf J_g,
\qquad
L(\boldsymbol\xi_g) \in \operatorname{perm}(a, b, b, b),\quad
a = \tfrac{5+3\sqrt5}{20},\ b = \tfrac{5-\sqrt5}{20}.
\tag{11.13}
$$

On a straight-edged element $\mathbf B$ is linear and $\det\mathbf J$
constant, so (11.13) is exact and the patch test passes to round-off.
On a curved element $\mathbf B\det\mathbf J$ is a ratio of polynomials,
(11.13) is not exact, and a linear field is reproduced only to
$O(\text{curvature})$. CalculiX's C3D10 behaves the same. $\mathbf D$ may
differ per element (an inclusion's is $m\,E_0\hat{\mathbf D}$, as in §5.5).
The system is solved as in §3.6.

**Loads and supports.** A region's nodes are the mesh nodes inside its
selector, to $10^{-6} + 0.01h_t$. Its faces are the boundary faces whose
three corners are among them. A region between nodes (a line, or a slab
inside the part) takes the nodes within $h_t/2$ of it as a load, or only
the nearest as a support, so that it holds no band the voxel model would
not. On the region's faces $\Gamma$, of area $A_\Gamma$, loads are
consistent:

$$
\mathbf f_a = \int_\Gamma N_a\,\mathbf t\,\mathrm dS,
\qquad
\mathbf t =
\begin{cases}
\mathbf F / A_\Gamma & \texttt{Force},\\[2pt]
\big(\mathbf F + \mathbf a\times(\mathbf x - \bar{\mathbf x}_\Gamma)\big)/A_\Gamma,
\quad \mathbf J_\Gamma\mathbf a = \boldsymbol{\mathcal M}
+ (\mathbf x_p - \bar{\mathbf x}_\Gamma)\times\mathbf F
& \texttt{RemoteLoad},
\end{cases}
\tag{11.14}
$$

integrated on the 6-node triangles by Dunavant's 6-point rule of degree 4
(Dunavant 1985). For the remote load, $\bar{\mathbf x}_\Gamma$ and
$\mathbf J_\Gamma = A_\Gamma^{-1}\int_\Gamma(|\mathbf r|^2\mathbf I -
\mathbf r\mathbf r^{\mathsf T})\,\mathrm dS$ are the area centroid and
polar inertia. This is the continuous form of (3.4a): with
$\int_\Gamma\mathbf r\,\mathrm dS = \mathbf 0$, the traction adds up to
$\mathbf F$ and, about $\mathbf x_p$, to $\boldsymbol{\mathcal M}$,
exactly. A region with no faces gets (3.4a) on its nodes. A spring
support's total stiffness $k_{\Gamma,i}$ is lumped onto the diagonal by
the HRZ rule (Hinton, Rock & Zienkiewicz 1976):

$$
k_{a,i} = k_{\Gamma,i}\,\frac{\int_\Gamma N_a^2\,\mathrm dS}
{\sum_b \int_\Gamma N_b^2\,\mathrm dS},
\tag{11.15}
$$

which is positive at the corners, where the consistent share of a 6-node
triangle is zero. With `symmetry`, the whole part is meshed. The half
model's plane condition removed the translation along the normal and the
two rotations about axes in the plane. The whole part is held against
those of the three that its supports and springs leave free, by the normal
displacement of up to three spread nodes nearest the plane, and usually
that is none. More would brace it against buckling out of the plane
(§11.4). The loads are symmetric, so these holds carry nothing
but the mesh's own asymmetry (`mesh_info["symmetry_reaction"]`).

**Loose pieces.** A generated shape can hold islands that touch no support.
The voxel model ties them to the rest through the void stiffness
$\epsilon$ of (5.3); here, nothing does, and $\mathbf K$ would be singular. A connected piece of
the mesh with no held or spring DOF is held still: it keeps its volume and
mass, carries no stress, and is reported (`mesh_info["loose_pieces"]`,
`["loose_volume"]`), because it would be loose in the part. A loose piece
that carries a load has no static solution, and the study is refused.
Pieces that do touch a support are counted (`mesh_info["pieces"]`): a generated
shape with more than one meets its limits, but is no single part, and fails.

**Responses.** Mass and volume are those of the part's elements
(inclusions excluded, as in §5.5). Compliance is
$\mathbf f\cdot\mathbf u$. A mean displacement weights the nodes by area,
$\ell_a = \hat{\mathbf d}\int_\Gamma N_a\,\mathrm dS / A_\Gamma$, and with
a point it is the unit remote force's (11.14), so that (7.3a)'s reciprocity
holds exactly. A reaction is (7.5) with $\tilde{\mathbf K}$ the assembled
elements and $\mathcal H$ the held and spring DOFs.

Stress is recovered as the commercial codes report it. The Gauss values
of an element are linear in $L$, so they are extrapolated to its corners
by the inverse of $G_{gk} = L_k(\boldsymbol\xi_g)$, and each midside node
takes the mean of its corners. Each node then takes the plain mean over
the part's elements that share it:

$$
\boldsymbol\sigma_e^{\text{corner}} = \mathbf G^{-1}\boldsymbol\sigma_e^{\text{Gauss}},
\qquad
\bar{\boldsymbol\sigma}_a = \frac{1}{|E_a|}\sum_{e\in E_a}\boldsymbol\sigma_{e,a}.
\tag{11.16}
$$

A stress response is the largest measure (8.1) of $\bar{\boldsymbol\sigma}_a$
over the nodes it keeps (outside $\delta_{\text{bc}}$, inside `within`,
largest over its load cases). The largest unaveraged
$\boldsymbol\sigma_{e,a}$ is reported beside it. Where the two disagree,
the mesh does not resolve the stress there.

**Temperature.** Conduction (3.8) is solved on the same 10-node elements,
with the 4-point rule, and the thermal strain of (7.6) uses the quadratic
temperature at each Gauss point. Sources are spread over a region's faces
consistently, as (11.14), and a film's conductance by the HRZ rule (11.15).
A piece that touches no held region or film has no steady temperature: it is
left at $\Theta_{\min}$ and reported with the loose pieces, and refused if
heat enters it. The elements are CalculiX's DC3D10 for conduction and C3D10
for thermal stress, to the digits it prints (§13.1).

**Films and pressure on the surface** (§3.9) act on the mesh's boundary faces
whose centroids lie in the region and not on the domain's boundary. Both are
integrated with the rule of (11.14); the film's matrix is consistent,
$\int_\Gamma h_fN_aN_b\,\mathrm dS$ (lumping it read the tube of §13.1 5 °C
high). A part that reaches past the domain is cut at it before meshing, as
the grid cuts it, and both checks report it (`past_domain`), except on the
faces named in `Domain.cuts`.

A `SurfaceFilm` or `SurfacePressure`
takes part if it says what it is at a point of the surface (`on_mesh`). One
without it is not checked, nor is a subclass that replaces only the
voxel model's `surface_field`.

**What it cannot check.** A physics may have no model on tetrahedra, and a
response no reading there. Such a response is listed in
`Validation.not_checked` with the reason, and never given a value.
`generate` then judges it on the last voxel check. Without one, the design
is not called feasible.

### 11.4 Buckling

Stress says nothing about stability: a slender member in compression leaves
its line at a load its strength would carry many times over. The
body-fitted check therefore also solves, for every load case, the linear
(eigenvalue) buckling problem on the mesh of §11.3, whatever the study
asks. The shape checks solve it on the voxel grid (at the end of this section).

**Model.** Let $\boldsymbol\sigma$ be the solved stress of a case, thermal
stress included. A further displacement $\mathbf v$ strains the part by the
linear strain and by the quadratic part of Green's strain,
$\tfrac12\nabla\mathbf v^{\mathsf T}\nabla\mathbf v$, on which
$\boldsymbol\sigma$ does work. If the stress is scaled by $\lambda_b$, the
second variation of the energy is
$\mathbf v^{\mathsf T}(\mathbf K + \lambda_b\mathbf K_\sigma)\mathbf v$, with

$$
(\mathbf K_\sigma)_{ai,bj} = \delta_{ij}\int_\Omega
\nabla N_a\cdot\boldsymbol\sigma\,\nabla N_b\,\mathrm dV,
\tag{11.17}
$$

and the part can leave its equilibrium at the least positive $\lambda_b$ of

$$
(\mathbf K + \lambda_b\,\mathbf K_\sigma)\,\mathbf v = \mathbf 0 .
\tag{11.18}
$$

All nine products of displacement gradients are kept, so nothing is assumed
about which way a member bends or twists. (11.17) uses the stress at the
4 points of (11.13) and is the same for the three components, so only an
$N_n\times N_n$ matrix is assembled. $\mathbf K$ is that of the static
solution: orthotropic, with inclusions, held DOFs and springs. Inclusions
are stressed too, and count.

**Solution.** With $\mu_b = 1/\lambda_b$, (11.18) is
$-\mathbf K_\sigma\mathbf v = \mu_b\mathbf K\mathbf v$. $\mathbf K$ is
positive definite, so every $\mu_b$ is real, and the answer is the largest,
the end of the spectrum. $\mathbf K_\sigma$ is indefinite: modes of the
reversed load have $\mu_b < 0$, at the other end, and cannot be taken for
it. Lanczos's method (1950) in the inner product of $\mathbf K$, with full
reorthogonalization, finds that end with one solve per step on the factor
the static solution already made: 10 and 14 steps on the two brackets of
§13.1. It keeps $\mathbf z_j = \mathbf K\mathbf v_j$ beside each basis
vector, so $\mathbf K$ itself is not needed. With $\vartheta$ the largest
Ritz value and $r$ its residual, it stops when

$$
\vartheta > \mu_0,\ r \le 10^{-5}\vartheta
\ \Rightarrow\ \lambda_b = 1/\vartheta;
\qquad
\vartheta + r \le \mu_0 \text{ after at least 30 steps}
\ \Rightarrow\ \lambda_b = \infty,
\tag{11.19}
$$

with $\mu_0 = 1/1000$. An infinite factor therefore means that no mode was
found below 1000 times the load. That is the answer for a part in tension,
where the $\mu_b$ pile up at zero. The 30 steps are there because an early
$\vartheta$ can still be far below the top of the spectrum. If neither holds after
150 steps, the case is **not checked**, which fails the verdict. The start
vector is random, so that it has a part of every mode, symmetric or not, and
seeded, so that a mesh gives the same factor each time. The second rule is
an estimate, not a bound: a Ritz value has an eigenvalue within $r$, but it
does not exclude a larger one.

**Symmetry.** The lowest mode of a symmetric part is often antisymmetric:
it leaves the plane of symmetry. The whole part is meshed (§11.3), so one
solve has both kinds. The pins of §11.3 must not brace it, so only the
rigid motions that the supports leave free are pinned. A column thin across
the plane read 4 times its factor with all three pins.

**Contact.** Contacts brace the part with the symmetric part of their stiffness
$\mathbf C$ (3.14) as it is under the load: a point that has let go gives
none, and one that slides resists pressing and moves across its slide, not
along it. Contacts that a buckle would open or close are not followed.

**Verdict.** The factor must be at least `min_buckling_factor` of the
`Part` or `Study`, within `check_tol`, and never below 1. The default is
1: the part does not collapse under its load. It is a condition on the
result; of the optimizers only the shape stage sees it (§11.2). Where no check
ran, buckling stays among what was not checked, and a design that asks for
more than 1 is not called feasible.

**On the voxel grid.** Model A's shape check solves (11.17) too, with one stress
point per sub-cell, weighted by $s_{ek}$, and $\mathbf K$ on the elements with
material (§5.4). The stress is
that of the material in the sub-cell. A half model has only the symmetric
modes, so the largest $\mu_b$ is looked for a second time with the plane's
supports exchanged: free across it, held along it. With another elastic body
in contact it is not checked.

The factor errs high, by the elements' stiffness and the cut faces, and the
error falls about as $h$. The verdict takes it to fall from $h_c$ on by the same
ratio as from $2h_c$ to $h_c$, that is $\lambda_b(h_c)^2/\lambda_b(2h_c)$, and calls
the difference the check's error (§12.2). On 12 generated parts at $h_c = 2.5$ mm the
factor was 5 to 16% above the tetrahedra's (two hooks 44 and 58%), and less its
error 2 to 29% below it on all 12.

For the shape stage $\mu_b$ has partials. With $\mathbf v^{\mathsf T}\mathbf K\mathbf v = 1$,

$$
\mathrm d\mu_b = -\mathbf v^{\mathsf T}\,\mathrm d\mathbf K_\sigma\,\mathbf v
- \mu_b\,\mathbf v^{\mathsf T}\,\mathrm d\mathbf K\,\mathbf v ,
\tag{11.20}
$$

where $\mathbf K_\sigma$ depends on $s_{ek}$ and, through the stress, on $\mathbf u$,
whose part goes through the adjoint (7.4a). It is exact for a simple
eigenvalue. The change of the contacts' stiffness and of the thermal stress is
left out.

**What the factor scales, and where it errs.**

- *Everything in the case scales together*, thermal stress as well as loads.
  The states that are stable, in the plane of (load, thermal) multipliers,
  form a convex set, because $\mathbf K + a\mathbf K_F + b\mathbf K_\Theta$ is
  linear in both. So where the thermal stress alone is stable,
  $\lambda_b > 1$ exactly when the load can grow at all with the
  temperature held. Above 1, the factor on the load alone is higher than
  $\lambda_b$ if the thermal stress promotes the mode ($\lambda_b$ errs low)
  and lower if it resists it ($\lambda_b$ errs high).
- *A bolt's preload* is not in the model (§9.1), so neither is its effect here.
  An insert's preload is a force of the case and scales with it.
- *Loads keep their direction and place.* A pressure that turns with the
  surface is not modelled: for a long tube under outside pressure the factor
  is then $4EI/R^3$ where it should be $3EI/R^3$ (Bodner 1958), a third high. A `RemoteLoad`
  is a fixed traction on its region; the lever arm that grows as the region
  turns is left out, so a load standing off the part along the push reads
  high, and one hanging off it low.
- *Bolted faces are bonded and springs linear* (§9.1). A face that would
  lift as the part buckles is held down: high.
- *It is a perfect, elastic part.* Real ones are bent, yield as they bow, and
  a polymer creeps under a load that stays, so its modulus falls with time.
  The factor is an upper limit of the collapse load, for thin curved walls by
  a large margin. That is the reason to ask for a factor well above 1.
- *Discretization* errs high: the elements are stiff, +2.2% with one
  through a column and +0.8% with two (§13.1). The Lanczos value errs high to
  second order in $r$.

---

## 12. Check and correct: closing the model-to-shape gap

### 12.1 The gap

For the same layout, model B and model A disagree. Let
$g_i^{B}(\bar{\boldsymbol\rho})$ be the density-model response and
$g_i^{A}(\Omega_\tau)$ the shape's response analysed with model A on a check
grid of size $h_c$. Their ratio is

$$
\mu_i = \frac{g_i^{A}(\Omega_\tau)}{g_i^{B}(\bar{\boldsymbol\rho})} .
\tag{12.1}
$$

It is far from 1 for stress. In the reference bracket example,
$\mu_{\sigma} \approx 1.3$–$1.8$ across rounds, because centre-sampled,
relaxed SIMP stress has no surface recovery. For deflection $\mu$ is below 1.

### 12.2 Target update

With `check_voxel` $= h_c$, after an optimization phase of $T$ iterations,
`generate` repeats the following for rounds $t = 0, 1, \dots, n_{\text{rounds}}$:

1. Extract $\Omega_\tau$ (§11) and analyse it with model A at $h_c$, which
   gives a value with the recovered stress peak (8.5), and at $2h_c$, which gives
   that value's error $\Delta_i$ (12.4). From here on $g^A_i$ is the value moved
   by its error towards the limit, value $+\ \sigma_i\Delta_i$.
2. Record the round. Mark it feasible if every constraint has violation
   $v_i = \sigma_i(g^A_i - \bar g_i)/|\bar g_i| \le t_{\text{check}}$
   and every load reaches a support. A zero limit has no fraction to take:
   there $v_i = \sigma_i\,g^A_i$, and $t_{\text{check}}$ is an amount in the
   response's unit (0.02 N for a clamp force). **Load path:** the elements at least
   5% full (the threshold that anchors a stress reading, §8.7) are joined
   when they share a node; a loaded node must lie in a piece that holds a
   `Fixed` or `Spring` node. The symmetry plane's normal constraint does
   not count, and with symmetric supports the half model is connected
   exactly when the whole part is (`Discretization.unsupported_loads`).
   Model A cannot see a missing load path itself: its void stiffness
   $E_{\min}$ and partly full elements still carry load, so a part in two
   pieces can read finite, even small, responses.
   **Necks** (`generate` and `refine`, `Discretization.necks`): on the check's sub-cell
   samples, a ball one voxel wide must get from each interface to some other one through
   the material, its mirror image included. Where none does, the interface hangs by
   less than a voxel, which cannot tell the stress there, and the design is
   `UNSURE` and not feasible. Of 24 shapes of eight parts this names two, both of
   the lever, at 0.7 voxels: on tetrahedra one read from under its limit to 31% over, mesh by
   mesh, the other 4 to 12 times over. Nothing at 1.3 voxels or more was off by more
   than 2.4%, but for a bridge (5 to 11%) and a nylon bracket (48%) whose thin shell was no
   interface's only hold: a stress peak elsewhere is not seen by this.
3. Re-aim each target. Where $\bar g_i$, $g_i^A$ and $g_i^B$ are nonzero
   and of one sign, hold $\mu_i$ fixed at its measured value. The target
   becomes the model value that would put the shape on its limit:
   $$
   \hat g_i \leftarrow
   \begin{cases}
   g_i^B \cdot \dfrac{\bar g_i}{g_i^A} & v_i > t_{\text{check}}\ \ (\text{violated: full step})\\[2mm]
   g_i^B \cdot \Big(\dfrac{\bar g_i}{g_i^A}\Big)^{1/2} & v_i < -0.10 \text{ and } g_i \text{ near-binding in the model}\ \ (\text{slack: half step in log})\\[1mm]
   \hat g_i & \text{otherwise}
   \end{cases}
   \tag{12.2}
   $$
   Otherwise $\mu_i$ means nothing (for $g_i \ge 500$ with $g_i^B = 510$ and
   $g_i^A = -100$, the ratio would aim at $-2550$ and loosen a violated
   limit), and the difference $g_i^A - g_i^B$ is held fixed instead:
   $$
   \hat g_i \leftarrow
   \begin{cases}
   g_i^B + (\bar g_i - g_i^A) & v_i > t_{\text{check}}\\[1mm]
   g_i^B + \tfrac12(\bar g_i - g_i^A) & v_i < -0.10 \text{ and } g_i \text{ near-binding}\\[1mm]
   \hat g_i & \text{otherwise}
   \end{cases}
   \tag{12.3}
   $$
   (1110 in the example). Either way a violated constraint's target lands on
   the strict side of the model's value,
   $\sigma_i(\hat g_i - g_i^B) < 0$. For a zero limit the 10% slack is
   $0.10\,\bar s_i$, with $\bar s_i$ from (10.0).

   "Near-binding" means the model is close to its target: for $\le$,
   $g_i^B \ge 0.8\hat g_i$, and for $\ge$, $g_i^B \le 1.25\hat g_i$. For
   $\hat g_i < 0$ the two factors change places, and where $\hat g_i$
   vanishes as in (10.0) it means $\sigma_i(\hat g_i - g_i^B) \le 0.2\,\bar s_i$.
4. If no target moved, or this was the last round, stop. Otherwise reset the
   MMA history and run `refine_iters` (60) more iterations at the current
   $\beta$, always from the best design so far. That is the feasible one with the
   least objective, or while none is feasible the one whose largest $v_i$ is
   least. A round that comes out worse than it is undone: the targets
   go back to that design's, and the next round moves them half as far as (12.2)
   and (12.3) ask, then a quarter. Below that, or after a feasible round that
   gained less than 0.5% of the objective, stop.
5. If the objective is mass or volume, land the best design on its limits by the
   level $\tau$ alone. A higher $\tau$ leaves less material, and $\tau$ takes a check
   to try and no optimizing. From the level of the volume match (11.3) it moves by
   0.01, 0.02, … (at most 0.08) towards less material if the design is
   feasible, else towards more, until the largest $v_i$ changes sign, and is then
   bisected, four checks in all. Only a design with every $v_i \le 0$ replaces a
   feasible one: $t_{\text{check}}$ forgives, and is not something to aim at. The
   offset from the volume match is kept in the rounds of §12.3.

`generate` and the shape stage take the slack branch only in a round whose
shape is feasible: loosening one limit while another is violated undid the
correction, and a stress went 0.87, 1.44, 0.46, 1.15 times its strength over
four rounds.

**The check's error.** With $g_i(h_c)$ and $g_i(2h_c)$ the values on the two grids
and $t$ the least thickness of the part's members (`Process.min_feature` or
`min_thickness`, at least $1.5h$),

$$
\Delta_i =
\begin{cases}
\max\bigl(\tfrac13|g_i(h_c) - g_i(2h_c)|,\ \min(6\,h_c^2/t^2,\ \tfrac14)\,|g_i(h_c)|\bigr) & \text{a peak stress of a generated shape}\\[1mm]
\tfrac13\,|g_i(h_c) - g_i(2h_c)| & \text{any other response.}
\end{cases}
\tag{12.4}
$$

The third is Richardson's estimate for an error that falls as $h^2$. For the
peak stress of a generated shape it is not enough. Where the grid's planes cut a
notch moves the peak as much as the voxel size does, and two grids can agree by
luck. On four generated PLA brackets ($t = 12.5$ mm) at $h_c$ = 2.5, 1.875 and
1.25 mm, against the mean of the finest grids and the tetrahedra, even the whole
difference covered the error in only 6 of 12 cases and was twice more than 13
times too small. The floor is fitted to those four brackets: with it 11 of 12
are covered, and the other reads 24.4% low where the floor allows 24.0%. It is a
rule from few shapes, not a bound.
A parametric part's fillets are smoother: two designs of `examples/bracket` at
$h_c = 2.5$ mm were within 5% and 1% of finer grids (to 1.25 mm), where the third
gives 18% and 7%, and the whole difference would have made the part a quarter
heavier for nothing.
For the deflection the difference covered 11 of 12, and the other was 0.1%
off. Where the part does not hold together at $2h_c$, or a region is lost there,
only the floor is left, the run says so, and other responses are judged by
their value alone. `optimize` knows no $t$, so it has no floor.

A constraint that its value meets, but not its value and error together,
is reported as `UNSURE`, and the design is not feasible.

The best round goes on to §12.3 (violations of a zero limit are compared over
$\bar s_i$). `optimize` applies the same update to its parametric designs (§10.2),
with the slack branch in every round, and returns its last design if none is
feasible; all three call `retarget`.

### 12.3 Correction by the body-fitted check

The check grid's model A has an error too, and a design that just passes it can
fail the body-fitted check of §11.3. So `generate` analyses the design of §12.2
there, and up to `validate_rounds` (2) times:

1. If it passes (every $v_i \le t_{\text{check}}$, every load supported, no
   load case buckling below its least factor), stop and return it.
2. Restore the targets the design was made with, and apply the violated branch
   of (12.2) and (12.3) with $g_i^A$ read on the tetrahedra. For a stress
   response $\bar g_i$ is replaced by $\bar g_i - \sigma_i\eta\,|\bar g_i|$, with
   $\eta = 0.10$. If no target moves, stop: only buckling or a lost load path
   fails, and no target answers for those.
3. Run `refine_iters` more iterations from that design, check the new shape on
   the voxel grid, and return to 1.

If none passes, the design whose largest violation on the tetrahedra is least is
returned.

**Why the margin $\eta$.** fTetWild draws random numbers that it gives no way
to seed, so its mesh, and the stress peak on it, differ from run to run. One
generated PLA bracket ($h_t$ 1.9 to 2.6 mm, 14 meshings, mostly at 2.5 mm) read
a failure index of 0.72 to 0.86: mean 0.77, standard deviation 0.04. The peak was
always in the notch where the generated material meets a bolt boss. The
deflection moved by less than 0.5%. Aimed at the limit itself, a design would pass
about half the time, and taking the first that passes would pick the lucky mesh.
A tenth is about two standard deviations of that sample. It is not a bound: a
passing design can still fail when it is meshed again.

For the same reason a run that is corrected here is not bitwise repeatable. With
`validate_rounds=0` the design is; only its last verdict scatters.

| Bracket of `examples/bracket_generative`, $h = 5$, $h_c = h_t = 2.5$ mm, printed along $+x$ | Failure index before (limit 0.667) | After | Mass |
|---|---|---|---|
| Nylon, dry, 300 N, 1160 N preload | 0.744 | 0.647 | 45.0 → 49.8 g |
| Nylon, soaked, 100 N, 650 N preload | 0.816 | 0.465 | 27.9 → 33.7 g |

The masses before are those of earlier runs without this correction. Each
took one correction.

### 12.4 Interpretation and assumptions

(12.2) is a fixed-point iteration on the targets. It converges if $\mu_i$
varies slowly as the design changes between rounds ((12.3), if the
difference does). It is a secant-free,
ratio-based correction, close in spirit to the global-local stress
correction schemes of the literature, but the
optimizer never sees $\partial\mu/\partial\boldsymbol\rho$. Consequences:

- **Conservative, not optimal.** It lands inside the feasible set (for
  example 128 of 133 MPa), and the slack shrinks only with more rounds.
- **Resolution matters.** It fails when $\mu$ is not slowly varying. Members
  thinner than about 3 density voxels change $\mu$ by factors of 3–9
  between rounds, and the targets oscillate. Set $r \gtrsim 2.5h$
  (`Process.min_feature`).
- **Check grid must resolve members.** $h_c$ must resolve the members:
  model A's own accuracy (§13.1) is part of $\mu$.

---

## 13. Verification status and open problems

### 13.1 Verified (in `tests/`)

Errors are value / reference − 1. "Cut" means surfaces fall inside voxels.

| Case | Grid | Deflection | Peak surface stress |
|---|---|---|---|
| Four-point bending (10 mm deep), aligned | $h=2.5$ (4 voxels deep) | −1.7% | −2.3% |
| | $h=1.25$ (8 deep) | +0.5% | −0.0% |
| Four-point bending, cut | $h=2.5$ | −6.8% | −6.5% |
| | $h=1.25$ | −1.7% | −1.8% |
| Plate with hole, Kt (Heywood, $d/W = 0.25$) | $h=2.5$ | n/a | −1.2% |
| | $h=1.25$ | n/a | +2.2% |

**Surfaces oblique to the grid** (`tests/test_surface_peak.py` holds the rows
marked T to 5%). "Uncorrected" reads slivers from their own nodes, as before
(8.5a)–(8.5d). The fillets are the inner corner of a loaded L, against the
body-fitted check (§11.3), which reads 229, 229 and 231 MPa for the 4 mm one
at $h_t$ = 2, 1.5 and 1.2 mm.

| Case | Grid | Peak | Uncorrected |
|---|---|---|---|
| Fillet, 4 mm (231 MPa) | $h=1.5$ | +3.9% | +3.9% |
| | $h=1$ (T) | +2.6% | +10.8% |
| | $h=0.75$ (T) | −0.3% | +20.8% |
| | $h=0.6$ | −1.0% | +13.9% |
| The same turned by 30° | $h=1.5$, 1, 0.75, 0.6 | +5, −5, +9, +3% | +5, −5, +20, +8% |
| Fillet, 4 mm, 12 random places | $h=1$ | −4.8 to +4.7% | −1.6 to +16.4% |
| Bar at 17°, 30°, tension | $h=1$ (T) | +2.9%, +4.2% | +21.2%, +15.0% |
| Bar at 17°, 30°, bending | $h=1$ (T: 30°) | +3.8%, +2.3% | +19.9%, +16.9% |
| Hole in the plate, 24 random places | $h=2.5$ | −5.5 to +7.3% | −1.2 to +20.1% |
| the same, 12 places | $h=1.25$ | +0.5 to +4.6% | +3.3 to +19.2% |
| Tube under pressure, 12 places (Lamé) | $h=1$ | −5.6 to −2.7% | +6.2 to +20.8% |

The same four-point beam in an orthotropic material with every constant
distinct ($E = 4000, 2500, 1500$; $G_{12}, G_{13}, G_{23} = 1200, 250, 600$
MPa). The reference uses $E_x$ and $G_{xz}$ in grid axes. "Raster x" puts
axis 1 along the beam ($E_x/G_{xz} = 16$, shear about 10% of the
deflection); "build x" puts axis 3 along it ($E_x/G_{xz} = 2.5$). The last
column is the failure index against $\sigma_{xx}/X_x$.

| Case | Grid | Deflection | Peak surface stress | Peak $\sigma^{\text{fi}}$ |
|---|---|---|---|---|
| Raster x, aligned | $h=2.5$ | +0.5% | +1.4% | −1.7% |
| | $h=1.25$ | +1.1% | +1.5% | −0.1% |
| Raster x, cut | $h=2.5$ | −4.5% | −4.1% | −4.0% |
| | $h=1.25$ | −1.1% | −0.9% | −1.2% |
| Build x, aligned | $h=2.5$ | −1.6% | −4.2% | −0.9% |
| | $h=1.25$ | +0.6% | −1.1% | +0.8% |
| Build x, cut | $h=2.5$ | −6.7% | −6.0% | −6.5% |
| | $h=1.25$ | −1.7% | −2.0% | −1.7% |

Tension–compression asymmetry: the same beams with compressive strengths
$X^{\text{c}} = 55, 35, 30$ MPa against tensile $X = 40, 25, 15$ MPa. Between
the loads the top fibre is in compression and the bottom in tension, both
at $\sigma$, so `MaxFailureIndex` within each half should read
$\sigma/X_x^{\text{c}}$ and $\sigma/X_x$ ($h = 1.25$):

| Case | Compression side | Tension side |
|---|---|---|
| Raster x, aligned | −2.8% | +2.3% |
| Raster x, cut | −1.5% | −0.7% |
| Build x, aligned | −2.4% | +2.2% |
| Build x, cut | −2.1% | −1.0% |

Other tests cover:

- **Orthotropic constitutive law, exactly:** for all six axis permutations,
  a uniform stress state on a $2^3$-element patch returns strains
  $\sigma/E_k$, $-\nu_{kl}\sigma/E_k$ and $\tau/G_{kl}$ to round-off, and
  $\sigma^{\text{fi}}$ returns $\sigma/X_k$, $|\sigma|/X_k^{\text{c}}$ and
  $\tau/X_{kl}$. Isotropic constants reproduce `Material` exactly, and
  `MaxFailureIndex` of an isotropic material equals `MaxVonMises`$/\sigma_y$
  in value, peak and gradient.
- **Tsai–Wu:** (8.1) is the inverse of the load factor that brings
  $\mathbf w^{\mathsf T}\boldsymbol\sigma + \boldsymbol\sigma^{\mathsf T}\mathbf Y\boldsymbol\sigma$
  to 1, for random stress states; (8.4a) matches finite differences; equal
  compressive and tensile strengths give the symmetric index exactly.
  Adding the linear term left every isotropic and symmetric result
  bit-identical (bracket, shape and density).

- **Volume:** within 0.6% at coarse and 0.1% at fine resolution for
  interior faces; −2.5% to 0 for a face on the domain boundary.
- **Gradients:** every response's $\mathrm dR/\mathrm d\boldsymbol\theta$
  (model A) and the design gradient $\mathrm dR/\mathrm d\boldsymbol\rho$
  through filter and projection (model B, several $\beta$) match central
  finite differences, for isotropic and orthotropic materials, symmetric
  and Tsai–Wu.
- **Optimizers:** GCMMA reaches the same optimum as MMA on Svanberg's
  test problem, and its weights $\varrho_i$ grow until a curved objective
  is approximated conservatively (§10.4). OC lowers compliance while keeping
  the volume limit, and refuses problems it cannot solve (§10.3). The
  refactor that made the optimizer pluggable left MMA's results
  bit-identical (`tests/test_optimizers.py`).
- **Generation building blocks:** MMA on Svanberg's test problem, filter
  rows summing to 1, the projection derivative, and regional boxes
  partitioning the elements.
- **Symmetry:** refusal of asymmetric models, mirror-weighted means; for
  an orthotropic material in two orientations, symmetric and Tsai–Wu, the
  half model matches the full one.
- **Generation with `MaxFailureIndex`** on an orthotropic part with
  tension–compression asymmetry: the returned shape passes its own check.
- **Anchoring rule:** scrambling void-held nodes leaves $\sigma^\star$
  unchanged.
- **Load cases** (`tests/test_load_cases.py`): a two-case study gives the
  sum of the single-case compliances (value and gradient), the larger of
  their peaks and the element-wise larger stress field, on both models.
  (7.2), (7.3) and the multi-case aggregate (8.3) match central finite
  differences through (7.4a), on model A with a remote load and on model B
  at two $\beta$. One named case is
  bit-identical to no case, and the example bracket's results are
  bit-identical to before load cases existed (shape and
  density).
- **Remote loads:** (3.4a) reproduces the force and the moment about
  $\mathbf x_p$ to round-off, falls back to the even spread without a
  moment, and refuses a moment about a line of nodes. A symmetric offset
  load on the half model gives the full model's compliance to $10^{-9}$.
- **Point displacement** (7.3a): under a rigid motion of its region it reads
  the point's motion to $10^{-10}$, on the full and the half model; half and
  full models agree to $10^{-9}$ under load; its gradient matches finite
  differences on both material models.
- **Reactions** (7.5) (`tests/test_reactions.py`): on a clamped cantilever
  they equal the load and its moment about the wall to $10^{-6}$; on a beam
  clamped at both ends the two clamps' forces add up to the load; half and
  full models agree to $10^{-6}$. (7.5a) matches central finite
  differences on model A (that beam, full and half, and the bracket's two
  bolt rows) and on model B.
- **Inclusions** (§5.5, `tests/test_inclusions.py`): a 60 × 10 × 10 mm
  plastic bar ($E = 3500$ MPa, the brass's $\nu$) in tension, a brass
  segment filling a gap mid-bar. Lengthening it from 10 to 20 mm changes
  the stretch by $\tfrac FA\,10\,(1/E_b - 1/E_p)$, with every end effect
  cancelled. Errors are +3.4% aligned and −1.4% cut at $h = 2$ mm, and
  −0.1% for both at $h = 1$ mm. An insert of the part's own material
  embedded in a cantilever gives back the solid cantilever to $10^{-6}$.
  Gradients match central differences on model A (thickness and width)
  and model B, including elements shared by part and brass. The
  half model matches the full one.
- **Springs** (3.4b) (`tests/test_springs.py`): a 10 mm aluminium cube on
  springs of 100 N/mm under its base, pushed by 50 N, sinks by
  $F/k + FL/(EA)$ to $10^{-5}$, and the springs' reaction is the load to
  $10^{-9}$. A 40 × 6 × 6 mm cantilever propped at its tip by a spring
  of $0.3$ and $3$ times its own tip stiffness $k_t$ (read off the same grid
  without the spring) gives the spring $P\,k/(k + k_t)$ to $4\times10^{-8}$.
  The spring and the wall carry $P$ to $10^{-9}$. Gradients of compliance,
  tip displacement and the spring's reaction match central differences on
  both models, and the half model matches the
  full one to $10^{-9}$.
- **Bolted joint** (§9.1, `tests/test_bolted_joint.py`): `Fastener` stress
  area, proof load and (9.1a) against ISO 898-1 and a hand calculation. A
  block bolted to a wall by an M6 bolt with 5 kN preload reads tension and
  clamp of 5 kN exactly. Pulled off the wall by 1 kN, tension minus clamp is
  1 kN to $10^{-9}$, with $\Phi = 0.059$, rising to $0.136$ for a bolt 4
  times stiffer.
- **Joint checks** (§9.1, `tests/test_joints.py`): (9.1e) matches the mean of
  200,000 points round the circle to $10^{-8}$ mm/s for speeds of 0 to 3 mm/s.
  (9.1d) gives $M/(4\mu_{\text f}R)$ for a couple on four bolts at radius
  $R$, and $\tfrac F2(1 + e/a)/\mu_{\text f}$ for a force $e$ off the middle
  of two bolts $2a$ apart (to $10^{-5}$); 400,000 random motions find
  nothing larger on random joints of 1, 2 and 4 bolts; and its derivatives
  match central differences to $10^{-4}$. In the analysis ($h = 1$ mm), an
  M6 bolt in PLA with 1 kN preload, pulled by 90 N and sheared by 60 N, has
  $\Phi = 0.208$ and needs $60/0.2 + 71.3 = 371.3$ N, to $10^{-4}$. A plate
  on four such bolts ($h = 2$ mm), with 100 N acting 30 mm off the wall,
  needs 125.0 N a bolt as a group, the $100/(4 \times 0.2)$ of statics; bolt
  by bolt, the worst reads 204 N. Half and full model agree to $10^{-6}$,
  and gradients match central differences to $2\times10^{-4}$ on both
  material models, whole and half. The body-fitted check at 2.5 mm reads
  the one-bolt block's slip within 2% of statics.
- **Limits of any sign** ((10.0), (12.2), (12.3), `tests/test_limits.py`): a
  40 mm aluminium cantilever, as light as a sag $\le 0.10$ mm allows, comes
  out 7.00 mm thick at $h = 2$ mm, and the same to the last digit with the
  limit written as an upward motion $\ge -0.10$ mm. Least volume in
  `generate` ($h = 2.5$ mm) and the shape stage agree in the same way.
  With `clamp()` $\ge 0$, a bolted block under least compliance stops
  widening at a clamp force of 0 N to $10^{-5}$ N, and a generated bolted
  cantilever keeps +0.5 N in the density model, against −40 N with a limit
  it never meets (−500 N).
- **Generated shapes stay inside $D$** (§11): cut at $\tau = 0.3$, a field
  full to the walls has no material past any wall.
- **Plain element:** against Timoshenko beam theory.

**The body-fitted check** (§11.3). The element (`tests/test_tet.py`) has
symmetric stiffness with exactly six zero modes. It passes the patch test
to round-off on straight elements, isotropic and anisotropic. On curved
ones the error grows as the square of the curvature: $1.8\cdot10^{-6}$,
$7.1\cdot10^{-6}$ and $4.4\cdot10^{-5}$ of the largest displacement with
midside nodes moved 1.6%, 3.2% and 8.0% of the edge. Averaged nodal
stress reproduces a linear field exactly. It matches CalculiX 2.24's C3D10
on the same mesh to $2\cdot10^{-6}$ of the largest value (the `.dat` file's
7 digits), with an anisotropic $\mathbf D$, springs and two materials
(`tests/test_tet.py`). The NAFEMS benchmarks (NAFEMS 1990,
`tests/test_nafems.py`), with mapped meshes of the elliptic ring:

| Benchmark | Target | Error, coarse → fine (unknowns) |
|---|---|---|
| LE1, $\sigma_{yy}$ at D | 92.7 MPa | −24.0% (405), −11.3%, −4.44%, −2.38%, −1.48%, −0.70%, −0.38% (75,465) |
| LE10, $\sigma_{yy}$ at D | −5.38 MPa | −5.03% (4,131), −4.52%, −3.62%, −2.33%, −1.61% (212,355) |

The whole pipeline (`tests/test_body_fitted.py`):

- uniform tension on a box is exact to $10^{-5}$: stretch, stress, volume
  and reaction;
- a remote force and moment are balanced by the reactions to round-off,
  and compliance equals force times the point's displacement to
  $10^{-10}$;
- a bar on springs moves by $F/k + FL/(EA)$ within 1%, and the springs'
  reaction is the load to $10^{-8}$;
- a steel slab across a bar ($\nu = 0$) stretches as two materials in
  series, +0.14% at $h_t = 1$ mm. Before the elements conformed to the
  slab (material by centroid alone) it read 4.2% stiff.

| Case | $h_t$ | Deflection | Peak stress (averaged) | Unaveraged | Mass |
|---|---|---|---|---|---|
| Four-point bending, aligned | 2 mm | −0.11 to −0.03% | −0.01 to +0.05% | −0.00 to +0.20% | exact |
| | 1 mm | −0.15% | −0.07% | −0.06% | exact |
| Four-point bending, cut | 2 mm | −0.13 to −0.03% | −0.04 to +0.12% | −0.02 to +0.18% | exact |
| | 1 mm | −0.10% | −0.00% | +0.02% | exact |
| Plate with hole, Kt (Heywood), `symmetry="y"` | 2 mm | n/a | −2.4% | +2.6% | |
| | 1 mm | n/a | +1.6% | +3.0% | |

Heywood's formula is a plane-stress approximation; on a plate of finite
thickness the peak at mid-thickness is somewhat higher, so the plate need
not converge to it exactly.

fTetWild's mesh differs from run to run, even on one thread, so these
numbers do too. The 2 mm beam rows are the range over 15 meshes each; the
other rows are single runs. On the beam the test holds x by a soft spring
on the midspan section. The voxel model's x-hold, a 0.2 mm strip on the
neutral axis at one end, holds whichever tetrahedral nodes lie nearest:
in 1 of 30 runs a single node, which leaves the beam free to turn about z
(refused, as on the voxel model), and in 2 of 30 nodes at two heights,
which clamp the end (deflection −1.4 to −1.7%).

**Contact, friction and preload** (§3.10, `tests/test_contact.py`; on the
tetrahedra unless the table says otherwise):

| Case | Mesh | Result | Reference |
|---|---|---|---|
| Block pressed on a floor, then pulled at one end until 29 to 45% of the points slide and up to 57% let go | 10 × 3 × 4 boxes of tetrahedra | displacement within 0.1% of the largest | CalculiX 2.24, face-to-face contact, the same mesh, stiffness, friction and two steps |
| Block on a soft bed, load off centre by 0, 0.1, 0.25 and 0.33 of its length | $h_t = 4$ mm | peak pressure 0, −0.6, −1.0, −1.8% | statics (no tension) |
| Cylinder on a plane, peak pressure at one point | $h_t = 0.6$ mm, contact 1.8 mm wide | -2 to +15% over 19 random meshes, median +2% over the first 11 | Hertz |
| Pin too big for its hole | | −2.1, −1.4% | Lamé |
| Tightened bolt, joint closed and open | | within 1% | joint diagram |
| Lever: a strap pulled at its end, its bolt in the middle, pivoting on the far edge | $h_t = 3$ mm, four meshes; voxels, $h = 2.5$ mm | bolt tension −0.9 to −1.0%; −0.7% | twice the pull |
| Column beside a wall it leans on, then does not touch | | within 5% | Euler |

| Two elastic blocks, meshes that do not match, pressed together and pulled at one end until up to 54% lets go and 33% slides; $E_2/E_1$ = 1/3 and 1 | boxes of tetrahedra | largest difference 0.08 to 0.17% of the upper block's displacement | CalculiX 2.24, as above |
| Block hanging its load on a beam clamped at both ends | voxels, $h$ = 2 and 1 mm (4 and 8 through) | beam's middle −4.2, −2.4% | beam theory with shear |
| Lap joint bolted through both straps, lifted at its end | voxels 2 and 1 mm; tetrahedra 2 and 1.5 mm | 0.462, 0.475; 0.468, 0.467 mm | each other |

A body $10^5$ times stiffer than the part gives a rigid obstacle's results to
$10^{-5}$. A joint tightened on its own loads nothing else: the supports read 0 N.

The lever's error is real: the washer tilts, which moves the bolt's pull
0.4 mm off its axis. A cube pressed with 1000 N at
$\mu_{\text f} = 0.3$ stands a push of 299 N and is refused at 301 N. (3.16) agrees with central
differences to $2\times10^{-3}$ or better, with points that have let go and points that slip, and
the half model equals the whole to $10^{-6}$. A hook with no support but the
bar it hangs on is generated round that bar.

**Buckling** (§11.4, `tests/test_buckling.py`). The least positive factor
is that of the dense eigenproblem to $10^{-4}$ in compression, under a
skew load and in tension with bending, and CalculiX 2.24's `*BUCKLE` to
$10^{-6}$ on curved elements, isotropic and anisotropic. (With springs
CalculiX differs: its factor for a stiffness $k$ is ours for $2k$, and ours
for $k$ is the one the closed form gives.) Euler's load is corrected for
shear, $P = P_E/(1 + P_E/(\kappa G A))$:

| Case | Mesh | Error | Reference |
|---|---|---|---|
| Fixed-free square column, $L/d = 17$ | 1, 2, 4 elements through | +2.2, +0.8, +0.5% | Euler |
| Fixed-free, $E_1 = 9000$ along it; 3000 with the rasters across | 2 through | +0.2%; +0.3% | Euler on the axial modulus |
| Clamped, a lateral spring at the tip | 2 through | +0.2% | $\tan kL = kL - (kL)^3EI/(k_sL^3)$ |
| Deep strip, tip force, $L/d$ = 12, 24, 48, $\nu = 0$ | 6 along $d$, 1 through | +5.2, +3.1, +2.1% | $4.013\sqrt{EI_zGJ}/L^2$, for a long thin strip (Timoshenko & Gere 1961) |
| PLA column through `validate`, `symmetry="y"`, thin across the plane | $h_t = 2$ mm | +0.6% | Euler; whole model −0.02% apart |

A bar clamped at both ends and heated buckles on its thermal stress within
2% of $4\pi^2EI/L^2$, and a bar in tension has no factor, also at a load far
past the one at which it would buckle if reversed. On the generative
bracket (`--quick`, `clamped`, $h_t$ = 2.5 mm) the factor is 17.1 in AlSi10Mg at
3 kN. The PLA design at 300 N has 3.18; there $\mathbf K +
0.99\lambda_b\mathbf K_\sigma$ has no negative pivot and $\mathbf K +
1.01\lambda_b\mathbf K_\sigma$ one, so no lower mode was missed (Sylvester's
law of inertia). The factor cost 1.7 s of a 61 s check (140,754 unknowns,
SuperLU) and 1.1 s of 42 s (92,130), and did not raise the peak memory.

**Heat conduction and thermal stress** (`tests/test_heat.py`, `tests/test_tet.py`)
on a 40 × 8 × 8 mm bar of $E = 70$ GPa, $\nu = 0.3$,
$\boldsymbol\alpha_T = 23\times10^{-6}$/K, $k = 167$ W/(m K), on the voxel
grid:

- 10 W through the bar into a film: the cold face is exact to $10^{-9}$, and
  the drop along the bar is within 1.5% of Fourier's law at $h = 1$ mm,
  aligned and cut;
- a wall of three layers, the middle one of steel, has 4.8% too little
  resistance at $h = 1$ mm, and half of that error at half the $h$: a
  sub-cell that both metals share conducts as their mean;
- heated evenly by 100 K and free, the bar grows by $\alpha_T\Delta\Theta L$ to
  0.1% and carries less than $10^{-4}E\alpha_T\Delta\Theta$. Held between
  walls it carries $E\alpha_T\Delta\Theta$ within 1%;
- a linear temperature through the depth, $\Delta\Theta$ from face to face:

| Case | $h=2$ mm (4 deep) | $h=1$ mm (8 deep) | Reference |
|---|---|---|---|
| Bar held at both ends, peak stress | −8.3% | −5.4% | $E\alpha_T\Delta\Theta/2$ |
| Free bar, spurious stress over $E\alpha_T\Delta\Theta/2$ | 0.28 | 0.14 | 0 |

Every gradient of eight responses (temperature, displacement, reaction,
compliance and stress) agrees with central differences: to $10^{-3}$ for
parameters and $10^{-4}$ for densities, each plain, with symmetry, with
load cases and with an inclusion.

On the tetrahedra of §11.3, against CalculiX 2.24 on the same distorted mesh:
conduction with three conductivities differs by at most
$5\times10^{-6}$ °C over a range of 22 °C. Displacement and Gauss stress
under a mechanical load and that temperature, with three expansion
coefficients, differ by at most $7\times10^{-7}$ of the largest value.
Through `validate`, at $h_t = 3$ mm, the bar's end temperatures are within
0.2% of Fourier's law and its growth within 1%.

A physics defined outside jig (electrical conduction,
`examples/custom_physics`, and an Arrhenius law that reads jig's
temperature) passes the same gradient checks on both backends
(`tests/test_custom_physics.py`).

**Surface conditions and shapes** (`tests/test_surface.py`,
`tests/test_shapes.py`):

- *Area* (5.7): a smooth surface within 0.6%. Sharp edges are cut: the wetted
  perimeter of a square channel reads −9.4, −6.4, −4.3, −3.3 and −2.4% at 4,
  6, 9, 12 and 18 sub-cells across.
- *Thick tube*, 10 mm inside radius, 16 mm outside, 10 MPa inside, a hot
  film inside and a cold one outside, in plane strain, both faces off the
  grid (Lamé's solution, and conduction through a cylinder):

| | $h=2$ mm | $h=1$ mm | $h=0.5$ mm | Reference |
|---|---|---|---|---|
| Work of the pressure | −4.7% | −2.2% | −1.0% | Lamé |
| Bore temperature, over the three grids | | 392.1 to 392.8 °C | | 391.89 °C |

  The peak von Mises stress at the bore is off by up to half the pressure
  (at most +16.6%), and does not settle as the grid is refined: where the surface
  cuts a voxel the pressure acts at sub-cell centres, not on the surface. The body-fitted check reads the
  bore at 391.91 °C with $h_t = 1.2$ mm.
- *Gyroid*: the volume of a thin wall is within 2% of
  $3.0915\,t/a$ (Schoen 1970) at $t/a = 0.05$ and within 6% at 0.1.
- *Strength* (8.6): the index at a uniform temperature is the cold one over
  $\varphi$, and its gradient agrees with finite differences.

Gradients of all of these with respect to dimensions agree with
central differences.

**Print direction and overhang** (§9.6, `tests/test_printing.py`):

- *Filter.* On an arch, and on random fields cut at three levels, no voxel
  is left without one of its five supports, counted voxel by voxel without
  the filter. No voxel it removed could have stayed. The six directions
  give the same result turned, to $10^{-12}$, and so does the half model
  against the whole. (9.8) agrees with central differences to $10^{-6}$,
  and through the density filter, projection and compliance to
  $2\times10^{-4}$.
- *Arm*, 48 × 12 × 24 mm at $h = 3$ mm, least compliance at 5000 mm³: with
  the limit the density model's compliance is 3.92 against 3.82 N·mm
  (+3%), and the shapes, checked at 1.5 mm, read 4.01 and 4.04 N·mm at 5080
  and 4977 mm³. The overhang falls from 339 to 122 mm².
- *Surface.* The 400 mm² underside of a table reads within 6%, because
  marching cubes chamfers its edges. A wall leaning 60° reads exactly.
- *Generative bracket in PLA*, 300 N, $h = 5$ mm, checked at 2.5 mm (the
  README's table): along $+y$, a limit of 45° takes the overhang from 2081
  to 807 mm² and the mass from 32.8 to 67.0 g. Without the mirror plane it is
  2856 to 963 mm², and 39.8 to 70.2 g. Along $+x$ it is 586 to 47 mm²,
  and 39.5 to 36.2 g; the lighter design meets its limits and the heavier one does
  not (failure index 0.658 and 0.717 against 0.667), so the difference in
  mass is the optimizer's scatter, not a gain.
- *Cost.* On the bracket's 2.5 mm grid (12,288 voxels, half model) the
  filter takes 0.4 ms and its adjoint 0.4 ms per response, twice that with
  the mirror plane across the build direction.

### 13.2 Known limitations

1. **The density model reads stress about 40% low** relative to the shape
   (§12.1). This costs three check rounds in the reference example.
2. **Faces on the domain boundary** lose half their fill ramp (§5.2).
3. **Medial kinks.** Where round-number dimensions align a medial surface of
   $\phi$ with sub-cell centres, $\mathrm dR/\mathrm d\boldsymbol\theta$ is
   a valid one-sided derivative and may differ from a central difference by
   about 1%.
4. **Regions select nodes, not material.** Load on void nodes past the
   part's edge does not reach the part.
5. **Normalization gradient.** $c$ is not differentiated (§8.3), so stress
   gradients are inconsistent by $\partial c$ in `generate` (damped,
   $\gamma = 1/2$).
6. **The filter at a symmetry plane** truncates and renormalizes rather than
   mirroring. This is a small bias in $\tilde\rho$ next to the plane.
7. **Statics; load cases share their supports.** Contact (§3.10, §3.11) is for
   small sliding, one step per load case. A part that touches itself and a load
   that comes and goes are not modelled. Of two bodies in contact only one is
   designed. On the voxel grid the part is taken to fit the obstacle:
   a clearance or an interference shows only in the body-fitted check. A
   joint that slides off has no result, so no optimizer can be steered back
   from it. There is no fatigue, and buckling is checked only on the body-fitted mesh,
   for a perfect elastic part (§11.4). A part held differently in different
   cases needs separate studies (§3.7). Anisotropy is limited to orthotropy along the grid axes (§3.1),
   with homogenized constants: no perimeters, infill pattern or local
   bond quality.
8. **The failure index knows material strength, not stability** (§8.1).
   A compressive strength $X_k^{\text{c}}$ above $X_k$ lets compressed
   members carry more, but a thin compressed strut or wall can buckle well
   below it. The body-fitted check finds that (§11.4), but no optimizer is
   steered by it: a design that fails has to be changed by you, with a
   thicker `min_thickness` or a tighter deflection limit. Results without that check
   say that buckling was not checked. Without
   `compressive_strength` the index is symmetric, which reads compression
   conservatively for a print.
9. **Analysis is not sign-off.** Confirm results with a body-fitted solver.
10. **Inclusions are bonded and take the part's elasticity, scaled** (§5.5).
   There is no slip or contact at the bond, and no knurl. An anisotropic
   part gives its anisotropy to the inclusion. The sub-cell layer at an
   inclusion's faces is a little too stiff across them.
11. **Springs are linear, and bolted faces are bonded unless
   `contact=True`** (3.4b, §9.1). With `contact=True` the wall is a `Contact`
   (§3.10): the face opens, pries and slips by itself, and what follows does not
   apply, except that friction and the preload left are still your numbers and that
   compression limiters, threaded holes and captive nuts are not modelled.
   Without it, a spring pulls as well as it pushes, and a bolted face held against the
   wall takes tension as readily as compression. A joint is modelled
   correctly only while `clamp()` stays positive, which is why it is
   limited: past that, the real joint opens and its load path changes. The
   preload's own stress in the boss is not analysed; the joint checks
   compare its mean under the head with the strength. Total clamp force
   above zero does not rule out prying, an edge of the face lifting under
   a moment, which also raises the bolt's tension above what is read.
   Slip, pressure and preload loss are judged by hand formulas on the
   reactions, with an assumed friction and an assumed fraction of the
   preload left (§9.1 lists where each errs). Compression limiters,
   threaded holes and captive nuts are not modelled.
12. **Meshes chamfer sharp edges or are not manifold** (§11.1). With
   marching cubes (the default), the median distance from points on sharp
   edges to the mesh stays at $0.3$ to $0.4\,h_m$ under refinement. Dual
   contouring, with exact crossings, brings it to $0.003$ to $0.008\,h_m$
   (it was about $0.05\,h_m$ with the linear crossings (11.4)). On smooth
   convex surfaces its vertices, where tangent planes meet, sit slightly
   outside: the sphere's volume reads $+0.25\%$ at $h_m = 1$ mm and
   $+0.056\%$ at 0.5 mm, against $+0.13\%$ and $+0.025\%$ with linear
   crossings, whose chords had partly cancelled that error. But on the
   rotated box, plate and thin wall of `benchmarks/surfaces.py` it leaves 3 to 30 non-manifold
   edges at every $h_m$ from 1 to 0.25 mm, and the count does not fall as
   the grid is refined (box: 4, 9, 15). At 2 mm the 1.5 mm wall has 89, and
   every method loses 37 to 65% of its volume.
13. **Polynomial blends read light.** This concerns generated shapes (11.2)
   and files saved before the rolling-ball fillet (4.2), which keeps
   $|\nabla\phi| = 1$ and reads an L of two boxes, and the parametric
   bracket, within 0.3% of their volume at 1 and 1.5 mm. Inside a blended
   Boolean (4.1), $\phi$ is not a
   distance: on the bisector of a 90° fillet $|\nabla\phi| \approx 0.71$.
   The fill (§5) assumes $|\nabla\phi| = 1$ near the surface, and the
   analysed volume falls below the mesh's as $k$ grows: on an L of two
   boxes at $h = 1$ mm, by 0.95%, 3.1%, 4.0% and 4.9% for $k$ = 0, 4, 8 and
   12 mm (the 0.95% is the boundary faces of item 2). With $k = 8$ mm the
   parametric bracket read 2.2% light at 1 mm. The mesh itself was then too
   heavy: where two faces are flush, (4.1) moves them out by $k/4$.
14. **The body-fitted mesh is not repeatable** (§11.3). fTetWild meshes
   differently on every run, even on one thread, so `validate` does too:
   on the 2 mm beam the peak stress varies by about 0.15% between runs.
   In 1 of 30 runs (supports as on the voxel model) the beam's peak in the
   zone of constant moment read +6.8% with normal deflection, 55 mm from
   any support. That mesh was not kept, and 110 further runs (x held at
   midspan by a spring) stayed within +0.12%, so its cause is unknown.
   One full test run failed the same beam test with PARDISO error −4 (not
   positive definite, in single and double precision); 130 further
   meshings did not repeat it, and its cause is unknown too. In those 130
   meshings fTetWild itself crashed twice with an access violation inside
   `pytetwild.tetrahedralize`. It now runs in a child process, and a crash
   is retried up to twice (`tetwild.py`); input that is not a closed
   triangle surface also crashes it rather than raising. Once, a full test
   run read the spring-supported bar's end displacement 14.3% low; 36
   further runs read +0.05 to +0.06%, so the cause, again, is unknown. The
   same shape meshed three times read the PLA bracket's failure index at
   0.891, 0.785 and 0.765: on a stress peak, mesh scatter can exceed 10%.
   Part of that is fTetWild alone: at the same target edge, 1.35 mm, and
   the same surface, two runs read 0.890 and 0.762. Six more meshings at
   1.25 to 1.45 mm, three before the exact crossings of §11.1 and three
   after, read 0.753 to 0.808, so a change of the surface mesher smaller
   than about 7% cannot be resolved with three meshings.

15. **Heat is steady, linear conduction** (§3.8). No radiation, transients or
   temperature-dependent conductivity, expansion or stiffness. Strength falls
   with temperature only where the material has a table (§8.8). A film's
   coefficient and ambient temperature are given unless a correlation
   supplies them. A film with an `area` stays on its region; without one it
   follows the surface (§3.9). Contact between parts has no resistance.
16. **Thermal stress converges at first order where the temperature varies**
   (§7.6, §13.1): four elements through a depth with a linear temperature
   read the held bar 8.3% low, and eight 5.4% low. The body-fitted check
   does not share this: its elements follow a linear temperature exactly.
17. **A face held at a temperature should lie on the grid, or the region
   should reach into the material.** Where the face cuts voxels, the held
   nodes are those inside, and the sub-cells between them and the face add
   a resistance that is not there.
18. **Interfaces conduct in parallel.** A sub-cell shared by the part and an
   inclusion conducts as their weighted mean, which is right along the
   interface and too conductive across it (§13.1, −4.8% resistance).
19. **Surface conditions are first order at the surface** (§5.6). Loads and
   films act at sub-cell centres, sharp edges lose a tenth of a sub-cell
   of area each, and the peak stress under a pressure $p$ carries noise of
   up to $p/2$. That matters where the stress is of the order of the pressure,
   not in a wall where it is many times larger. The body-fitted check settles
   such a peak.
20. **Surface conditions need a shape.** The density model refuses them, so
   `generate` cannot design a pressurised wall. `generate`
   with a film of given `area` works as before.
21. **A hot wall yields.** Where heat flux strains the hot side past yield,
   the elastic index only says that it does. The
   part may still serve for a number of cycles; jig has no plasticity and
   no fatigue.
22. **The overhang limit is on the voxels, not on the surface** (§9.6). No
   voxel of a design hangs, but the surface cut from them is wavy, and part
   of it leans more than 50°. On the PLA bracket at $h = 5$ mm along $+y$,
   807 mm² did, in 109 patches; no point of them was more than 3.6 mm from
   its patch's edge. Moving the samples next to the surface to half
   a voxel or to $0.35h$ from it did not remove this (663 to 766 mm² on the
   same design, against 813 mm² meshed without the check's $10^{-4}$ mm of growth).
   The **shape stage does not know the limit** and undoes part of it: on
   that design (2.5 mm stage grid) it took the mass from 67.0 to 31.2 g
   and the overhang from 807 to 1212 mm², with 5 places that start in mid-air.
   The filter's cone is $45°$ along the layer's axes and $35°$ along its
   diagonals, so it holds some material back that would print. Its angle test
   knows nothing of bridges either.
23. **The reported peak needs elements to work with** (§8.7). A concave fillet
   with fewer than about four elements to its radius is not resolved: a 2 mm
   one read −13 to +8% at $h = 1$ and +1 to +17% at 0.75 over random places,
   the highest in elements 29 to 36% full, which (8.5a)–(8.5d) leave alone. A
   member less than 2.5 elements deep is not corrected: tilted 25° to the
   grid it reads up to 29% high in tension, and aligned with it, two elements
   deep, 15% (sheet) and 27% (wire) low in bending. Sheets and wires four
   elements deep read bending between 12% low and 4% high. Low is not
   conservative, and before (8.5a)–(8.5d) noise hid part of it: a 4-element
   wire at 45° read −1.1%, and now −12.2%.

### 13.3 Open problems (the roadmap, stated formally)

- **P1. Close the model gap at its source.** Give model B a stress measure
  consistent with model A's $\sigma^\star$. One route is surface recovery
  on the projected field: sample stress at the $\tilde\rho = \tau$
  iso-surface, with the same anchoring rule. The other is model A applied to
  $\phi_{\text{gen}}$ directly, so that generation differentiates the
  shape's own response. Target: $\mu_\sigma \to 1 \pm 0.1$, making §12 a
  safeguard rather than a necessity. The second route is built (§11.2) and
  closes the gap on the stage's own grid. Between grids it does not: on the
  generative bracket the stage at 1.5 mm read 71–135 MPa where the shape at
  1 mm read 117–231 MPa ($\mu_\sigma$ = 1.48 to 2.38 across four rounds).
  The peaks sit at re-entrant corners against the load pad and bolt bosses
  (design note §17; measured before (11.11a), which closed the stage's
  other gap, material credited outside $\{\phi \le 0\}$, and (11.11c), which
  keeps members thick enough for its grid to read).
- **P2. Length-scale control.** The shape stage has a minimum thickness
  (11.11c); in the density stage the length scale comes only from the
  filter. Replace it with a robust formulation (eroded, intermediate and
  dilated projections, $\eta \in \{0.5 \pm \Delta\eta\}$; Wang, Lazarov &
  Sigmund 2011). This guarantees minimum solid and void sizes, and that
  would also bound $\mu$.
- **P3. Joint models.** Replace clamped faces and nodal loads with
  distributed coupling (RBE3-like) or contact. Bolt springs (§9.1) model
  the bolt, but its face is still clamped. Removing the clamp removes
  $\delta_{\text{bc}}$ as a tuning parameter (§8.5).
- **P4. Consistent stress sensitivities.** Differentiate the normalization,
  or use an aggregate that needs none (for example a lower-bound KS function
  with adaptive $P$).
- **P5. Scalable solves.** Use a geometric multigrid preconditioner for CG
  on the voxel hierarchy. This is required for
  $h \le 1$ mm generation.
- **P6. Convergence of check-and-correct.** Find conditions on $\mu$ under
  which (12.2) converges, and the size of its fixed-point gap from the true
  optimum of (2.3).
- **P7. Printed materials beyond step one.** (a) Tension–compression
  asymmetry: done. The full Tsai–Wu criterion is constrained through its
  inverse strength ratio (8.1), which is homogeneous.
  (b) Orientation off the grid axes, and build orientation as a design
  variable: $\boldsymbol\Pi$ becomes a rotation of $\hat{\mathbf D}$,
  $\mathbf Y$ and $\mathbf w$, which couples normal stress and shear, so §3.5's mirror
  plane must be refused unless the rotation keeps it. Ranking the six axis
  directions for a finished design is done (`print_orientations`).
  (c) Overhang limits tied to the build direction: done in the density stage
  at $45°$ (§9.6). Open: other angles, the shape stage, which does not know
  the limit, and the waviness that cutting a surface from voxels adds.
- **P8. Rough joins at fixed features.** The checked peak of a generated
  part next to a bolt boss moves as the check grid is refined (§13.2).
  This problem used to blame the blend of (11.2), whose width $k = h/2$
  tends to a sharp re-entrant edge, and asked for a fillet of fixed radius.
  For parametric shapes (4.2) is that fillet, and peaks at sharp joins
  settle with it. On three generated parts, radii of 2 and 3 mm gave no
  clear gain (`docs/design/fillets.md`). On the two brackets the filter has
  already made the joins shallow (a median of about 30° between the
  normals), so the ball fills little. Open: how much of the remaining
  movement is the roughness of $\phi_{\text{gen}}$, and whether the shape
  stage (§11.2) removes it. Using (4.2) in the shape stage would make
  $\phi(\mathbf x)$ depend on $\phi_{\text{gen}}$ at the ball's centre
  $\mathbf y$, so (11.9) would need a second set of sample points.

### 13.4 Provenance: what is standard, adapted or jig's own

Every method jig uses falls into one of three classes:

- **Standard**: the published method as published.
- **Adapted**: the published method with a stated departure.
- **jig's own**: no published source.

The tests in [`tests/test_conformance.py`](../tests/test_conformance.py)
hold the standard and adapted pieces to their sources' published numbers
or formulas, restated in the tests rather than copied from the reference
codes. The other test files check behaviour (convergence, gradients,
symmetry). The plan for the adapted and jig's-own rows is
[`docs/design/standardize.md`](design/standardize.md).

| Method | Where | Source | Class | Conformance |
|---|---|---|---|---|
| 8-node hexahedron, $2\times2\times2$ Gauss (3.3)–(3.4) | `hex8_stiffness` | Liu & Tovar 2014 (`lk_H8`) | Standard. Full integration, no $\bar{\mathbf B}$, which is not Ansys SOLID185's default | Entry for entry against top3d's 14 coefficients at three $\nu$; on 2026-12-10 the whole matrix also matched `top3d.m` to $10^{-16}$ in the same node order |
| Finite-cell sub-cell basis (5.1) | `subcell_stiffness` | Parvizian, Düster & Rank 2007 | Adapted: $n_c^3$ uniform sub-cells in place of an adaptive octree | $\sum_k\hat{\mathbf K}_k = \hat{\mathbf K}^0$ for $n_c$ = 1 to 4 |
| Smoothed fill $H(-\phi/w)$ (5.2) | `Discretization.inside` | Parvizian, Düster & Rank 2007 (the indicator it replaces) | Adapted, kept: the FCM's sharp indicator is not differentiable in $\boldsymbol\theta$, so jig smooths it. The bias where $\lvert\nabla\phi\rvert < 1$ is a separate open fix (§13.2 item 13, P1) | `test_validation.py` |
| Modified SIMP (§6) | `LinearElastic.stiffness_scale` | Sigmund 2007 | Standard | `test_density_interpolation_is_modified_simp` |
| Supports, springs (3.4b) | `Discretization` | textbook | Standard | `test_springs.py` |
| Forces spread evenly over a region's nodes, through its centroid | `Discretization` | none | Adapted: nodal, not consistent, loads (§3.4) | `tests/test_regions.py`: a bar pulled off the grid |
| Remote loads (3.4a) | `remote_nodal_forces` | MSC Nastran RBE3 | Standard: equal weights, translational DOFs | Against Nastran's least-squares form $W G (G^{\mathsf T}WG)^{-1}[\mathbf F;\boldsymbol{\mathcal M}]$ |
| Region selection tolerance (§3.4) | `Discretization._select` | none | jig's own | `test_regions.py` |
| Sparse direct solve; single precision refined by CG (3.6a) | `physics/sparse.py` | PARDISO, SuperLU; Higham & Pranesh 2021 | Standard | `test_sparse.py` |
| Failure indices: von Mises, Hill, Tsai–Wu (8.1) | `materials.py` | Hill 1948; Tsai & Wu 1971 | Standard | `test_materials.py` |
| Solid-material stress, qp relaxation $q = \tfrac12$ (8.2) | backends | Duysinx & Sigmund 1998; Bruggi 2008 | Standard | `test_backends.py` |
| P-norm with adaptive normalization (8.3) | `_max_stress` | Le et al. 2010 | Standard. $c$ is not differentiated, as in the paper | `test_backends.py` |
| Surface-recovered peak and anchoring rule (8.5) | `surface_stress` | none | jig's own. The standard alternatives are averaged nodal stress and SPR; an SPR fit in the slivers lost the peak at a coarse hole (−25%) | `test_validation.py` |
| Slivers read from their neighbours (8.5a)–(8.5d) | `Slivers` | Badia, Verdugo & Martín 2018 (the extension); Wilson et al. 1973 (the nine terms) | Adapted: the extension is applied to the solution instead of constraining the solve, over the nearest elements under the surface instead of one aggregate root, with the quadratic terms added. Which slivers (8.5d) is jig's own | `test_surface_peak.py`: a quadratic displacement read exactly with the outer nodes scrambled |
| Density filter (9.2) | `density_filter` | Bruns & Tortorelli 2001; Bourdin 2001 | Standard. Adapted at a symmetry plane: truncated, not mirrored (§13.2 item 6) | Against top88's filter (Andreassen et al. 2011), four radii, two voxel sizes |
| Projection (9.3) | `project` | Wang, Lazarov & Sigmund 2011 | Standard | Limits and derivative |
| Continuation (§9.5): $\beta$ doubled every `beta_every`; move $m_0\min(1, 4/\beta)$ | `_generate`, `MMAOptimizer.phase`, `OCOptimizer.phase` | none (in the manner of Wang, Lazarov & Sigmund 2011) | jig's own schedule, kept and labelled. Each paper uses its own schedule, so there is no standard one to adopt | none |
| AM filter (9.6)–(9.8) | `OverhangFilter`, `print_sweep` | Langelaar 2016, 2017 | Adapted: the smooth minimum's $\varepsilon$ scales with the densities, so void prints as void; support is capped at 1, so nothing prints denser than solid. His $P$, $Q$ and five supports | Exact result on an arch, level by level, against a voxel-by-voxel test; the kernels against a NumPy reference; finite differences; `test_printing.py`, `test_kernels.py` |
| Support under required solids (9.9)–(9.10); a mirror plane across the build direction (§9.6) | `OverhangFilter.unsupported`, `.directions` | none | jig's own | `test_printing.py` |
| Overhang of a finished surface (§9.6) | `overhangs` | none | jig's own: the usual angle test on a mesh; the 5° tolerance and the 0.3 mm first layer are jig's choices | A table, leaning walls, a hook and a point in mid-air |
| MMA (§10.1) | `mma.py` `MMA` | Svanberg 1987, 2007 (`mmasub`) | Standard: `mmasub`'s asymptote rule, clamps and coefficients; `generate` sets the move limit (0.2, 0.05 with a stress limit) | Asymptotes and bounds against `mmasub`'s rules; five steps against the same subproblem solved through its dual, to 1e-7; Svanberg's five-segment cantilever, $(6.016, 5.309, 4.494, 3.502, 2.153)$, weight 1.340 |
| GCMMA (§10.4) | `mma.py` `GCMMA` | Svanberg 2007 | Adapted, kept and documented: a candidate is accepted when the shortfall is within $10^{-7}(1 + \lvert f(\hat{\mathbf x})\rvert)$, where Svanberg 2007 states the exact test $\tilde f_i \ge f_i$; the tolerance keeps rounding from holding the inner loop | The same cantilever |
| Optimality criteria (§10.3) | `OCOptimizer` | Andreassen et al. 2011 (top88) | Adapted, kept and documented: a variable at 0 can grow again ($\max(z, 10^{-3})$, where top88's stays at 0); bisection on the linearized constraint (10.4), which is top88's when the constraint is linear (density filter, no projection) and is needed once projection makes it nonlinear | One step against top88's update with the density filter |
| Check and correct (12.2), §12.3 | `retarget`, `correct.Loop` | none | jig's own | `test_generative.py`, `test_events.py`, `test_correct.py` |
| Error of a voxel check (12.4) | `errorbars.check_twice` | textbook (Richardson's extrapolation) | Adapted: used as an error bar, not to extrapolate; the floor for stress is jig's own | `test_errorbars.py`; four brackets, §12.2 |
| Reinitialization of a generated shape (11.1b) | `spline.redistance_samples` | Osher & Fedkiw 2003 (signed distance by reinitialization); Sethian 1999 (crossings along grid lines); Maurer, Qi & Raghavan 2003 (exact EDT, SciPy) | Standard: first-order distance next to the surface, capped at the interpolated crossing; exact distance transform elsewhere | Scaled sphere to $h/2$ (to $0.01h$ next to the surface); a thin ridge keeps its width; a grey gap reads far outside |
| Load path of a shape check (§12.2) | `Discretization.unsupported_loads` | none | jig's own: connected components of the elements $\ge 5\%$ full | A cut beam, whole and half model; the two-piece cantilever |
| Marching cubes (§11.1) | `contour.marching_cubes` | Lewiner et al. 2003; Lorensen & Cline 1987 | Standard (scikit-image) | `test_surfaces.py` |
| `mc-project` (11.5) | `project_to_surface` | none | jig's own | `test_surfaces.py` |
| Dual contouring (11.6)–(11.7) | `contour.dual_contour` | Ju et al. 2002 | Standard: exact crossings (roots of $\phi$ on each edge, `edge_roots`, Illinois method: Dowell & Jarratt 1971), singular values below 0.1 truncated. Kept and documented: the vertex is clamped to its cell; edges to the closing layer keep (11.4) | The QEF solve, brute force against Brent roots, on a box and a sphere; every vertex on a box and one on each corner; the root search on a near-tangent edge |
| Cubic B-spline field (11.8) | `spline.evaluate`, `fit` | Unser 1999 | Standard | Against `scipy.ndimage.map_coordinates`; `fit` interpolates |
| Rolling-ball fillet (4.2)–(4.4) | `Ops.rolling_ball` | Rossignac & Requicha 1986; the search: Yuille & Rangarajan 2003 | The operation is standard. The pointwise search (4.3) is an adaptation: a convex-feasible descent for convex solids only | `test_fillet.py`: arcs at five angles, a three-face corner, a torus, the L's volume, finite differences, NumPy against JAX |
| Smooth union $\operatorname{smin}_k$ (4.1) | `ad.smin` | Quílez (web article) | jig's own choice, now only in (11.2) and in files saved before the fillet | `test_fillet.py` (an old file) |
| Fastener dimensions, bolt stiffness, proof loads | `fasteners.py` | ISO 273, 4762, 7380-1, 10642, 4017, 7089, 898-1, 3506-1; VDI 2230 | Standard. The socket outside diameters are jig's own (measured drives) | `test_fasteners.py` |
| Share of each mount (9.1f) | `joints.py` `MountShare`, `mount_forces`; `Part.mount_constraints` | textbook (elastic bolt group) | Adapted: as a lower limit on each mount's reaction; the limit and the rule for idle mounts are jig's own | `test_mounts.py`, by statics and finite differences |
| Joint checks (9.1b), (9.1c) | `joints.py` `BoltStress`, `PreloadNeeded` | textbook statics, in the manner of VDI 2230 (which was not consulted for them) | Adapted: slip as a preload needed, `safety` on the load; $\chi$ from Tome 2000, $\mu_{\text f}$ assumed | `test_joints.py`, by statics |
| Contact by penalty, Coulomb friction with an elastic stick (3.11), (3.12) | `physics/contact.py` `Points.law` | Wriggers 2006 | Standard; the voxel grid's points at the obstacle (sub-cells just outside it) are jig's own | CalculiX's face-to-face contact, Hertz, Lamé |
| Contact solved on the touching unknowns by GMRES or condensed (3.14) | `ContactProblem`, `gmres`, `ContactProblem.direct` | Saad & Schultz 1986; static condensation: textbook | GMRES is standard, without restarts; when to factor again and when to condense is jig's own | The same tests; the condensed solve against a dense one |
| Contact between elastic bodies (3.17) | `body_fitted.contact_points`, `discretize.contact_points`, `physics/joined.py` | Wriggers 2006 | Standard: one side's points against the other's surface | CalculiX's face-to-face contact |
| Slip of a bolt group (9.1d), (9.1e) | `least_preload`, `ring_speed` | textbook (the kinematic theorem of limit analysis) | jig's own use of it: friction on the bore's edge, solved for the preload | Couples and eccentric forces by hand, a sweep of motions, finite differences |
| Steady conduction on the hexahedron, SIMP conductivity (3.9) | `scalar_stiffness`, `physics/heat.py` | Zienkiewicz, Taylor & Zhu 2013; Bendsøe & Sigmund 2003 | Standard; on cut cells adapted as the finite-cell row | `test_heat.py` |
| Thermal strain and its penalized load (7.6a) | `ThermalExpansion` | Rodrigues & Fernandes 1995; Gao & Zhang 2010 | Standard. The trilinear temperature is used, not the element mean (§7.6) | Closed forms in `test_heat.py`; CalculiX C3D10 for the tetrahedra |
| Peak temperature (7.7) | `MaxTemperature` | Le et al. 2010 (its P-norm and normalization) | jig's own use of them on temperature, at the stress samples and with the stress relaxation's weight | `test_heat.py` |
| Chained adjoint (7.8) | `NumpyAnalysis._pull_back` | textbook (reverse-mode differentiation) | Standard | Finite differences, `test_heat.py`, `test_custom_physics.py` |
| Surface area from the fill (5.7) | `SurfaceMeasure` | none | jig's own. Codes of the finite-cell kind integrate over a reconstructed surface | Areas of known shapes, closed surfaces and transposes, `test_surface.py` |
| Pressure and films on it (§3.9) | `SurfaceLoadSolver`, `HeatSolver._films` | textbook, on the area above | Adapted: one point per sub-cell, beside the surface | Thick tube against Lamé and cylindrical conduction |
| Linear buckling (11.17), (11.18) | `geometric_stiffness`, `critical_factor` | Zienkiewicz, Taylor & Zhu 2013 | Standard: initial-stress stiffness of the full quadratic strain, dead loads | Euler, lateral-torsional and dense references and CalculiX `*BUCKLE`, `test_buckling.py` |
| Its eigen-solver (11.19) | `buckling._largest` | Lanczos 1950 | Adapted: standard Lanczos with full reorthogonalization in $\mathbf K$'s inner product; the rule for "no mode" is jig's own | Dense eigenvalues, `test_buckling.py` |
| Strength against temperature (8.6) | `Thermal.strength_factor` | none | jig's own: one fraction for every direction | `test_heat.py` |

**The departure the conformance tests found, and its fix.** Dual
contouring used to take each crossing $\mathbf p_i$ from (11.4), which is
exact only where $\phi$ is linear along the grid edge; Ju et al. assume
exact intersections. On a box at $h_m = 1$ mm, a grid edge next to the
box's edge has its inside sample nearer another face. There $\phi$ bends
along the edge, the crossing landed 0.076 mm off its face, and the cell's
vertex 0.147 mm inside the box. With the crossings found by root search
(§11.1), every vertex of that box is on its surface to $10^{-9}$ mm and
each corner is recovered to $1.7\times10^{-6}$ mm, which is the rounding
of the box's own $\phi$ at its corners (`ops.length` adds $10^{-12}$ under
the square root).
`test_dual_contouring_puts_every_vertex_on_a_box_and_one_on_each_corner`
was a strict `xfail` and now passes.

---

## 14. Symbol-to-code map

| Symbol | Code | Location |
|---|---|---|
| $h,\ N_e$ | `grid.h`, `grid.n_elements` | `physics/fem.py` `VoxelGrid` |
| $E_0,\ \hat{\mathbf D}$ | `ElasticMaterial.elasticity()`; `Discretization.E0`, `.D_hat` | `materials.py`, `physics/discretize.py` |
| (3.2) $\hat{\mathbf D}$, $\mathbf V$ | `elasticity_matrix(1, nu)`, `VON_MISES_FORM` | `physics/fem.py` |
| $E_k,\ \nu_{kl},\ G_{kl},\ X_k,\ X_k^{\text{c}},\ X_{kl}$ | `OrthotropicMaterial.E`, `.nu`, `.G`, `.strength`, `.compressive_strength`, `.shear_strength` | `materials.py` |
| $\mathbf C,\ \boldsymbol\Pi$ | `OrthotropicMaterial._compliance`, `._to_grid` (`axes`) | `materials.py` |
| $(\mathbf Y,\ \mathbf w)$ (8.1a–b) | `ElasticMaterial.strength_measure()` | `materials.py` |
| $(\mathbf M,\ \mathbf m)$, (8.1), (8.4a) | `StressMeasure.M`, `.m`, `.value`, `.gradient`; `StressResponse.measure(material)`, `Analysis.stress_measures[label]` | `physics/fem.py`, `responses.py`, `backends/base.py` |
| $\mathbf B(\boldsymbol\xi)$ | `strain_matrix(xi, h)` | `physics/fem.py` |
| $\hat{\mathbf K}^0$ | `ke`, `K_el` | `hex8_stiffness`, `Discretization` |
| $\hat{\mathbf K}_k,\ \boldsymbol\xi_k$ | `K_sub`, `xi_sub` | `subcell_stiffness` |
| $\mathbf D_0\mathbf B_k$ | `DB_sub`, `DB_el` | `Discretization` |
| $n_c,\ w$ | `Settings.cells`, `projection_width` | `study.py`, `Discretization` |
| $H,\ \Lambda$ | `Discretization.inside(phi, shift)` | `physics/discretize.py` |
| $v_e,\ s_{ek},\ \omega_{ek}$ | `Model.vol`, `Model.scale`, `Model.ws` | `backends/numpy_backend.py` |
| $\beta_{ek},\ m$; $\beta_e,\ m_e$ (5.6), (6.3) | `incl_fill`, `incl_scale`; `incl_fill_el`, `incl_scale_el` (`_inclusion_fields`); `Inclusion`, `Study.inclusions` | `Discretization`, `responses.py`, `study.py` |
| $\alpha^{\text{p}}_{ek}$ (5.6) | `room`, `np.minimum(a, room)` in `shape_model` | `backends/numpy_backend.py` |
| $\epsilon,\ p$ | `Settings.emin`, `Settings.penal` | `study.py` |
| $\mathbf a^{\mathsf T}\partial\mathbf K/\partial s_{ek}\,\mathbf b$ | `LinearElastic.contract` | `physics/fem.py` |
| $\varsigma$ | `sym_factor` | `Discretization` |
| $\hat{\mathbf L}$, (3.6a); the mode ladder | `PardisoFactor` (`mode`, `_analyse`, `_solve_refined`, `_fall_back`); `PARDISO_MODES`, `pardiso_memory_budget`, `pardiso_start` (checks: `verify`), `SINGLE_MIN_UNKNOWNS` | `physics/sparse.py`, `optimize.py` |
| $\mathbf f^{(\ell)}$, $n_\ell$; (3.7) | `Discretization.F[l]`, `.cases`; `LinearElastic.solve_rhs` | `physics/discretize.py`, `physics/fem.py` |
| $\mathcal L_R$ | `response.case`, `Discretization.response_cases(r)` | `responses.py`, `Discretization` |
| (3.4a): $\mathbf F,\ \boldsymbol{\mathcal M},\ \mathbf x_p$, $\mathbf J_\Gamma$ | `RemoteLoad.force`, `.moment`, `.point`; `remote_nodal_forces` | `responses.py`, `physics/discretize.py` |
| $\sum_\ell\boldsymbol\lambda^{(\ell)\mathsf T}\partial\mathbf K\,\mathbf u^{(\ell)}$ (7.4a) | `LinearElastic.contract(a, b)` with (C, ndof) rows | `physics/fem.py` |
| (7.4), (7.8): every response's $\boldsymbol\lambda$, physics by physics | `PhysicsSolver.vjp`; `NumpyAnalysis._pull_back`; `ElasticitySolver.vjp` (one solver call); `SOLVE_BATCH_BYTES` | `physics/base.py`, `backends/`, `physics/elasticity.py`, `physics/fem.py` |
| $\mathbf X_s$, $\boldsymbol\Psi$ and the order of the physics (§7.8) | `Evaluation.states`, `Model`; `study_physics` (`provides`, `reads`, `uses`) | `physics/base.py`, `backends/base.py` |
| $\boldsymbol\Theta$, $\mathbf k$, $k_0$, $\hat{\mathbf G}_k$ (3.9) | `states["temperature"]`; `Thermal.conductivity`, `thermal_properties()`; `scalar_stiffness` | `materials.py`, `physics/fem.py`, `physics/heat.py` |
| $s^\Theta_{ek}$, $\epsilon_\Theta$ | `interpolate`, `LinearVoxelSolver.weights`; `HeatConduction.void_ratio` | `physics/base.py`, `physics/linear.py`, `physics/heat.py` |
| $\mathbf q,\ \mathbf C_\Theta,\ \Theta_\infty,\ \Gamma_\Theta$ | `HeatSource.power`, `Convection.conductance`, `.ambient`, `FixedTemperature`; `HeatSolver.sources`, `.film` | `physics/heat.py` |
| $\boldsymbol\alpha_T,\ \Theta_0$; $\mathbf f_\Theta$, $\mathbf g_{ka}$ (7.6a), (7.6b) | `Thermal.expansion`, `Elasticity.stress_free_temperature`; `ThermalExpansion.load`, `.g`, `.load_vjp`, `.stress` | `materials.py`, `physics/elasticity.py` |
| $S_\Theta$, $\Theta_{\min}$ (7.7) | `MaxTemperature.evaluate`, `coldest` | `responses.py`, `physics/heat.py` |
| Conduction and thermal strain on tetrahedra (§11.3) | `TetConduction`, `thermal_load`, `at_gauss`; `TetHeat`, `TetElasticity`; `Validation.not_checked` | `physics/tet.py`, `body_fitted.py` |
| $\mathbf l$; (7.3a) with $\mathbf x_p$ | `mean_displacement_vector(region, direction, point)`; `Displacement.point` | `Discretization`, `responses.py` |
| $T_\Gamma$ (7.5): $\boldsymbol\gamma$, $\mathbf d$, $\mathbf x_c$, $T_0$ | `ReactionForce`, `ReactionMoment(about=...)`, `offset`; `reaction_vector(region, direction, about)` | `responses.py`, `Discretization` |
| $k_{\Gamma,i}$, $\mathbf k_s$ (3.4b) | `Spring.stiffness`; `Discretization.springs`, `LinearElastic.set_bcs(..., springs)`, `FreeBlockPattern.diag_dest` | `responses.py`, `discretize.py`, `fem.py`, `sparse.py` |
| $k_b$ (9.1a), $A_s$, proof load; $F_{\text{pre}}$, $\Phi$ (§9.1) | `Fastener.axial_stiffness(grip)`, `.stress_area`, `.proof_load(grade)`; `BoltHole.stiffness`, `.preload`, `.seat_region`, `.tension()`, `.clamp()` | `fasteners.py`, `interfaces.py` |
| $\chi,\ \mu_{\text f},\ S_{\text F}$ (§9.1) | `Joint.preload_left`, `.friction`, `.safety`; `PRELOAD_LEFT`, `FRICTION` | `joints.py` |
| $p_i,\ \sigma_i,\ A_{\text{bear}},\ X^{\text c}$ (9.1b) | `BoltStress`; `Fastener.bearing_area`; `crushing_strength`, `refuse_crushing` | `joints.py`, `fasteners.py` |
| $F_{\text{need}}$ (9.1c), (9.1d); $\pi_i$; $\bar v_i$ (9.1e) | `PreloadNeeded`, `least_preload`; `share`; `ring_speed`; partials: `_joint` | `joints.py`, `backends/numpy_backend.py` |
| $\tilde{\mathbf K}\mathbf v$; (7.5a) | `LinearElastic.apply`; `_reaction`, `_support_forces` | `physics/fem.py`, `backends/` |
| $\kappa_e$ | `stress_mask(margin, within)` | `Discretization` |
| $q,\ P,\ \delta_{\text{bc}}$ | `StressResponse.relax`, `.P`, `.ignore_near_bcs` | `responses.py` |
| $c$ | `Analysis.stress_scales[label]` | `backends/base.py` |
| $\sigma^\star$ | `Evaluation.peaks`, `surface_stress` | `Discretization` |
| $\mathcal B_e,\ \mathbf n_e$; $u_{i,jj}$, $\mathbf u'$ (8.5a)–(8.5d) | `Slivers`: `_base`, `inward` ($-\mathbf n_e$); `correct` (its `quad` is $\tfrac h2 u_{i,jj}$), `strain`; `FULL`, `UNDER`, `DEPTH` | `physics/slivers.py` |
| $\boldsymbol\rho,\ \tilde{\boldsymbol\rho},\ \bar{\boldsymbol\rho}$ | `z`, `xt` / `filtered(z)`, `rho` | `topology.py` `DesignMap` |
| $\mathcal S,\ \mathcal V,\ \mathcal F$ | `solid`, `void`, `free` | `DesignMap` |
| $d_{\text{cl}},\ d_{\text{head}},\ d_{\text{bear}},\ d_{\text{tool}}$; $t_{\text{boss}},\ t_{\text{seat}}$ (§9.1) | `Fastener.clearance`, `.head_diameter`, `.bearing_diameter`, `.tool`, `.access_diameter`; `BoltHole.boss`, `.seat`, `.outer_radius` | `fasteners.py`, `interfaces.py` |
| $F_{\text{pre}}$, screw and face regions (§9.1) | `HeatSetInsert.preload`, `.screw`, `.face`, `.pull_out()`, `.torque_out()` | `interfaces.py` |
| $\mathbf H,\ r$ | `density_filter(grid, radius)` | `topology.py` |
| $\beta,\ \eta$ | `state["beta"]`, `project(x, beta, eta)` | `topology.py` |
| $\hat{\mathbf b}$, the limit on $\psi_{\text{oh}}$ (9.5) | `Process.build`, `Process.max_overhang`; `overhangs`, `PrintCheck` | `interfaces.py`, `printing.py` |
| $\boldsymbol\xi$, $s_e$ (9.6)–(9.8) | `OverhangFilter.print`, `.pull_back`; `print_sweep`, `print_sweep_adjoint`; `P_HELD`, `Q_HELD`, `EPS_MIN` | `printing.py`, `kernels.py` |
| $\mathcal S_\downarrow$, $U$ (9.9), (9.10) | `OverhangFilter.seats`, `.unsupported`; `problem_values` in `_generate` | `printing.py`, `topology.py` |
| The exact filter on $\tilde{\boldsymbol\rho}$ (§9.6) | `OverhangFilter.printable`, `print_sweep_exact`; `DesignMap.surface` | `printing.py`, `kernels.py`, `topology.py` |
| $\hat g_i$; (12.2), (12.3) | `targets`; `retarget` | `generate`, `refine`, `optimize`; `limits.py` |
| $\Delta_i$, $t$ (12.4) | `check_twice`, `stress_floor`; `member_size` | `errorbars.py`; `topology.py` |
| the rounds of §12.2 and §12.3; $\eta$ | `Loop`; `INSIDE` | `correct.py` |
| (10.0): $f_i$ and its gradient, $\bar s_i$; $v_i$ | `normalized`, `normalized_gradient`, `reference`; `over_limit` | `limits.py` |
| $\mu_i$ | `checks[r]["check"] / checks[r]["model"]` | `GenerationResult.checks`, `OptResult.checks` |
| $\tau,\ \phi_{\text{gen}}$; (11.1b) | `level`, `_shape_at_level`; `redistance_samples` | `density_to_shape`; `spline.py` |
| $K_r$, $R_j$ | `stress_regions`, `regional_boxes`, `split_stress` | `topology.py` |
| $m_0$, $L$, $U$ | `MMA.move`, `low`, `upp` | `mma.py` |
| $m = m_0\min(1, 4/\beta)$, asymptote reset | `MMAOptimizer.phase` | `optimizers.py` |
| $f_0$, $f_i$ and gradients in $\mathbf z$; probe | `problem_values`, `trial` | `topology.py` `_generate` |
| $\lambda_{\text{oc}},\ \zeta$ (10.3) | `lam`, `OCOptimizer.damping` | `optimizers.py` |
| $\varrho_i$, $\delta_i$, $d$ (10.5) | `rho0`/`rho`, `short0`/`short`, `dist` | `mma.py` `GCMMA.step` |
| $\operatorname{smin}_k$ | `ad.smin`, `ops.smin`; `method="polynomial"` | `ad.py`, `ops.py`, `geometry.py` |
| $r_b$, (4.2)–(4.4) | `blend` with `method="rolling-ball"`; `Ops.rolling_ball`, `_ball_centre`, `BALL_STEPS`, `FILLET_MIN_COS` | `geometry.py`, `ops.py` |
| $h_m$; (11.4)–(11.7) | `resolution`, `method`; `dual_contour`, `edge_roots`, `QEF_TRUNCATION`, `project_to_surface`, `sdf_gradient` | `backends/mesh.py` `realize_mesh`; `backends/contour.py` |
| (11.8): $B_3,\ h_s,\ \varphi_{\mathbf m}$; fit, start, reinitialization | `spline.evaluate`, `fit`, `fit_region`, `redistance`, `coefficient_grid`; `BSplineField.h`, `.coefficients` | `spline.py`, `geometry.py` |
| $\mathcal C$ (11.2), $\phi'_{ek}$ (11.9) | `topology.compose`; `SplineShape.phi` with `_Given` | `topology.py`, `refine.py` |
| (11.10), held $\omega$ | `Analysis.run_sdf(phi, geometry, gradients, hold_weights)`, `NumpyAnalysis.sdf_model` | `backends/base.py`, `numpy_backend.py` |
| $\phi_s,\ s,\ \varepsilon_s$ (11.11a), (11.11b) | `spline.distance`, `slope_size`, `SLOPE_FLOOR`; `ops.bspline_distance`; `SplineShape.phi`, `.chain` | `spline.py`, `ops.py`, `refine.py` |
| $t,\ g_t$ (11.11c), (11.11d) | `Process.min_thickness`, `refine(min_thickness=...)`; `MinThickness`, `P_THIN`, `THIN_TOL`, `FACING`, `OPPOSITE`, `MIN_VOXELS`; `SplineShape.look`, `.chain_at`; `spline.scattered` | `interfaces.py`, `thickness.py`, `refine.py`, `spline.py` |
| $\mathbf B_s$, (11.11), symmetry fold | `spline.LatticeBasis`, `.T`; `SplineShape.chain`; `spline.mirror`, `fold` | `spline.py`, `refine.py` |
| The start, made whole; necks of a check | `spline.thicken`, `fit_region(least=...)`; `Discretization.necks`, `LEAST_NECK` | `spline.py`, `physics/discretize.py`, `topology.py` |
| The stage's MMA, bounds, move, best iterate | `refine`, `_refine` | `refine.py` |
| §11.3 mesh: $h_t$, $\delta_w$, $\vartheta_f$; snapping; validity | `validate(size=)`, `tet_mesh(envelope=)`, `FEATURE_ANGLE`; `_snap_to_features`; `_valid`, `_move_keeping_valid` | `body_fitted.py` |
| (11.12)–(11.13): $N_a$, Gauss rule, $\mathbf K_e$ | `shape_functions`, `shape_derivatives`, `GAUSS_L`, `GAUSS_W`; `element_stiffness`; `TetElastic` | `physics/tet.py` |
| (11.14)–(11.15): consistent and remote loads, HRZ springs | `face_loads`, `TRI_L`, `TRI_W`; `_remote_traction`; `_area_weights(hrz=True)` | `physics/tet.py`, `body_fitted.py` |
| Symmetry holds | `_symmetry_holds` | `body_fitted.py` |
| (11.16): $\mathbf G^{-1}$, $\bar{\boldsymbol\sigma}_a$; reported peaks | `_GAUSS_TO_CORNER`, `nodal_average`; `Validation.peaks`, `.unaveraged` | `physics/tet.py`, `body_fitted.py` |
| $\phi_O$, $\delta_j$, $\hat{\mathbf n}_j$ (3.11); $A_j$, $\mathbf N_j$, $k_{\text n}$, $k_{\text t}$, $k_O$ | `Contact.against`, `.gap`; `Points.gap`, `.normal`, `.area`, `.N`, `.kn`, `.kt`, `PENALTY`, `STICK`; `Contact.stiffness`; made by `contact_points` | `contact.py`, `physics/contact.py`, `physics/discretize.py`, `body_fitted.py` |
| $\mathbf t_j$, $\mathbf C$ (3.12); $\mathbf u^0$, $\mathbf f_{\text{pre}}$ (3.13); (3.14); (3.15), (3.16) | `Points.law`; `ContactProblem.run`, `Path.tight`, `Spring.preload`; `.newton`, `.step`, `.descend`; `.adjoint`, `.by_area`, `Points.slope_by_trial` | `physics/contact.py`, `responses.py` |
| (3.17); (3.18) | `Points.N`, `.mate`, `.links`; `Joined`, `TetElasticity.touch`; `Ties`, `Spring.anchor`, `BoltHole.through`; `Body`, `BodyResponse` | `physics/contact.py`, `physics/joined.py`, `body_fitted.py`, `bodies.py`, `responses.py`, `interfaces.py` |
| $\mathbf K_\sigma$ (11.17); $\lambda_b$, $\mu_b$, $\mu_0$, $\vartheta$, $r$ (11.18), (11.19) | `geometric_stiffness`; `critical_factor`, `_largest`, `FACTOR_MAX`, `TOL`, `MIN_STEPS`, `MAX_STEPS`; `Validation.buckling`, `.buckling_unchecked`, `.buckling_met`; `Part.min_buckling_factor`, `Study.min_buckling_factor` | `physics/buckling.py`, `body_fitted.py`, `limits.py` |
| CalculiX reference model | `write_inp`, `read_dat`, `solve`, `solve_buckling`, `solve_contact`, `ensure_ccx` | `calculix.py` |
| $A_{ek}$, $\mathbf A_{ek}$, $\Delta_{\mathbf c}$, $\hat\alpha$ (5.7) | `SurfaceMeasure.area`, `.vector`, `._differences`, `.solid`; transposes `area_vjp`, `vector_vjp` | `physics/surface.py` |
| $\mathbf C_\Gamma$, $\mathbf q_\Gamma$; (7.9b) | `HeatSolver._films`, `.loads`; `._films_vjp`, `.pull` | `physics/heat.py` |
| $\mathbf f_\Gamma$ (3.10), (7.9a) | `SurfaceLoadSolver.solve`, `.vjp`; `Pressure`, `AeroPressure`, `Profile` | `physics/loads.py` |
| `heat_input`, `force_input` and their sum | `INPUTS`, `add_states`; `Discretization.record_inputs` | `physics/base.py`, `physics/discretize.py` |
| $f_D$, $\mathrm{Nu}$; complex step | `darcy_friction`, `nusselt`; `with_derivatives` | `physics/correlations.py` |
| $\varphi,\ \varphi'$ (8.6) | `Thermal.strength_factor`, `.strength_slope`; `StressResponse.softening` | `materials.py`, `responses.py` |

---

## 15. References

- Allaire, G., Jouve, F., Michailidis, G. (2016). Thickness control in structural optimization via a level set method. *Struct. Multidisc. Optim.* 53, 1349–1382.
- Amza, C. G., Zapciu, A., Baciu, F., Vasile, M. I., Nicoara, A. I. (2021). Accelerated aging effect on mechanical properties of common 3D-printing polymers. *Polymers* 13(23), 4132.
- Andreassen, E., Clausen, A., Schevenels, M., Lazarov, B. S., Sigmund, O. (2011). Efficient topology optimization in MATLAB using 88 lines of code. *Struct. Multidisc. Optim.* 43, 1–16.
- Badia, S., Verdugo, F., Martín, A. F. (2018). The aggregated unfitted finite element method for elliptic problems. *Comput. Methods Appl. Mech. Eng.* 336, 533–553.
- Bendsøe, M. P. (1989). Optimal shape design as a material distribution problem. *Structural Optimization* 1, 193–202.
- Bendsøe, M. P., Sigmund, O. (2003). *Topology Optimization: Theory, Methods and Applications.* Springer.
- Bodner, S. R. (1958). On the conservativeness of various distributed force systems. *J. Aeronaut. Sci.* 25, 132–133.
- Bourdin, B. (2001). Filters in topology optimization. *Int. J. Numer. Methods Eng.* 50, 2143–2158.
- Bruggi, M. (2008). On an alternative approach to stress constraints relaxation in topology optimization. *Struct. Multidisc. Optim.* 36, 125–141.
- Bruns, T. E., Tortorelli, D. A. (2001). Topology optimization of non-linear elastic structures and compliant mechanisms. *Comput. Methods Appl. Mech. Eng.* 190, 3443–3459.
- Cheng, G. D., Guo, X. (1997). ε-relaxed approach in structural topology optimization. *Structural Optimization* 13, 258–266.
- Dowell, M., Jarratt, P. (1971). A modified regula falsi method for computing the root of an equation. *BIT Numerical Mathematics* 11, 168–174.
- Dunavant, D. A. (1985). High degree efficient symmetrical Gaussian quadrature rules for the triangle. *Int. J. Numer. Methods Eng.* 21, 1129–1148.
- Duysinx, P., Sigmund, O. (1998). New developments in handling stress constraints in optimal material distribution. *7th AIAA/USAF/NASA/ISSMO Symposium on Multidisciplinary Analysis and Optimization.*
- Gao, T., Zhang, W. (2010). Topology optimization involving thermo-elastic stress loads. *Struct. Multidisc. Optim.* 42, 725–738.
- Higham, N. J., Pranesh, S. (2021). Exploiting lower precision arithmetic in solving symmetric positive definite linear systems and least squares problems. *SIAM J. Sci. Comput.* 43, A258–A277.
- Hill, R. (1948). A theory of the yielding and plastic flow of anisotropic metals. *Proc. R. Soc. Lond. A* 193, 281–297.
- Hinton, E., Rock, T., Zienkiewicz, O. C. (1976). A note on mass lumping and related processes in the finite element method. *Earthquake Eng. Struct. Dyn.* 4, 245–249.
- Hu, Y., Schneider, T., Wang, B., Zorin, D., Panozzo, D. (2020). Fast tetrahedral meshing in the wild. *ACM Trans. Graph.* 39(4), 117.
- ISO 3506-1:2020. Fasteners: mechanical properties of corrosion-resistant stainless steel fasteners. Part 1: Bolts, screws and studs.
- ISO 898-1:2013. Mechanical properties of fasteners made of carbon steel and alloy steel. Part 1: Bolts, screws and studs with specified property classes.
- Ju, T., Losasso, F., Schaefer, S., Warren, J. (2002). Dual contouring of Hermite data. *ACM Trans. Graph.* 21, 339–346.
- Kujawa, M. (2025). Sliding elements made from biodegradable plastic: friction and wear of poly(lactic acid) compared to polyamide 6. *Materials Science-Poland* 43(4), 1–16.
- *Lubricants* 7(2), 17 (2019). Static and dynamic friction of pure and friction-modified PA6 polymers in contact with steel surfaces: influence of surface roughness and environmental conditions.
- Lanczos, C. (1950). An iteration method for the solution of the eigenvalue problem of linear differential and integral operators. *J. Res. Natl. Bur. Stand.* 45, 255–282.
- Langelaar, M. (2016). Topology optimization of 3D self-supporting structures for additive manufacturing. *Additive Manufacturing* 12, 60–70.
- Langelaar, M. (2017). An additive manufacturing filter for topology optimization of print-ready designs. *Struct. Multidisc. Optim.* 55, 871–883.
- Le, C., Norato, J., Bruns, T., Ha, C., Tortorelli, D. (2010). Stress-based topology optimization for continua. *Struct. Multidisc. Optim.* 41, 605–620.
- Lewiner, T., Lopes, H., Vieira, A. W., Tavares, G. (2003). Efficient implementation of marching cubes' cases with topological guarantees. *J. Graphics Tools* 8, 1–15.
- Liu, K., Tovar, A. (2014). An efficient 3D topology optimization code written in Matlab. *Struct. Multidisc. Optim.* 50, 1175–1196.
- Lorensen, W. E., Cline, H. E. (1987). Marching cubes: a high resolution 3D surface construction algorithm. *Computer Graphics (SIGGRAPH '87)* 21, 163–169.
- Maurer, C. R., Qi, R., Raghavan, V. (2003). A linear time algorithm for computing exact Euclidean distance transforms of binary images in arbitrary dimensions. *IEEE Trans. Pattern Anal. Mach. Intell.* 25, 265–270.
- MSC Software. *MSC Nastran Quick Reference Guide*, bulk data entry RBE3 (interpolation constraint element).
- NAFEMS (1990). *The Standard NAFEMS Benchmarks*, rev. 3 (TNSB). NAFEMS, Glasgow. Tests LE1 (elliptic membrane) and LE10 (thick plate under pressure).
- Osher, S., Fedkiw, R. (2003). *Level Set Methods and Dynamic Implicit Surfaces.* Springer, New York.
- París, J., Navarrina, F., Colominas, I., Casteleiro, M. (2010). Block aggregation of stress constraints in topology optimization of structures. *Adv. Eng. Softw.* 41, 433–441.
- Parvizian, J., Düster, A., Rank, E. (2007). Finite cell method: h- and p-extension for embedded domain problems in solid mechanics. *Comput. Mech.* 41, 121–133.
- Rodrigues, H., Fernandes, P. (1995). A material based model for topology optimization of thermoelastic structures. *Int. J. Numer. Methods Eng.* 38, 1951–1965.
- Rossignac, J. R., Requicha, A. A. G. (1986). Offsetting operations in solid modelling. *Comput. Aided Geom. Des.* 3, 129–148.
- Saad, Y., Schultz, M. H. (1986). GMRES: a generalized minimal residual algorithm for solving nonsymmetric linear systems. *SIAM J. Sci. Stat. Comput.* 7, 856–869.
- Schaefer, S., Ju, T., Warren, J. (2007). Manifold dual contouring. *IEEE Trans. Vis. Comput. Graph.* 13, 610–619.
- Schillinger, D., Ruess, M. (2015). The finite cell method: a review in the context of higher-order structural analysis of CAD and image-based geometric models. *Arch. Comput. Methods Eng.* 22, 391–455.
- Schoen, A. H. (1970). Infinite periodic minimal surfaces without self-intersections. *NASA TN D-5541*.
- Serra, J. (1982). *Image Analysis and Mathematical Morphology.* Academic Press, London.
- Sethian, J. A. (1999). *Level Set Methods and Fast Marching Methods*, 2nd ed. Cambridge University Press.
- Sigmund, O. (2007). Morphology-based black and white filters for topology optimization. *Struct. Multidisc. Optim.* 33, 401–424.
- Sigmund, O., Maute, K. (2013). Topology optimization approaches: a comparative review. *Struct. Multidisc. Optim.* 48, 1031–1055.
- Svanberg, K. (1987). The method of moving asymptotes: a new method for structural optimization. *Int. J. Numer. Methods Eng.* 24, 359–373.
- Svanberg, K. (2007). MMA and GCMMA: two methods for nonlinear optimization. Technical note, KTH Stockholm.
- Timoshenko, S. P., Gere, J. M. (1961). *Theory of Elastic Stability*, 2nd ed. McGraw-Hill, New York.
- Tome, A. (2000). *Vorspannkraftrelaxation von Kunststoff-Direktverschraubungen.* Dissertation, Lehrstuhl für Kunststofftechnik, Universität Erlangen-Nürnberg.
- Tsai, S. W., Hahn, H. T. (1980). *Introduction to Composite Materials.* Technomic, Westport.
- Tsai, S. W., Wu, E. M. (1971). A general theory of strength for anisotropic materials. *J. Compos. Mater.* 5, 58–80.
- Unser, M. (1999). Splines: a perfect fit for signal and image processing. *IEEE Signal Process. Mag.* 16(6), 22–38.
- van Dijk, N. P., Maute, K., Langelaar, M., van Keulen, F. (2013). Level-set methods for structural topology optimization: a review. *Struct. Multidisc. Optim.* 48, 437–472.
- VDI 2230 Part 1 (2015). Systematic calculation of highly stressed bolted joints: joints with one cylindrical bolt. Verein Deutscher Ingenieure, Düsseldorf.
- Wang, F., Lazarov, B. S., Sigmund, O. (2011). On projection methods, convergence and robust formulations in topology optimization. *Struct. Multidisc. Optim.* 43, 767–784.
- Wilson, E. L., Taylor, R. L., Doherty, W. P., Ghaboussi, J. (1973). Incompatible displacement models. In *Numerical and Computer Methods in Structural Mechanics*, Academic Press, New York, 43–57.
- Wriggers, P. (2006). *Computational Contact Mechanics*, 2nd ed. Springer.
- Yuille, A. L., Rangarajan, A. (2003). The concave-convex procedure. *Neural Comput.* 15, 915–936.
- Zienkiewicz, O. C., Taylor, R. L., Zhu, J. Z. (2013). *The Finite Element Method: Its Basis and Fundamentals*, 7th ed. Butterworth-Heinemann, Oxford.
- Quílez, I. Smooth minimum (polynomial). iquilezles.org, *articles/smin*.
