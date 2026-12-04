---
name: theory-manual
description: Maintain docs/theory.md, formwork's theory manual, and write any mathematics for the project (derivations, sensitivities, new models, notes in docstrings or PRs) in its unified notation. Use when the math in the code changes, when a new model, response or optimizer is added, or when explaining or deriving formwork's math.
---

# The theory manual

`docs/theory.md` states every model behind `optimize` and `generate` in one
notation. It must describe the code as it is: change it in the same commit
as the math.

## Notation rules

* Use §1's symbol table. Before introducing a symbol, check it is free;
  add every new one to §1 *and* to the symbol-to-code map in §14.
* Follow the literature's convention where one exists, and cite it:
  three-field densities ρ → ρ̃ → ρ̄ (Wang, Lazarov & Sigmund 2011); modified
  SIMP with `E_min` and `p`; qp relaxation `q`, P-norm `P`, normalization
  `c` (Le et al. 2010); MMA as Svanberg 2007; finite cell method
  (Parvizian, Düster & Rank 2007). Where the code departs from a
  convention, say so explicitly.
* Bold for vectors/matrices over DOFs or elements, subscript `e` for
  element quantities, `k` for sub-cells, `i` for constraints.
* Voigt order [xx, yy, zz, yz, xz, xy], engineering shear.

## Form

* Number displayed equations `\tag{section.n}` and refer to them by number.
* State assumptions and the regime of validity next to each model.
* Every sensitivity derived, not just stated: field partials (§7) plus
  which chain (§5.5 shapes, §6.2 / §9.4 densities) completes it.
* Mark approximations: "exact", "consistent", or "approximate because …"
  (e.g. the stress normalization `c` is not differentiated).
* New methods get a reference in §15 (authors, year, title, venue).
* Results that verify a model go in §13.1 with grid and error; known gaps
  in §13.2; open research questions in §13.3 as numbered problems (P1, P2…).

## Editing LaTeX safely

* Edit `docs/theory.md` with the Write or Edit tools only. **Never pass
  LaTeX through Python string literals or shell heredocs**: `\b`, `\r`, `\t`
  become control characters (it has happened: `\boldsymbol`, `\rho` and
  `\theta` were corrupted). If a script must build LaTeX, use `chr(92)` for
  the backslash.
* After editing, check for control characters:
  `grep -cP "[\x00-\x08\x0b\x0c\x0e-\x1f]" docs/theory.md` must print 0.
* GitHub renders `$…$` and `$$…$$` (MathJax). Keep display math in `$$`
  blocks on their own lines with blank lines around them; `\tag`,
  `aligned`, `cases`, `\operatorname` work.

## Checking the math against the code

Before writing that the code does X, read the code that does it and cite
the function in §14. When the code and the manual disagree, find out which
is wrong; do not silently change either. Verify derived identities
numerically where cheap (e.g. `sum(K_sub) == ke`, a finite-difference check
of a new sensitivity).
