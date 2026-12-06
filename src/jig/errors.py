"""jig's exceptions.

Everything jig raises because of what it was given (a model, an option, a
file) is a ``JigError``, so a caller can tell "fix your input" from "jig
has a bug" without matching messages: ``jig-run`` prints a ``JigError`` as
one line and lets anything else show its traceback.  Each class also
derives from the built-in exception it refines, so ``except ValueError``
keeps working.
"""

from __future__ import annotations

import numpy as np


class JigError(Exception):
    """Base of jig's exceptions about its input."""


class ModelError(JigError, ValueError):
    """The model or an option is invalid: a negative modulus, an unknown
    backend, supports that leave the part free to move, a region that
    selects no grid nodes.  The message says what to change."""


class SolverError(JigError, np.linalg.LinAlgError):
    """The linear solver failed on a model that passed jig's checks: the
    stiffness matrix is not positive definite."""
