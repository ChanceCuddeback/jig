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


class LoadPathError(ModelError):
    """A load reaches no support through the part: a piece of it carries a
    load and touches no support, so the body-fitted model cannot hold it.
    ``generate`` reports this as a failed check rather than raising."""


class SolverError(JigError, np.linalg.LinAlgError):
    """The analysis failed on a model that passed jig's checks: the stiffness
    matrix is not positive definite, or a response an optimizer reads came
    out as NaN or infinite."""
