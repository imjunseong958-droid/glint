import GlintProofs.Algebra
import GlintProofs.Woodbury
import GlintProofs.StrangFixEwa
import GlintProofs.RadiometryFlow

/-!
# GlintProofs

Root module importing all machine-checked GLINT 0003 mathematical theorems:
- `GlintProofs.Algebra`: ordered-field, finite-dimensional linear-algebra, and `ExpOrderedField` foundation.
- `GlintProofs.Woodbury`: Dual Woodbury inverse & SPD, Perturb-and-MAP covariance identity, Gauss-Newton retraction, and Symmetry-Adaptive Mirror-DCT / Zero-Pad spectral preconditioner SPD (`glint/woodbury.py`, `glint/projector.py`).
- `GlintProofs.StrangFixEwa`: 1D/2D Strang-Fix parity-balanced EWA, exact Nyquist zeros, unit passband, exact gather/scatter adjointness, and 2D Haar Parseval identity (`glint/projector.py`, `glint/flow.py`).
- `GlintProofs.RadiometryFlow`: signed log-radiance bijection, Fisher exposure invariance, surface-light log-change identity, Itakura-Saito Bregman mean optimality, step-0 homotopy, `projects_once` linearity, and exact 2D `trust_in` box-QP optimality (`glint/projector.py`, `glint/model.py`, `glint/flow.py`, `glint/train.py`).
-/
