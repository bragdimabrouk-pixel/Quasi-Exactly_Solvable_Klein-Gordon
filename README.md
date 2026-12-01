# Numerical Verification Code

This repository provides the Python verification script accompanying the manuscript:

**Algebraic Rigidity, Self-Adjoint Realizations, and Exact Bound-State Spectra of a Quasi-Exactly Solvable Klein–Gordon Equation in Composite Defect Geometry**

**Author:** Mabrouk Bragdi

## Requirements
- Python 3.8+
- NumPy
- SciPy

## Usage

Run the numerical verification:

```bash
python verify_kg_qes.py
```

To compare numerical results with the manuscript tables, provide the `.tex` file:

```bash
python verify_kg_qes.py manuscript.tex
```

The script checks the polar Bethe roots, relativistic spectrum, non-relativistic limit, angular and radial equations, Klein–Gordon charge, and Heine–Stieltjes relations.

The numerical tests support the analytical results but do not replace the mathematical proofs.
