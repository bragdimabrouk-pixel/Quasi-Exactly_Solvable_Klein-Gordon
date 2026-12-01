# Numerical Verification Code

This repository provides the Python verification script accompanying the manuscript:

**Quasi-Exactly Solvable Klein-Gordon Family with Energy-Dependent Couplings in a Cosmic-String and Global-Monopole Background**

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

The script automatically detects the newest `.tex` file in the working directory or script directory, if available.

To explicitly compare numerical results with the manuscript tables, provide the `.tex` file:

```bash
python verify_kg_qes.py manuscript.tex
```

The script checks polar Bethe roots, the relativistic spectrum, the non-relativistic limit, angular and radial equations, Klein-Gordon charge positivity, and Heine-Stieltjes relations.

The numerical tests support the analytical results but do not replace the mathematical proofs.
