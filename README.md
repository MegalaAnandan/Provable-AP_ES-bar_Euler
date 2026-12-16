This repository contains the code used for the asymptotic-preserving and energy stability simulations described in:

> Megala Anandan and M\'{a}ria Luk\'{a}\v{c}ov\'{a}-Medvid'ov\'{a}, Provably fully discrete energy-stable and asymptotic-preserving scheme for barotropic Euler equations, https://arxiv.org/abs/2511.19679, 2025. 

The code is structured for readability, reproducibility, and easy extension.

---

## Repository Structure

- `parameters.py` – numerical and model parameters
- `test_problems.py` – problem definitions and initial conditions
- `solvers.py` – numerical solvers
- `run.py` – main entry point to run simulations
- `barotropic_euler_1D.jl` – Julia: nonlinear scheme in 1D (energy and EOC studies)
- `barotropic_euler_2D.jl` – Julia: 2D cylindrical explosion

---

## Requirements

- Python 3.9+
- NumPy
- Matplotlib (optional, for plotting results)
- Julia 1.9+ with CSV, DataFrames, HDF5, Plots and LaTeXStrings (only for the Julia code)

---

## Running Simulations

```bash
python run.py
```
---

## Julia implementation

The Julia code was used for the revised version of the paper. In addition to the linearised scheme, it implements the **nonlinear scheme**, where the implicit density equation with the full pressure $p(\rho)=\kappa\rho^\gamma$ is solved by Newton's method.

```bash
julia barotropic_euler_1D.jl
julia barotropic_euler_2D.jl
```

`barotropic_euler_1D.jl` runs the standard periodic problem, colliding acoustic waves and the Riemann problem (energy runs and EOC studies), saving CSV files to `results_nonlinear/`. `barotropic_euler_2D.jl` runs the cylindrical explosion and saves energy data, HDF5 snapshots and figures.

---

## Citation

If you use this code in your research, please cite:

>Megala Anandan and M\'{a}ria Luk\'{a}\v{c}ov\'{a}-Medvid'ov\'{a}, Provably fully discrete energy-stable and asymptotic-preserving scheme for barotropic Euler equations, https://arxiv.org/abs/2511.19679, 2025. 

```bash
@misc{anandan2025provablyfullydiscreteenergystable,
      title={Provably fully discrete energy-stable and asymptotic-preserving scheme for barotropic Euler equations}, 
      author={Megala Anandan and Mária Lukáčová-Medvid'ová},
      year={2025},
      eprint={2511.19679},
      archivePrefix={arXiv},
      primaryClass={math.NA},
      url={https://arxiv.org/abs/2511.19679}, 
}
```
