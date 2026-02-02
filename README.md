This repository contains the code used for the asymptotic-preserving and energy stability simulations described in:

> Megala Anandan and M\'{a}ria Luk\'{a}\v{c}ov\'{a}-Medvid'ov\'{a}, Provably fully discrete energy-stable and asymptotic-preserving scheme for barotropic Euler equations, https://arxiv.org/abs/2511.19679, 2025. 

The code is structured for readability, reproducibility, and easy extension.

---

## Repository Structure

- `parameters.py` – numerical and model parameters
- `test_problems.py` – problem definitions and initial conditions
- `solvers.py` – numerical solvers
- `run.py` – main entry point to run simulations

---

## Requirements

- Python 3.9+
- NumPy
- Matplotlib (optional, for plotting results)

---

## Running Simulations

```bash
python run.py
```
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
