# PyAtoms benchmarks

Notebooks used for the moiré wavelength validation and computational performance benchmarks in the manuscript.

## Setup

Use PyAtoms 2.1.4 in the same Python environment as Jupyter. For the released package:

```bash
python -m pip install pyatoms-spm==2.1.4 pandas matplotlib jupyter
```

If working with the 2.1.4 source before the package is released, install from the repository root instead:

```bash
python -m pip install . pandas matplotlib jupyter
```

Use a regular install rather than an editable install for the moiré benchmark. Open each notebook from its own folder and select the kernel associated with that environment.

## Moiré wavelength validation

Run `moire/moire_validation.ipynb`. The notebook checks the calculator against analytical predictions, generates bilayer simulations, measures the moiré wavelength from the FFT and saves the numerical results in `moire/results/`.

## Computational performance

Run `performance/performance_benchmark.ipynb` to time PyAtoms on your machine. The individual timings, summary and environment information go into a timestamped folder under `performance/results/`.

The original Windows benchmark used PyAtoms 2.1.3 and is kept separate from new runs with 2.1.4. The archived summary was recovered from the displayed notebook output, rounded to six decimal places in seconds. The individual timing measurements are not included in the original archive. See `original_performance_environment.json` for the original environment and commit.
