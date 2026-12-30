# Experimental STM comparison

Run `experimental_validation.ipynb` using the same PyAtoms 2.1.4 environment as the other benchmarks. Start Jupyter in this folder. The notebook saves its numerical results in `results/`.

The data for each comparison are in their own folder under `data/`:

- `experimental.gwy` contains the raw and processed images for the selected scan direction
- `simulation_params.txt` contains the exported simulation settings
- `reference_profiles.csv` contains the original line coordinates, widths and measured signals from both images

The GWY files retain the original image arrays, channel titles, units and scan dimensions. Unused channels and acquisition metadata unrelated to the benchmark were removed. The raw images have already been cropped and oriented where needed, as described in the notebook. The processed channels are only used to check the preprocessing, not as inputs to the regenerated profiles.

The three experimental comparisons include a graphite moiré lattice, a 3 x 3 CDW in NbSe2, and a strain-induced 2 x 2 CDW in NbSe2.

The comparison uses the original selected simulation parameters and line cuts. It checks reproducibility of the fitted image comparisons rather than out-of-sample predictive accuracy.
