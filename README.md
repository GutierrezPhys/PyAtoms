# PyAtoms


Simulates scanning probe microscopy (SPM) images. Please [cite our paper](#citation) if you use PyAtoms in your research.

(Formerly named: SPM Simulator, Atom Simulator)

## Features

- Single-, bi- and trilayer simulations of triangular/hexagonal (including honeycomb), square, and one-dimensional stripe structures
- Local and global homogeneous strain, relative lattice rotation, and simulated STM scan drift
- Forward and inverse moiré calculations
- Gaussian low-pass filtering and selective 2D FFT filtering
- Import, processing, and side-by-side comparison of experimental STM data (Nanonis, Gwyddion, Anfatec, and ASCII image matrices)
- Interactive line profiles with adjustable averaging width and CSV export
- SPM image and spectroscopy map time estimators, simulation image export, and settings import


![image](https://github.com/user-attachments/assets/a84ece07-8a82-46be-b27d-05cc498e37b8)

## Citation

Our prepint describing PyAtoms is available on [arXiv](https://arxiv.org/abs/2412.18332). The corresponding BibTeX entry is provded below.

```bibtex
@misc{prado_pyatoms,
  title = {{PyAtoms}: An interactive tool for simulating atomic scanning tunneling microscopy images of {2D} materials, moiré systems and superlattices},
  author = {Prado, Asari G. and González, Jacob and Mandigo-Stoba, Morgaine I. and Wey, Kuan-Yu and Nekarae, Setayesh and Enriquez-Ibarra, Abraham and Bañuelos, Sarah and Nguyen, Andrew and Gutiérrez, Christopher},
  eprint = {2412.18332},
  archivePrefix = {arXiv},
  primaryClass = {cond-mat.mes-hall},
  doi = {10.48550/arXiv.2412.18332},
  url = {https://arxiv.org/abs/2412.18332}
}
```


## Dependencies:
- Python 3.10 or newer
- NumPy
- Matplotlib
- SciPy
- QtPy
- PyQt5 or PyQt6
- xarray
- xarray-nanonis
- gwyfile

PyAtoms is compatible with both PyQt5 and PyQt6 through QtPy. PyQt6 is installed by default when PyAtoms is installed using pip.

## Installation instructions - macOS and Windows

### Install with pip

PyAtoms can be installed using pip:

```bash
pip install pyatoms-spm
```

To update an existing pip installation:

```bash
pip install --upgrade pyatoms-spm
```

After installation, launch PyAtoms by typing:

```bash
pyatoms
```

### Standalone Windows installer

For 64-bit Windows systems, download `PyAtoms-Setup-2.1.4.exe` from the [GitHub releases page](https://github.com/GutierrezPhys/PyAtoms/releases).

Run the installer and launch PyAtoms from the Start menu or desktop shortcut. A separate Python installation is not required.

### Run from source

PyAtoms can also be run directly from the source code.

1. Click the green **Code** button at the top of this GitHub page and select **Download ZIP**.

2. Extract the downloaded ZIP file.

3. Open a terminal or command line:
    - **Windows:** open Command Prompt, PowerShell, or the Anaconda Prompt.
    - **macOS:** open the Terminal application.

4. In the terminal, navigate to the extracted PyAtoms folder.

    If the ZIP was extracted into your Downloads folder, you can usually use:

    **Windows Command Prompt:**
    
    ```bash
    cd %USERPROFILE%\Downloads\PyAtoms-main
    ```

    **Windows PowerShell:**

    ```powershell
    cd "$HOME\Downloads\PyAtoms-main"
    ```

    **macOS:**
    
    ```bash
    cd ~/Downloads/PyAtoms-main
    ```

    If you extracted the folder somewhere else, replace the path above with the location of your extracted PyAtoms folder.

5. Install the required Python packages.

    For PyQt6:

    ```bash
    python -m pip install numpy scipy matplotlib QtPy PyQt6 xarray xarray-nanonis gwyfile
    ```

    Or, if you use PyQt5:

    ```bash
    python -m pip install numpy scipy matplotlib QtPy PyQt5 xarray xarray-nanonis gwyfile
    ```

6. From inside the extracted PyAtoms folder, start PyAtoms with:

    ```bash
    python -m pyatoms.PyAtoms_GUI
    ```

## Known issues and compatibility

- PyQt5 and PyQt6 are supported through QtPy (since 02-Sep-2026). PyQt6 is installed by default when installing PyAtoms through pip.
- The standalone macOS installer has not yet been updated for v2.1.4. Use the pip or source installation instructions above.

### For Windows users:
- Make sure python is installed and that its path is set in your environment
- To check if it is, open the command line and type
    ```
    python -V
    ```
- Alternatively, if you installed python, NumPy, SciPy, etc. through Anaconda for Windows, you can run the above code through the Anaconda prompt.

For any other issues or crash reports, suggestions, contact gutierrez@physics.ucla.edu

## How to use

![PyAtoms v2.1.3 GUI](https://github.com/user-attachments/assets/08da5418-e99f-4ae0-8223-04b6752f2472)


Note that many simulation parameter fields accept typical mathematical operations in Python and NumPy such as `+` `-` `*` `/` `sqrt` and `log`, and NumPy functions `func` can be called via `np.func()`. Only enter trusted expressions. The screenshots below may show earlier versions of the interface.

1. **Number of lattices** (moiré, CDW, superlattice) and **Moiré model** (Simple, Log)
    - Choose to simulate a 1, 2 or 3 layer lattice
       - Lattice 1 parameters change the single/first layer.
       - Lattice 2 only works if bilayer/trilayer are selected. These change the second lattice.
       - Lattice 3 only works if trilayer is selected. These change the third lattice.
   - Choose the model to simulate the moiré/CDW/superlattice
       - `Simple`: This minimal toy model approximates the moiré image, $T_M$, as the weighted sum between the sum of the individual lattices, $\sum_l Z_l$, and the product of the lattices, $\prod_l Z_l$ and is given by $T_M \propto (1-\eta)\sum_l Z_l + \eta\prod_L Z_l$. This toy model provides a good match to experimental STM images and offers a wide image contrast. The Fourier transform contains the fundamental atomic Bragg peaks, and additional Fourier components arising from the product of the indiviudal lattices, including the moiré peaks. The image is normalized such that $0\leq T_M \leq 1$.
           - `eta`, $\eta$ : A phenomenological parameter we use to weigh the relative strength of the sum of lattices, $\sum_l Z_l$, to the product of lattices, $\prod_L Z_l$. $\eta$ is a real number between 0 and 1: The moiré/superlattice image for $\eta=0$ purely the sum and $\eta=1$ is purely the product.
       - `Log`: This model, described by Joucken *et al* (<a href="https://doi.org/10.1016/j.carbon.2014.11.030" target="_blank" rel="noopener noreferrer"> *Carbon* **83**, 48 (2015). </a>) is rooted in the constant-current tunneling process and takes into account the distance of the multilayers to the STM tip. The moiré/superlattice image, $T_M^L$, is approximated as $T_M^L \propto \ln|Z_1 + Z_2 e^{-\xi}|$ (bilayer) or $T_M^L \propto \ln|Z_1 + Z_2 e^{-\xi} + Z_3 e^{-2\xi}|$ (trilayer). This model provides a good match to both experimental STM images and their Fourier transforms, at the cost of limited image contrast.
           - `xi`, $\xi$ : The ratio of the inter-layer distance, $d$, and out-of-plane wavefunction decay length, $\lambda$: $\xi = d/\lambda$. $\xi$ is a real number between 0 and 10: For $\xi=0$, the intensity of the lattices is maximized; for $\xi$ = 10, only the top lattice, $Z_1$, is imaged.            

2. Image parameters
    - `Real resolution`: Spacing between neighboring simulated sample points, defined as $\Delta r = L/(N_{pix}-1)$, in units of nm/pix.
    - `K-space resolution`: Spacing between neighboring FFT bins, defined as $\Delta k = 2\pi/(N_{pix}\Delta r)$, in units of nm⁻¹/pix. PyAtoms uses angular wavevectors, i.e. $k = 2\pi f$.
    - The simulated sample centers span a distance $L$. The plotted real-space and FFT pixel boundaries extend half a sampling interval beyond the outermost centers, so the positions of displayed pixels match the sampling grids.
    - `Pixels`: number of pixels. Must be an integer or a mathematical expression of integers.
    - `Image length, L`: Distance between the first and last sample centers in nanometers. Enter a positive real number or a mathematical expression of real numbers.
    - `Scan angle, θ`: Rotation (counter-clockwise) of the atomic lattice. Must be a real number or a mathematical expression of real numbers.
    - `Image offset`: Location of center of image. Must be a pair of real numbers, or a mathematical expression of real numbers, separated by a comma, e.g. -1.2,4.5.
    - Drift tab:
        - Check `Show raw drifted image` to simulate the acquisition of an STM image as the sample drifts relative to the tip.
        - Enter the sample drift velocity as `vx, vy` in nm/s (e.g. `0.01, -0.02`).
        - Choose a horizontal or vertical fast-scan direction. The scan speed is set by `Tip speed` in the SPM image time estimator.
        - The simulation uses constant drift velocity and the acquisition time of each pixel, including the return time of each scan line. Disable drift or set the velocity to `0, 0` to recover the undrifted image.

3. Colormap
    -  `Real space image`: colormap of the real space simulated atomic lattice.
    -  `FFT`: colormap of the 2D fast Fourier transform.
    
4. Filtering
    - Low pass tab:
        - Check `Filter` to apply a Gaussian low-pass filter. `Gaussian width, σ` is the standard deviation of the Gaussian in simulation pixels.
        - The real-space width is $\sigma_r = \sigma \Delta r$ (nm) and the corresponding angular reciprocal-space width is $\sigma_k = 1/\sigma_r$ (nm⁻¹). The half-width at half-maximum of the real-space Gaussian is shown as a white circle on the simulated image when filtering is active.
    - 2D FFT filter tab:
        - Click `Select regions` and draw an elliptical region around the Fourier components of interest. The corresponding conjugate region is included so that the reconstructed real-space signal is real.
        - Use `Snap to origin` for a region centered at zero wavevector, or `Precise dimensions` to enter the full width and height in nm⁻¹ and the angle in degrees.
        - Choose `Original` to display the unfiltered image, `Filtered` to reconstruct the selected Fourier components, or `Difference` to subtract the reconstruction from the original image.
        - Use `Undo` or `Clear` to remove selections.
    - When experimental data are loaded, use `Apply to` to select Simulation, Experimental, or Both. The filter is then defined in the same physical units for the selected images, even when their pixel spacings differ.
    - Filtering changes the spatial frequency content of an image. Compare with the original image before interpreting any reconstructed features.

    ![Selective FFT filtering of a twisted bilayer](https://github.com/user-attachments/assets/16f2db9a-2801-4efa-bcd6-a3c41ddf0be3)

    *Example of isolating the moiré modulation of a twisted bilayer by selecting the low-wavevector Fourier components while excluding the atomic Bragg peaks.*

5. Save files
    - Click to save the files to a specific directory.
      - Clicking will open the file explorer.
      - Navigate to the directory you want to save the files in
      - Input a `filename` to save as
    - It will save a folder called `filename` with 4 files:
      - .png images of the real space and FFT, .txt file of the real space image, .txt file of the parameter values
      - `filename.png`, `filename_FFT.png`, `filename.txt`, `filename_params.txt`
      - To reload simulation parameters, click `Import settings` and select the saved `filename_params.txt`. This is not a full session save: FFT selections, line profiles, and imported experimental data are not included in the parameter file.
      - Example of folder with saved files: 
  
        <img width="700" alt="Screen Shot 2022-08-04 at 1 30 29 PM" src="https://user-images.githubusercontent.com/62832051/182946811-ba2a1e4d-04d7-4658-b013-38dac1c8ef42.png">
      - Example of params .txt file: 
  
        <img width="446" alt="Screen Shot 2022-08-03 at 3 40 46 PM" src="https://user-images.githubusercontent.com/62832051/182724722-b820f3b3-a2e2-413c-8c9d-cb03da7b78ce.png">

      
6. SPM image time estimator (Topography tab)
    - `Tip speed`: Velocity of the tip, $v_t$ across 1 line in nanometers/second. The total image time is calculated by considering the total pixels, scanning left/right and in a single slow-scan direction (upwards, for example). This time is estimated via $T_{im} = (2 * N_{pix} * L) / v_t$, where $N_{pix}$ is the number of pixels in the image, $L$ is the length of the image in nanometers, and the factor 2 takes into account the left/right fast-scan direction.
    - Enable `Calculate` before entering a new tip speed and pressing `Go`.
    
7. Spectroscopy map time estimator (Spectroscopy map tab)
    - `Time per spectra`: Total time in seconds (including overhead) to record a single spectrum, $T_{spec}$ i.e. one dI/dV(V) sweep. We assume that spectra are recorded in one direction along both the fast- and slow-scan direction. The time is estimated via $T_{map} = N_{pix}^2 * T_{spec} + (2 * N_{pix} * L) / v_t$.
    - Enable `Calculate`before updating the time per spectrum.

8. Lattices
    - Parameters tab
       - `symmetry`: Choose to simulate a triangular/hexagonal lattice, a square lattice, or a one-dimensional stripe modulation.
       - `Lattice constant`: periodicity/spacing between atoms in nanometers. For `Stripes`, this is the wavelength of the modulation in nanometers. Stripes can be combined with other lattices to model one-dimensional periodic structures, e.g. stripe-like charge density waves.
       - `Twist angle`: twists the second lattice with respect to the first lattice (in Lattice 2 params) // twists the third lattice with respect to the second lattice (in Lattice 3 params)

    - Sublattices tab -- only affects hexagonal (triangular/honeycomb) lattices
       - Lattice site at the image `origin`: choose whether the `origin` should be a hollow site, an A-site atom or a B-site atom
          - To test this, set `L = 1` and click the different options for the origin
          <img width="400" alt="Screen Shot 2022-10-03 at 4 26 18 PM" src="https://user-images.githubusercontent.com/62832051/193703355-855b46de-f020-428f-af81-0ae4fee0bf57.png">

          
      - Weight of sublattices:
          - `alpha1`, $\alpha_1$ : weight of A sublattice
          - `beta1`, $\beta_1$: weight of B sublattice 
      - For a triangular lattice: `alpha = 1`, `beta = 0`
      
        ![triangular](https://user-images.githubusercontent.com/62832051/183219252-90edd400-bd36-46c0-9e39-e5d0c4b0e4c0.png)

      - For a honeycomb lattice: `alpha = 1`, `beta = 1`
      
        ![honeycomb](https://user-images.githubusercontent.com/62832051/183219271-329a51b9-b0b9-4e44-a7b2-04bf34960c7c.png)
     
    - Strain tab
        - Apply a homogeneous 2D strain tensor to each lattice independently. Enter the normal and shear components in percent (e.g. enter `3` for 3% strain).
        - `Local lattice axes`: Apply strain in the local frame of the lattice, then rotate the strained lattice according to the scan or twist angle. The strain axes rotate with the lattice.
        - `Global image axes`: Rotate the unstrained lattice first, then apply strain along the fixed image x/y axes.
        - Reciprocal lattice vectors are transformed using the inverse of the deformation matrix, rather than its linearized approximation. See https://doi.org/10.1103/PhysRevB.80.045401.

9. Moiré calculator
    - Forward calculation: Displays the predicted moiré wavelength based on lattice constants and relative twist angle. For trilayers, the calculator displays the pairwise results for layers 1–2, 2–3, and 1–3.
    - For lattices of the same symmetry, the corresponding first-shell reciprocal lattice vectors give the scalar moiré wavelength $\lambda = a_1a_2/\sqrt{a_1^2+a_2^2-2a_1a_2\cos\theta}$. The calculation is based on lattice constants and relative angles, not the strain tensors or simulated drift.
    - For mixed lattice types, the forward calculator instead lists up to three of the longest first-shell difference-wavevector components, including their wavelengths and fringe directions. Multiple periodicities may be present.
    - Inverse calculation: Select the layer pair, enter three of the four parameters (two lattice constants, relative twist angle, and moiré wavelength), leave one blank, and click `Calculate missing value`. The scalar inverse calculation is intended for lattices of the same symmetry. Click `Apply result` to transfer an unambiguous result to the simulation; the inverse twist angle specifies a magnitude.

10. Experimental STM data
    - Click `Import STM file`, or drag and drop a supported file onto the PyAtoms window.
    - Supported formats include Nanonis `.sxm` files, Gwyddion `.gwy` files, Anfatec `.txt` parameter files with associated `.int` image files, and ASCII image matrices (`.txt` and `.csv`).
    - When importing Anfatec data, keep the parameter file and its associated image files in the same directory and select the parameter file.
    - For ASCII image matrices, PyAtoms reads the physical calibration from the header when available. Otherwise, enter the physical scan width and height, signal units, and row orientation in the calibration dialog before importing the image.
    - Select the channel and scan direction from the available data. The experimental real-space image and FFT are shown alongside the simulation.
    - `Leveling`: None, Mean, or Plane. `Line flattening`: None, Mean, Median, or Linear. These operations process the experimental image for comparison; the source file is not changed.
    - `FFT window`: Choose None or Hann to control edge-related spectral leakage in the comparison FFT display. `FFT scale`: Linear or Log to change the displayed Fourier magnitude scaling. These comparison FFT settings do not replace the underlying real-space data used for selective FFT reconstruction.
    - Images are displayed in nanometers and FFTs in angular reciprocal-space units (nm⁻¹), using the experimental pixel coordinates when calculating the latter. Compare measured periodicities and orientations with the simulation. This is a manual comparison, not an automatic spatial registration or quantitative fit.

    ![experimental and simulated STM images](https://github.com/user-attachments/assets/8982701b-44ce-4ba9-8d81-a0946058fde0)

    *Comparison of an experimental STM topograph of strained NbSe₂ exhibiting a 2×2 charge density wave (CDW) with a PyAtoms simulation.*

11. Line profile
    - Click `Select line` and draw a line on the real-space image. More than one profile can be created.
    - Drag an endpoint to resize the profile, or drag the line to move the entire profile.
    - Double-click a coordinate or width cell in the table to enter a numerical value directly. The endpoints `x₁, y₁, x₂, y₂` are in nanometers; width is a positive integer in simulation pixels. Editing the width in the table also updates the width control above it.
    - `Width` controls averaging across the line, perpendicular to its direction. A width of 1 pixel samples only the center line. Larger widths average multiple parallel, equally spaced paths using interpolated data.
    - Click `Show profile` to plot the signal versus distance in nanometers. The plot updates as profile geometry or the relevant image changes, and individual profiles can be shown or hidden.
    - When experimental data are loaded, the line endpoints must lie within the shared real-space region. The same physical line and averaging span are used for the simulation and experiment, with sampling adapted to their respective pixel spacings. The plotted profiles are normalized independently for comparison of their spatial variation, not their absolute signal amplitudes.
    - Click `Save selected profile` or `Save all profiles` in the profile window to export distance, signal values (before the plot normalization), and profile information as CSV.

    ![Comparison of experimental and simulated line profiles](https://github.com/user-attachments/assets/e5f2401b-c979-4cfd-8a2c-a022bec72df6)

    *Comparison of normalized line profiles extracted along the same real-space path in the experimental and simulated 2×2 CDW images.*

## Benchmarking

The notebooks and experimental data used for the numerical benchmarking in the manuscript are available in the [benchmarks](benchmarks/) directory.

- [Moiré wavelength validation](benchmarks/moire/): Comparison of analytical moiré wavelengths with the wavelengths extracted from simulated images.
- [Computational performance](benchmarks/performance/): Execution time benchmarks for single-, bi- and trilayer simulations at different image resolutions.
- [Experimental STM comparison](benchmarks/experimental/): Comparison of simulated and experimental line profiles for graphite moiré lattices, 3×3 CDWs in NbSe2, and strain-induced 2×2 CDWs in NbSe2.

See the [benchmarking instructions](benchmarks/README.md) for information on reproducing these results.


## Examples
1. Twisted bilayer graphene with $1.1^\circ$ twist angle.
    - `Moire lattice`: bilayer
    - `Simple`
    -  `eta` $\eta$ : 0.5
    - `L = 35`
    - `Pixels = 1024`
    - Lattice 1:
      - Parameters:
           - `Hexagonal`, `a = 0.3`
       - Sublattices:
           - `A-site`, `alpha1 = 1`, `beta1 = 1`
       - Strain: 
            - `e11` = `e12` = `e22` = `0`
    - Lattice 2:
      - Parameters: 
           - `Hexagonal`, `b = 0.3`, `Twist angle = 1.1`
       - Sublattices:  
           - `A-site`, `alpha2 = 1`, `beta2 = 1` 
      - Strain: 
           - `d11` = `d12` = `d22` = `0`
      
    <img width="260" alt="Screen Shot 2022-08-05 at 1 41 35 PM" src="https://user-images.githubusercontent.com/62832051/183159495-dc4b4c38-5e67-4cbc-bbe9-55ff9b696ec6.png">

    <img width="280" alt="Screen Shot 2022-08-03 at 3 43 14 PM" src="https://user-images.githubusercontent.com/62832051/182725026-1a462df7-9372-4b7e-bd02-6041134966b7.png">



2. 1T-TaS2 with $(\sqrt{13}\times\sqrt{13})R13.9^\circ$ charge density wave superlattice.
    - `Moire lattice`: bilayer
    - `Simple`
    - `eta` $\eta$ : 0.5
    - `L = 7`
    - `Pixels = 256`
    - `Theta = 0 `
    - Lattice 1:
      - Parameters: 
          - `Hexagonal`, `a = 0.3` 
      - Sublattices:  
          - `A-site`, `alpha1 = 1`, `beta1 = 0`
      - Strain: 
           - `e11` = `e12` = `e22` = `0`
    - Lattice 2:
       - Parameters: 
            - `Hexagonal`, `b = 0.3*np.sqrt(13)`, `Twist angle = 13.9`
        - Sublattices:
            -  `A-site`, `alpha2 = 1`, `beta2 = 0` 
        -  Strain: 
           - `d11` = `d12` = `d22` = `0`
       
    ![1T-TaS2](https://user-images.githubusercontent.com/62832051/182723975-b59e6b83-545a-47fe-8a68-59146fc1879b.png)
    ![1T-TaS2_FFT](https://user-images.githubusercontent.com/62832051/182723980-90b7689d-55c0-466d-8fd7-f993574f8955.png)


3. 2H-NbSe2 with $(3\times 3)R0^\circ$ charge density wave superlattice.
    - `Moire lattice`: bilayer
    - `Simple`
    - `eta` $\eta$ : 0.5
    - `L = 7`
    - `Pixels = 256`
    - `Theta = 0`
    - Lattice 1:
      - Parameters:
         - `Hexagonal`, `a = 0.3`
      - Sublattices:
         - `A-site`, `alpha1 = 1`, `beta1 = 0`
       - Strain: 
         - `e11` = `e12` = `e22` = `0`
    - Lattice 2:
       - Parameters:
           - `Hexagonal`, `b = 0.3*3`, `Twist angle = 0`
       -  Sublattices: 
           - `A-site`, `alpha2 = 1`, `beta2 = 0` 
       - Strain: 
           - `d11` = `d12` = `d22` = `0`
      
   ![2H-NbSe2](https://user-images.githubusercontent.com/62832051/182723639-dc7b7277-1328-4ecd-8913-8428cc38331f.png)
   ![2H-NbSe2_FFT](https://user-images.githubusercontent.com/62832051/182723651-0ced0fed-5f33-4a78-bbc4-d9bf321e9811.png)

   Here is an example where PyAtoms can simulate real data.
    
   Top: Experimental measurement of NbSe2 showing a CDW phase gradient from bond- to site-centered from Sanna *et al* <a href="https://rdcu.be/dSFwq" target="_blank" rel="noopener noreferrer"> *npj Quantum Materials* **7**, 6 (2022). </a>

   Bottom: PyAtoms simulation of this phase gradient by adding a small discommensuration term, δ, so that the CDW superlattice is given by (3 + δ)x(3 + δ)R0°.

   <img width="489" alt="image" src="https://github.com/user-attachments/assets/c61bf104-e246-4d5a-8032-232ca81e0c39" />


5. Kekule-O (trivial) distorted graphene with $(\sqrt{3}\times\sqrt{3})R30^\circ$ superlattice.
    - `Moire lattice`: bilayer
    - `Simple`
    - `eta` $\eta$ : 0.5
    - `L = 7`
    - `Pixels = 256`
    - `Theta = 0`
    - Lattice 1:
      - Parameters:
        - `Hexagonal`, `a = 0.3`
      - Sublattices: 
        - `Hollow`, `alpha1 = 1`, `beta1 = 1`
      - Strain: 
           - `e11` = `e12` = `e22` = `0`
    - Lattice 2:
       - Parameters:
           - `Hexagonal`, `b = 0.3*sqrt(3)`, `Twist angle = 30`
       - Sublattices:
           - `Hollow`, `alpha2 = 1`, `beta2 = 0` 
       - Strain: 
           - `d11` = `d12` = `d22` = `0`
       
    ![Kekule-O trivial](https://user-images.githubusercontent.com/62832051/182722880-113f3ada-2199-4fe0-926f-73e645fda904.png)
    ![Kekule-O trivial_FFT](https://user-images.githubusercontent.com/62832051/182722894-8a1e5cc1-afaa-41c3-8d5a-ee098aed254d.png)


 6. Kekule-O (topological) distorted graphene with $(\sqrt{3}\times\sqrt{3})R30^\circ$ superlattice.
    - `Moire lattice`: bilayer
    - `Simple`
    - `eta` $\eta$ : 0.5
    - `L = 7`
    - `Pixels = 256`
    - `Theta = 0`
    - Lattice 1:
      - Parameters: 
        - `Hexagonal`, `a = 0.3`
      - Sublattices: 
        - `Hollow`, `alpha1 = 1`, `beta1 = 1`
      - Strain: 
         - `e11` = `e12` = `e22` = `0`
    - Lattice 2:
       - Parameters:
            - `Hexagonal`, `b = 0.3*sqrt(3)`, `Twist angle = 30`
        - Sublattices:
            -  `Hollow`, `alpha2 = 1`, `beta2 = 1`
       - Strain: 
           - `d11` = `d12` = `d22` = `0`
       
    ![Topological](https://user-images.githubusercontent.com/62832051/182723054-ede96db1-1f19-4eb9-ab59-3f8a60c52b32.png)
    ![Topological_FFT](https://user-images.githubusercontent.com/62832051/182723064-db5399fb-3dcb-4a23-890f-95ff5b65e9d8.png)

## License

PyAtoms is licensed under the GNU General Public License, version 3 or any later version (GPL-3.0-or-later). See [LICENSE](LICENSE) for details.

Third-party components retain their respective licenses.