# Windows standalone build

These instructions document the PyAtoms v2.1.4 standalone Windows build.

## Build environment

- Windows x64
- Python 3.13.17
- PyInstaller (version specified in `requirements-2.1.4.txt`)
- Inno Setup

## Build executable

Run the following commands from the repository root:

```powershell
py -3.13 -m venv "$env:TEMP\pyatoms-exe-214-release"
& "$env:TEMP\pyatoms-exe-214-release\Scripts\python.exe" -m pip install -r installers/windows/requirements-2.1.4.txt
& "$env:TEMP\pyatoms-exe-214-release\Scripts\python.exe" -m pip install --no-deps --no-build-isolation .
& "$env:TEMP\pyatoms-exe-214-release\Scripts\python.exe" -m PyInstaller --clean --noconfirm --workpath standalone_build/2.1.4 --distpath standalone_dist/2.1.4 installers/windows/PyAtoms.spec
```

## Licensing

Collect the original license files for the bundled Python packages:

```powershell
& "$env:TEMP\pyatoms-exe-214-release\Scripts\python.exe" installers/collect_notices.py standalone_build/2.1.4/PyAtoms standalone_dist/2.1.4/PyAtoms
```

Include the matching Qt third-party attribution records and the additional
native library notices. Copy `THIRD_PARTY_NOTICES.md` into the distribution
directory.

Verify that the dependency versions and bundled components match the
third-party notice inventory. Update the inventory if they differ.

## Build installer

Open `installers/windows/PyAtoms.iss` in Inno Setup and compile the installer.

## Distribution

Provide access to the corresponding source code, including the release-specific
PyAtoms source, build scripts, and applicable dependency sources, alongside
the installer download.

Verify third-party redistribution requirements before publishing.