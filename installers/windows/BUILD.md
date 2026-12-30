# Windows installer build

The online installer is the Windows distribution for PyAtoms v2.1.4. It downloads a private Python runtime and the required dependencies during installation.

## Online installer

### Build environment

- Windows x64
- Python 3.13.17
- Inno Setup 6.7.3
- Python build and twine packages

### Build the Python distribution

Run the following commands from the repository root:

```powershell
py -3.13 -m venv "$env:TEMP\pyatoms-build-214-final"
& "$env:TEMP\pyatoms-build-214-final\Scripts\python.exe" -m pip install build twine
& "$env:TEMP\pyatoms-build-214-final\Scripts\python.exe" -m build --outdir dist/2.1.4-licensed-final
& "$env:TEMP\pyatoms-build-214-final\Scripts\python.exe" -m twine check dist/2.1.4-licensed-final/*
```

### Verify the wheel

```powershell
Get-FileHash dist/2.1.4-licensed-final/pyatoms_spm-2.1.4-py3-none-any.whl -Algorithm SHA256
```

Update the wheel's SHA-256 hash in `installers/windows/PyAtoms-online.iss` to match the newly built wheel.

The Python runtime version, download URL, and SHA-256 hash are specified in the installer script. The dependency versions and wheel hashes are specified in `requirements-online-2.1.4.txt`.

### Compile the installer

Open `installers/windows/PyAtoms-online.iss` in Inno Setup and compile the installer.

The resulting executable is:

```
installer_output/PyAtoms-Online-Setup-2.1.4.exe
```

### Distribution

The installer includes the PyAtoms wheel, license, citation metadata, and dependency requirements. Python and third-party dependency wheels are downloaded directly from python.org and PyPI during installation.

Provide the corresponding PyAtoms source code and installer build instructions alongside the release.

Test installation, application launch, and uninstallation before publishing.