# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_data_files, collect_entry_point, copy_metadata

# include the pyatoms logo and package metadata
datas = collect_data_files('pyatoms')
datas += copy_metadata('pyatoms-spm')

# gwyfile uses importlib metadata to get its version when imported
datas += copy_metadata('gwyfile')

# xarray discovers the nanonis reader through its backend entry points
# so we need to include both the backend modules and their metadata
backend_datas, backend_imports = collect_entry_point('xarray.backends')
datas += backend_datas


a = Analysis(
    ['pyatoms_launcher.py'],
    pathex=['.'],
    binaries=[],
    datas=datas,
    hiddenimports=backend_imports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='PyAtoms',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='PyAtoms',
)
app = BUNDLE(
    coll,
    name='PyAtoms.app',
    icon=None,
    bundle_identifier=None,
)
