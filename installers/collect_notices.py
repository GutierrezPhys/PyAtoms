# SPDX-License-Identifier: GPL-3.0-or-later

import ast
import os
import re
import shutil
import sys
import platform
from pathlib import Path
from importlib.metadata import distributions


def normalize(path):
    return os.path.normcase(os.path.abspath(path))


def collect_paths(value, paths):
    if isinstance(value, (list, tuple)):
        for item in value:
            collect_paths(item, paths)
    elif isinstance(value, str) and os.path.isabs(value):
        paths.add(normalize(value))


def is_license_file(path):
    if path.suffix.lower() in {".py", ".pyc", ".pyo", ".pyd", ".dll", ".so", ".exe"}:
        return False

    return (
        re.search(r"license|licence|copying|copyright|notice", path.name, re.I)
        or any(part.lower() == "licenses" for part in path.parts)
    )


def collect_notices(build_dir, dist_dir):
    paths = set()

    for name in ("PYZ-00.toc", "COLLECT-00.toc"):
        manifest = ast.literal_eval((build_dir / name).read_text(encoding="utf-8"))
        collect_paths(manifest, paths)

    output_dir = dist_dir / "third_party_licenses"
    output_dir.mkdir(exist_ok=False)

    # collect the licenses for packages included in the build
    for dist in sorted(distributions(), key=lambda d: d.metadata["Name"].lower()):
        name = dist.metadata["Name"]

        if name.lower() == "pyatoms-spm":
            continue

        files = dist.files or []
        package_paths = {normalize(dist.locate_file(p)) for p in files}

        if not paths.intersection(package_paths):
            continue

        package_dir = output_dir / f"{name}-{dist.version}"
        count = 0

        for p in files:
            if not is_license_file(p):
                continue

            source = dist.locate_file(p)

            if not source.is_file():
                continue

            if p.is_absolute() or ".." in p.parts:
                raise ValueError(f"Unexpected license path: {p}")

            destination = package_dir / p
            destination.parent.mkdir(parents=True, exist_ok=True)

            shutil.copy2(source, destination)
            count += 1

        print(f"{name} {dist.version}: {count} license files")

    # include the python runtime license
    python_dir = output_dir / f"Python-{platform.python_version()}"
    python_dir.mkdir()

    shutil.copy2(Path(sys.base_prefix) / "LICENSE.txt", python_dir / "LICENSE.txt")

    # include pyatoms' own license
    repo_root = Path(__file__).resolve().parents[1]
    shutil.copy2(repo_root / "LICENSE", dist_dir / "LICENSE")

    print("\nLicense collection complete.")


if __name__ == "__main__":
    collect_notices(Path(sys.argv[1]), Path(sys.argv[2]))