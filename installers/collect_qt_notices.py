# SPDX-License-Identifier: GPL-3.0-or-later

import json
import posixpath
import sys
import tarfile
from pathlib import Path


def collect_qt_notices(source_dir, output_dir):
    output_dir.mkdir(parents=True, exist_ok=False)

    for archive in sorted(source_dir.glob("*.tar.xz")):
        with tarfile.open(archive, "r:xz") as tar:
            members = {m.name: m for m in tar.getmembers() if m.isfile()}

            selected = set()
            missing = set()

            for name, member in members.items():
                path = Path(name)

                # include the original qt license texts
                if len(path.parts) > 1 and path.parts[1] == "LICENSES":
                    selected.add(name)

                if not path.name.startswith("qt_attribution") or path.suffix != ".json":
                    continue

                selected.add(name)

                records = json.load(tar.extractfile(member), strict=False)

                if isinstance(records, dict):
                    records = [records]

                # include license and copyright files referenced by qt
                for record in records:
                    references = []

                    for key in ("LicenseFile", "LicenseFiles", "CopyrightFile"):
                        value = record.get(key)

                        if isinstance(value, str):
                            references.append(value)
                        elif isinstance(value, list):
                            references.extend(value)

                    for reference in references:
                        target = posixpath.normpath(posixpath.join(posixpath.dirname(name), reference))

                        if target in members:
                            selected.add(target)
                        else:
                            missing.add(target)

            for name in members:
                if name not in selected:
                    continue

                destination = (output_dir / name).resolve()

                if not destination.is_relative_to(output_dir.resolve()):
                    raise ValueError(f"Unexpected archive path: {name}")
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(tar.extractfile(members[name]).read())

            print(f"{archive.name}: {len(selected)} files collected")

            for name in sorted(missing):
                print(f"Unresolved reference: {name}")


if __name__ == "__main__":
    collect_qt_notices(Path(sys.argv[1]), Path(sys.argv[2]))