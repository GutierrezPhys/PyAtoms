# -*- coding: utf-8 -*-
# SPDX-License-Identifier: GPL-3.0-or-later
"""
PyAtoms Anfatec Data Reader

Created on Dec 27 2026
@author: Jacob Gonzalez

Modification Log
----------------
2026-12-27 - Jacob Gonzalez
    - Added support for Anfatec TXT parameter files and associated INT image files
    - Added parsing of channel descriptors and binary image data
    - Added channel and scan-direction handling
    - Added physical unit conversion and handling of incomplete scans
"""

from pathlib import Path

import numpy as np


# convert prefixed units to their corresponding base units
_PREFIX = {"Y": 1e24, "Z": 1e21, "E": 1e18, "P": 1e15, "T": 1e12, "G": 1e9, "M": 1e6, "k": 1e3, "m": 1e-3, "u": 1e-6, "µ": 1e-6, "μ": 1e-6, "n": 1e-9, "p": 1e-12, "f": 1e-15, "a": 1e-18}
_BASE_UNITS = {"m", "A", "V", "Hz", "s", "deg", "N", "W", "K", "Ohm", "S"}


def _to_si(unit):
    """
    return the factor we need to multiply the data by and the unit
    that the data will be in after the conversion

    for example nanometers are multiplied by 1e-9 to get meters
    """

    unit = unit.strip()

    # angstroms are a separate length unit so handle them separately
    if unit in ("Å", "angstrom"):
        return 1e-10, "m"

    # check the full unit first so that m by itself is meters and not milli
    if unit in _BASE_UNITS or not unit:
        return 1.0, unit

    if len(unit) > 1 and unit[0] in _PREFIX and unit[1:] in _BASE_UNITS:
        return _PREFIX[unit[0]], unit[1:]

    # keep any unrecognized channel unit as is instead of guessing its conversion factor
    return 1.0, unit


def _length_factor(unit):
    factor, base = _to_si(unit)

    # lateral dimensions need to be in meters before being passed into the
    # normal pyatoms coordinate conversion from meters to nanometers
    if base != "m":
        raise ValueError(f"Unknown lateral length unit: {unit}")

    return factor


def read_anfatec_header(file_path):
    """
    read the scan parameters and find which channels and directions are available
    without actually loading the image data yet

    this way we only need to read the .int file for the selected channel
    when the user changes the channel or scan direction in the gui
    """

    path = Path(file_path)
    # the older parameter files can contain symbols such as µ which may not
    # have been saved using utf-8
    text = path.read_text(encoding="latin-1")

    # not every txt file in our data folders is an anfatec parameter file
    # check for the anfatec header even if there are blank lines before it
    if not text.lstrip().startswith(";ANFATEC"):
        raise ValueError("Not an Anfatec parameter file.")

    # the scan dimensions and bias are in the main header
    # each channel has its own set of parameters inside a channel descriptor
    header = {}
    blocks = []
    current = None

    for line in text.splitlines():
        line = line.strip()

        if line == "FileDescBegin":
            if current is not None:
                raise ValueError("Nested Anfatec channel descriptors.")
            current = {}
        elif line == "FileDescEnd":
            if current is None:
                raise ValueError("Unexpected FileDescEnd.")
            blocks.append(current)
            current = None
        elif ":" in line and not line.startswith(";"):
            # split at the first colon since some values like the acquisition time
            # can also contain colons
            key, value = line.split(":", 1)
            value = value.split(";", 1)[0].strip()  # remove comments at the end of the line
            (header if current is None else current)[key.strip()] = value

    if current is not None:
        raise ValueError("Incomplete Anfatec channel descriptor.")

    # the number of pixels along x is the number of columns
    # and the number along y is the number of rows
    nx, ny = int(header["xPixel"]), int(header["yPixel"])

    if nx < 2 or ny < 2:
        raise ValueError("Anfatec images must have at least 2 pixels along each axis.")

    # the header may only specify the physical unit along x
    # in that case use the same unit for the y direction
    xfactor = _length_factor(header["XPhysUnit"])
    yfactor = _length_factor(header.get("YPhysUnit", header["XPhysUnit"]))
    x_range = float(header["XScanRange"]) * xfactor
    y_range = float(header["YScanRange"]) * yfactor

    if not np.all(np.isfinite([x_range, y_range])) or min(x_range, y_range) <= 0:
        raise ValueError("Invalid Anfatec scan dimensions.")

    # the scan ranges are treated as the full widths of the image
    # not the distance between the centers of the first and last pixels
    # therefore divide the scan range by the number of pixels rather than one less
    # this matters when getting the physical spacing for the experimental fft
    x_center = float(header.get("xCenter", 0)) * xfactor
    y_center = float(header.get("yCenter", 0)) * yfactor

    if not np.all(np.isfinite([x_center, y_center])):
        raise ValueError("Invalid Anfatec scan center.")

    # subtract half the number of intervals between pixel centers
    # so the center of the pixel grid lines up with the scan center
    # the first and last pixel centers are then half a pixel in from either edge
    x_m = x_center + (np.arange(nx) - (nx - 1) / 2) * (x_range / nx)
    y_m = y_center + (np.arange(ny) - (ny - 1) / 2) * (y_range / ny)

    fields = {}
    warnings = []

    for block in blocks:
        filename = block.get("FileName", "")

        # some headers also reference spectroscopy data
        # for now we only want the 2d int image channels
        if not filename.lower().endswith(".int"):
            continue

        # the int files should be in the same folder as the parameter file
        # use just the filename in case the header contains a windows path
        channel_path = path.parent / Path(filename.replace("\\", "/")).name

        if not channel_path.is_file():
            warnings.append(f"Missing channel file: {filename}")
            continue

        # the forward and backward captions should show up as one channel
        # with two directions like they do for the other experimental data
        caption = block.get("Caption", channel_path.stem).strip()
        direction = "forward"

        if caption.endswith("Fwd"):
            caption = caption[:-3].strip()
        elif caption.endswith("Bwd"):
            caption = caption[:-3].strip()
            direction = "backward"

        # use the pair so we dont overwrite the forward channel with the backward one
        key = (caption, direction)

        if key in fields:
            raise ValueError(f"Duplicate Anfatec channel: {key}")

        # the scale and offset are specific to each channel
        # the values in the int files are raw integer counts rather than physical heights or currents
        factor, unit = _to_si(block.get("PhysUnit", ""))
        scale = float(block["Scale"])
        offset = float(block.get("Offset", 0))

        if not np.all(np.isfinite([scale, offset])):
            raise ValueError(f"Invalid scale or offset for {filename}")

        fields[key] = {"path": channel_path, "scale": scale, "offset": offset, "factor": factor, "unit": unit}

    if not fields:
        raise ValueError("No Anfatec image channel files were found.")

    return {"header": header, "shape": (ny, nx), "x_m": x_m, "y_m": y_m, "fields": fields, "warnings": warnings,
            "x_range_m": x_range, "y_range_m": y_range}


def read_anfatec_channel(scan, channel, direction):
    """
    load the selected .int file using the parameters from the txt header
    and return the image in its physical units
    """

    field = scan["fields"][(channel, direction)]
    path = field["path"]
    ny, nx = scan["shape"]
    expected = nx * ny

    # each int32 is 4 bytes so a complete image should have four bytes per pixel
    # a shorter file can be an incomplete scan but extra bytes or a fraction
    # of a pixel suggest that the dimensions or the file itself are wrong
    size = path.stat().st_size

    if size == 0 or size % 4 != 0 or size // 4 > expected:
        raise ValueError(f"Invalid Anfatec channel size: {path.name}")

    # the int file is binary rather than a text file of numbers
    # the dtype tells numpy to read signed 4 byte integers in little endian order
    # see https://numpy.org/doc/stable/reference/generated/numpy.fromfile.html
    raw = np.fromfile(path, dtype="<i4").astype(float)

    if not 0 < raw.size <= expected:
        raise ValueError(f"Invalid Anfatec channel size: {path.name}")

    # initialize the entire image with nan values so that if a scan ended early
    # the missing pixels dont get interpreted as measured data with a value of 0
    # apply the channel scale and offset first, then convert to base units
    # if the physical unit is nm the scaled values are in nm before multiplying by 1e-9
    data = np.full(expected, np.nan)
    data[:raw.size] = (raw * field["scale"] + field["offset"]) * field["factor"]

    warning = None

    if raw.size < expected:
        warning = f"{path.name}: {expected - raw.size} missing pixels were set to NaN."

    # the first stored row corresponds to the top of the original controller image
    # pyatoms displays the first array row at the bottom so flip vertically
    # both scan directions are already stored from left to right so there is no horizontal flip
    return np.flipud(data.reshape(ny, nx)).copy(), warning
