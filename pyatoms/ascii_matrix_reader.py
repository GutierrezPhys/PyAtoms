# -*- coding: utf-8 -*-
# SPDX-License-Identifier: GPL-3.0-or-later
"""
PyAtoms ASCII Matrix Reader

Created on Dec 27 2026
@author: Jacob Gonzalez

Modification Log
----------------
2026-12-27 - Jacob Gonzalez
    - Added support for reading ASCII TXT and CSV image matrices
    - Added extraction of metadata from commented headers
    - Added support for different delimiters and decimal separators
    - Added validation of image dimensions and consistent row lengths
"""

from pathlib import Path
import re
import csv

import numpy as np

from .anfatec_reader import _to_si


def read_ascii_matrix(file_path):
    """
    read the image matrix and any metadata that is present in the file

    dont assign physical coordinates yet since a matrix of numbers by
    itself does not tell us the dimensions of the scan
    """

    path = Path(file_path)

    if path.suffix.lower() not in (".txt", ".csv"):
        raise ValueError("Expected a TXT or CSV image matrix.")

    # most exports are utf-8 but older files may use latin-1
    # especially if the header contains the micro or angstrom symbol
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        text = path.read_text(encoding="latin-1")

    metadata = {}
    rows = []
    delimiter = None

    for line_number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()

        if not line:
            continue

        # some exports store the physical scan information as comments above the matrix
        # split each header line into its key and value
        if line.startswith("#"):
            key, separator, value = line[1:].partition(":")

            if separator and key.strip():
                metadata[key.strip()] = value.strip()

            continue

        # determine the delimiter from the first row and use the same
        # convention throughout the rest of the image
        if not rows:
            if path.suffix.lower() == ".csv" or ("," in line and (len(line.split()) == 1 or re.search(r",\s|\s,", line))):
                delimiter = ","
            else:
                delimiter = "whitespace"

        try:
            if delimiter == ",":
                values = next(csv.reader([line], strict=True))
                row = [float(value.strip()) for value in values]
            else:
                # some exports use a comma instead of a period as the decimal separator
                # convert the separator before reading the values as floats
                row = [float(value.replace(",", ".")) for value in line.split()]

        except (ValueError, csv.Error) as error:
            raise ValueError(f"Invalid numerical matrix data on line {line_number}.") from error

        # every row must contain the same number of pixels
        # dont trim rows since this would change the shape of the actual scan
        if rows and len(row) != len(rows[0]):
            raise ValueError(f"Inconsistent number of columns on line {line_number}.")

        rows.append(row)

    if len(rows) < 2 or len(rows[0]) < 2:
        raise ValueError("An image matrix must contain at least 2 rows and 2 columns.")

    # keep the values and row order as stored in the file
    # the unit conversion and orientation are handled after calibration
    return np.asarray(rows, dtype=float), metadata


def _parse_length_nm(value):
    """
    convert a physical dimension from the ascii header to nanometers

    for example 5 nm, 5e-9 m and 0.005 µm should give the same value
    """

    match = re.fullmatch(r"([+-]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][+-]?\d+)?)\s*(\S+)", value.strip())

    if match is None:
        raise ValueError(f"Invalid physical scan dimension: {value}")

    number = float(match.group(1).replace(",", "."))
    unit = match.group(2)

    unit_scale = {"m": 1e9, "cm": 1e7, "mm": 1e6, "um": 1e3, "µm": 1e3, "μm": 1e3, "nm": 1.0, "pm": 1e-3, "Å": 0.1, "angstrom": 0.1}

    if unit not in unit_scale:
        raise ValueError(f"Unsupported lateral length unit: {unit}")

    length = number * unit_scale[unit]

    if not np.isfinite(length) or length <= 0:
        raise ValueError(f"Invalid physical scan dimension: {value}")

    return length


def parse_ascii_calibration(metadata, shape):
    """
    get the information needed to calibrate the image from the header

    return None for anything that is missing so we can ask the user for
    that information instead of assuming it from the matrix
    """

    header = {key.strip().lower(): value.strip() for key, value in metadata.items()}
    ny, nx = shape

    # an exported fft or line profile is not a real space stm image
    data_type = header.get("data", "").lower()

    if data_type.startswith(("2d fft", "line profile")):
        raise ValueError("Expected a real-space image matrix.")

    # check the row and column counts against the header when it specifies them
    # the count may also be followed by a description of the row order
    for key, count in (("rows", ny), ("columns", nx)):
        if key in header:
            match = re.match(r"(\d+)(?=\s|\(|$)", header[key])

            if match is None or int(match.group(1)) != count:
                raise ValueError(f"Header {key} does not match the image matrix.")

    width_nm = _parse_length_nm(header["width"]) if "width" in header else None
    height_nm = _parse_length_nm(header["height"]) if "height" in header else None

    value_unit = header.get("value units", header.get("value unit")) or None

    # the channel name may also contain the forward or backward scan direction
    channel = header.get("channel") or None
    direction = None

    if channel is not None:
        match = re.fullmatch(r"(.+?)\s*\((fwd|bwd|forward|backward)\)", channel, re.IGNORECASE)

        if match:
            channel = match.group(1).strip()
            direction = "forward" if match.group(2).lower() in ("fwd", "forward") else "backward"

    # the acquisition direction is not necessarily the order of the rows in
    # the exported file so only use statements about how the rows were written
    row_description = " ".join(header.get(key, "") for key in ("rows", "scan direction")).lower()
    first_row = header.get("first row", "").lower()

    top_first = first_row == "top" or "top to bottom" in row_description or "top row first" in row_description
    bottom_first = first_row == "bottom" or "bottom to top" in row_description or "bottom row first" in row_description

    if top_first and bottom_first:
        raise ValueError("Conflicting image row orientation in the header.")

    first_row = "top" if top_first else "bottom" if bottom_first else None

    return {"width_nm": width_nm, "height_nm": height_nm, "value_unit": value_unit,
            "channel": channel, "direction": direction, "first_row": first_row}

def calibrate_ascii_matrix(data, calibration):
    """
    convert the numerical matrix to a physically calibrated image using
    the information provided by the header and the user

    return the lateral coordinates in meters so the normal pyatoms
    coordinate handling can be reused
    """

    data = np.asarray(data, dtype=float)

    if data.ndim != 2 or min(data.shape) < 2:
        raise ValueError("An image matrix must contain at least 2 rows and 2 columns.")

    ny, nx = data.shape

    try:
        width_nm = float(calibration["width_nm"])
        height_nm = float(calibration["height_nm"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Enter the physical scan width and height in nm.") from error

    if not np.all(np.isfinite([width_nm, height_nm])) or min(width_nm, height_nm) <= 0:
        raise ValueError("Scan width and height must be finite and positive.")

    width_m = width_nm * 1e-9
    height_m = height_nm * 1e-9

    # the scan dimensions represent the full widths of the image
    # divide each dimension by the number of pixels to get the pixel spacing
    # then center the pixel grid at 0 like the other experimental images
    x_m = (np.arange(nx) - (nx - 1) / 2) * (width_m / nx)
    y_m = (np.arange(ny) - (ny - 1) / 2) * (height_m / ny)

    source_unit = str(calibration.get("value_unit") or "").strip()

    if not source_unit:
        raise ValueError("Specify the image value unit (or a.u. for arbitrary units).")

    # reuse the unit conversion function from the anfatec reader
    # keep unrecognized units as given rather than guessing a conversion
    if source_unit.lower() in ("au", "a.u.", "arbitrary units"):
        factor, unit = 1.0, "a.u."
    else:
        factor, unit = _to_si(source_unit)

    image = data * factor

    first_row = calibration.get("first_row")

    # pyatoms displays the first array row at the bottom of the image
    # only flip vertically if the first stored row corresponds to the top
    if first_row == "top":
        image = np.flipud(image).copy()
    elif first_row != "bottom":
        raise ValueError("Specify whether the first stored row is the top or bottom of the image.")

    # use a generic channel name and leave the scan direction unspecified
    # if that information was not provided
    channel = calibration.get("channel") or "Image"
    direction = calibration.get("direction") or "unspecified"

    if direction not in ("forward", "backward", "unspecified"):
        raise ValueError("Invalid image scan direction.")

    return {"data": image, "shape": (ny, nx), "x_m": x_m, "y_m": y_m,
            "x_range_m": width_m, "y_range_m": height_m, "unit": unit,
            "source_unit": source_unit, "channel": channel, "direction": direction}