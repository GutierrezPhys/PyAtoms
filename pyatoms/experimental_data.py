# -*- coding: utf-8 -*-
# SPDX-License-Identifier: GPL-3.0-or-later
"""
PyAtoms Experimental Data Loader

Created on Sep 23 2026
@author: Jacob Gonzalez

Modification Log
----------------
2026-12-27 - Jacob Gonzalez
    - Added support for legacy Anfatec experimental data
    - Added header detection for Anfatec TXT parameter files
    - Added loading of associated INT image channels
    - Added support for ASCII TXT and CSV experimental images
    - Added handling of physical calibration from file headers and user input
    - Preserved the parsed image matrix to avoid reading the file again after calibration
    - Preserved physical scan dimensions using pixel-centered coordinates for Anfatec and ASCII images


2026-10-01 - Jacob Gonzalez
    - Added Gwyddion GWY experimental data support
    - Added file-content detection so GWY files with an .sxm extension
      are still loaded correctly
    - Added NumPy compatibility workaround for xarray-nanonis SXM loading

2026-09-23 - Jacob Gonzalez
    - Added experimental STM data support
    - Added Nanonis SXM loading through xarray-nanonis
    - Added channel and scan-direction selection support
    - Added centered physical-coordinate handling for comparison with PyAtoms simulation
    - Preserved seperate raw and processed experimental data arrays
"""

import os
import re

import numpy as np

# compatibility fix for xarray-nanonis:
# xarray-nanonis still uses the deprecated np.long alias which seems to be unavailable in modern numpy versions
if "long" not in np.__dict__:
    np.long = np.int_

import xarray as xr
import gwyfile

from .anfatec_reader import read_anfatec_header, read_anfatec_channel

from .ascii_matrix_reader import read_ascii_matrix, parse_ascii_calibration, calibrate_ascii_matrix

class ASCIICalibrationRequired(ValueError):
    def __init__(self, data, metadata, calibration):
        super().__init__("The ASCII image requires physical calibration.")

        # keep the parsed image so it doesnt need to be read again
        # after the user provides the missing calibration information
        self.data = data
        self.metadata = metadata
        self.calibration = calibration

class ExperimentalData:
    def __init__(self, file_path, ascii_calibration=None, ascii_matrix=None):
        self.file_path = file_path
        self.file_name = os.path.basename(file_path)

        self.dataset = None
        self.file_format = None

        # gwyddion specific storage
        self._gwy_container = None
        self._gwy_fields = {}
        self._gwy_field_ids = {}

        # anfatec specific storage
        self._anfatec_scan = None

        # ascii matrix specific storage
        self._ascii_scan = None

        self.channels = []
        self.directions = []

        self.channel = None
        self.direction = None

        self.raw = None
        self.processed = None

        self.leveling = "None"
        self.line_flattening = "None"

        self.metadata = {}

        # detect by actual file contents instead of trusting the extension
        if self._is_gwyddion_file():
            self.file_format = "gwyddion"
            self._load_gwyddion()
        elif self._is_anfatec_file():
            self.file_format = "anfatec"
            self._load_anfatec()
        elif str(self.file_path).lower().endswith((".txt", ".csv")):
            self.file_format = "ascii"
            self._load_ascii(ascii_calibration, ascii_matrix)
        else:
            self.file_format = "nanonis"
            self._load_nanonis()

    def _is_gwyddion_file(self):
        """
        detects a gwyddion native GWY file from its magic header

        this is based on the file contents instead of the extension
        because a gwyddion file may still have its original .sxm filename
        """

        with open(self.file_path, "rb") as file:
            magic = file.read(4)

        return magic == b"GWYP"

    def _is_anfatec_file(self):
        """
        detects the anfatec parameter file by its header instead of just
        the txt extension since we also have txt files that are exported images
        """

        with open(self.file_path, "rb") as file:
            header = file.read(4096)

        # some of the older parameter files have blank lines before ;ANFATEC
        return header.lstrip().startswith(b";ANFATEC")

    def _set_coordinates(self, x_m, y_m):
        """
        store lateral coordinates in the centered nanometer convention that
        is used in pyatoms
        """

        x_nm = np.asarray(x_m, dtype=float) * 1e9
        y_nm = np.asarray(y_m, dtype=float) * 1e9

        # need at least two pixels along each axis to calculate the FFT spacing
        for coordinates in (x_nm, y_nm):
            if coordinates.ndim != 1 or coordinates.size < 2:
                raise ValueError("Experimental images must have at least 2 pixels along each axis.")

            # also make sure the coordinates have valid, nonzero spacing
            spacing = np.diff(coordinates)

            if not np.all(np.isfinite(coordinates)) or not np.all(np.isfinite(spacing)):
                raise ValueError("Experimental image coordinates must be finite.")

            if not (np.all(spacing > 0) or np.all(spacing < 0)):
                raise ValueError("Experimental image coordinates must have valid, nonzero spacing.")

        self.x_nm = x_nm
        self.y_nm = y_nm

        self.x_center_nm = (np.min(self.x_nm) + np.max(self.x_nm)) / 2
        self.y_center_nm = (np.min(self.y_nm) + np.max(self.y_nm)) / 2

        self.x_display_nm = self.x_nm - self.x_center_nm
        self.y_display_nm = self.y_nm - self.y_center_nm

        self.nx = len(self.x_nm)
        self.ny = len(self.y_nm)

        self.x_range_nm = float(np.max(self.x_display_nm) - np.min(self.x_display_nm))
        self.y_range_nm = float(np.max(self.y_display_nm) - np.min(self.y_display_nm))

    def _load_nanonis(self):
        """
        load a normal nanonis SXM file through xarray-nanonis
        """

        if not self.file_path.lower().endswith(".sxm"):
            raise ValueError(
                "The selected file is not a supported Gwyddion GWY, "
                "Nanonis SXM, Anfatec parameter, or ASCII matrix file."
            )

        self.dataset = xr.open_dataset(self.file_path, engine="nanonis")

        self.channels = list(self.dataset.data_vars)

        self.directions = [str(value) for value in self.dataset["dir"].values]

        self._set_coordinates(self.dataset["x"].values, self.dataset["y"].values)

        self.metadata = dict(self.dataset.attrs)

    def _load_anfatec(self):
        """
        read the anfatec txt header and set up the channels and coordinates
        in the same format as the other experimental data loaders

        the actual int files are read later when a channel is selected
        """

        self._anfatec_scan = read_anfatec_header(self.file_path)

        fields = self._anfatec_scan["fields"]

        # the reader stores channels as (channel, direction) pairs
        # there can be more than one direction per channel but we only want
        # the channel name to appear once in the dropdown
        self.channels = list(dict.fromkeys(channel for channel, direction in fields))

        self.directions = [direction for direction in ("forward", "backward") if any(current_direction == direction for channel, current_direction in fields)]

        # the reader already converts the lateral coordinates to meters
        self._set_coordinates(self._anfatec_scan["x_m"], self._anfatec_scan["y_m"])

        # the coordinate arrays contain the pixel centers so their span is
        # one pixel smaller than the full scan range given in the txt header
        self.x_range_nm = self._anfatec_scan["x_range_m"] * 1e9
        self.y_range_nm = self._anfatec_scan["y_range_m"] * 1e9

        self.metadata = dict(self._anfatec_scan["header"])
        self.metadata["format"] = "Anfatec"
        self.metadata["source_file"] = self.file_name
        self.metadata["warnings"] = list(self._anfatec_scan["warnings"])

    def _load_ascii(self, calibration=None, matrix=None):
        """
        load a single ascii image matrix using calibration from the header
        and any additional information provided by the user
        """

        # reuse the parsed matrix if the user already entered calibration
        # information after the initial import attempt
        if matrix is None:
            data, metadata = read_ascii_matrix(self.file_path)
        else:
            data, metadata = matrix

        image_calibration = parse_ascii_calibration(metadata, data.shape)

        # use the header information by default and update it with any
        # calibration values explicitly supplied by the user
        if calibration is not None:
            image_calibration.update({key: value for key, value in calibration.items() if key in image_calibration and value is not None})

        required = ("width_nm", "height_nm", "value_unit", "first_row")

        # do not assign physical coordinates until the required calibration
        # information is known
        if any(image_calibration[key] is None for key in required):
            raise ASCIICalibrationRequired(data, metadata, image_calibration)

        self._ascii_scan = calibrate_ascii_matrix(data, image_calibration)

        # a numerical matrix represents one image rather than a set of
        # separately stored channels and scan directions
        self.channels = [self._ascii_scan["channel"]]
        self.directions = [self._ascii_scan["direction"]]

        self._set_coordinates(self._ascii_scan["x_m"], self._ascii_scan["y_m"])

        # use the full scan dimensions rather than the pixel center span
        self.x_range_nm = self._ascii_scan["x_range_m"] * 1e9
        self.y_range_nm = self._ascii_scan["y_range_m"] * 1e9

        self.metadata = dict(metadata)
        self.metadata["format"] = "ASCII matrix"
        self.metadata["source_file"] = self.file_name
        self.metadata["channel_title"] = self._ascii_scan["channel"]
        self.metadata["channel_unit"] = self._ascii_scan["unit"]
        self.metadata["source_unit"] = self._ascii_scan["source_unit"]
        self.metadata["calibration"] = dict(image_calibration)

    def _load_gwyddion(self):
        """
        load 2D gwyddion image fields

        gwyddion titles such as:
        
        Z (Forward)
        Z (Backward)
        Current (Forward)
        Current (Backward)

        are converted into the same channel/direction interfact that pyatoms
        already uses for Nanonis data
        """

        self._gwy_container = gwyfile.load(self.file_path)

        channels = []
        directions = []

        direction_pattern = re.compile(r"^(.*?)\s*\((forward|backward)\)\s*$", re.IGNORECASE)

        for field_index, title in gwyfile.util.find_datafields(self._gwy_container):
            title = str(title)

            match = direction_pattern.match(title)

            if match:
                channel = match.group(1).strip()
                direction = match.group(2).lower()

            else:
                # if the gwyddion title does not specify a scan direction then treat it as a forward image
                channel = title.strip()
                direction = "forward"

            key = (channel, direction)

            # if two data fields produce the same channel/direction pair then preserve the second one under its full title
            if key in self._gwy_fields:
                channel = title.strip()
                key = (channel, direction)

            field = self._gwy_container[f"/{field_index}/data"]

            self._gwy_fields[key] = field
            self._gwy_field_ids[key] = field_index

            if channel not in channels:
                channels.append(channel)

            if direction not in directions:
                directions.append(direction)

        if len(self._gwy_fields) == 0:
            raise ValueError("No 2D image channels were found in the Gwyddion file.")


        self.channels = channels

        # keep the familiar order in the gui
        self.directions = [direction for direction in ("forward", "backward") if direction in directions]

        self.directions.extend(direction for direction in directions if direction not in self.directions)

        # use the first image to initialize image dimensions
        first_field = next(iter(self._gwy_fields.values()))

        self._set_gwyddion_coordinates(first_field)

        self.metadata = {
            "format": "Gwyddion GWY",
            "source_file": self._gwy_container.get("/filename", self.file_name)
        }


    def _set_gwyddion_coordinates(self, field):
        """
        convert gwyddion lateral dimensions to meters and then pass them
        through the normal pyatoms coordinate handling
        """

        data = np.asarray(field.data)

        if data.ndim != 2:
            raise ValueError("The selected Gwyddion channel is not two-dimensional.")

        ny, nx = data.shape

        if field.xreal is None or field.yreal is None:
            raise ValueError("The Gwyddion channel does not contain physical scan dimensions.")

        unit = ""

        if field.si_unit_xy is not None:
            unit = str(field.si_unit_xy.unitstr)

        unit_scale = {
            "": 1.0,
            "m": 1.0,
            "nm": 1e-9,
            "um": 1e-6,
            "µm": 1e-6,
            "pm": 1e-12,
            "Å": 1e-10,
        }

        if unit not in unit_scale:
            raise ValueError(f"Unsupported Gwyddion lateral unit '{unit}'.")

        scale = unit_scale[unit]

        x_real_m = float(field.xreal) * scale
        y_real_m = float(field.yreal) * scale

        x_offset_m = float(field.xoff) * scale
        y_offset_m = float(field.yoff) * scale

        x_m = np.linspace(x_offset_m, x_offset_m + x_real_m, nx)
        y_m = np.linspace(y_offset_m, y_offset_m + y_real_m, ny)

        self._set_coordinates(x_m, y_m)

    def get_available_directions(self, channel):
        if channel not in self.channels:
            return []

        # different gwyddion channels might not have the same scan directions
        if self.file_format == "gwyddion":
            return [direction for direction in self.directions if (channel, direction) in self._gwy_fields]

        # anfatec channels can also have different available scan directions
        elif self.file_format == "anfatec":
            return [direction for direction in self.directions if (channel, direction) in self._anfatec_scan["fields"]]

        return self.directions.copy()


    def load_channel(self, channel="Z", direction="forward"):
        if channel not in self.channels:
            raise ValueError(f"Channel '{channel}' not found in dataset. Available channels: {self.channels}")

        if direction not in self.directions:
            raise ValueError(f"Direction '{direction}' not found in dataset. Available directions: {self.directions}")


        if self.file_format == "gwyddion":
            key = (channel, direction)

            if key not in self._gwy_fields:
                available_directions = [current_direction for current_channel, current_direction in self._gwy_fields if current_channel == channel]
                raise ValueError(
                    f"Direction '{direction}' is not available "
                    f"for channel '{channel}'. "
                    f"Available directions: {available_directions}"
                )

            field = self._gwy_fields[key]

            # gwyddion stores image rows from top to bottom
            # BUT pyatoms plots experimental images using origin = "lower" so we have to flip vertically
            data = np.flipud(np.asarray(field.data, dtype=float))

            self._set_gwyddion_coordinates(field)

            field_index = self._gwy_field_ids[key]

            self.metadata = {
                "format": "Gwyddion GWY",
                "source_file": self._gwy_container.get("/filename", self.file_name),
                "channel_title": self._gwy_container.get(f"/{field_index}/data/title", channel),
            }

            field_metadata = self._gwy_container.get(f"/{field_index}/meta")

            if field_metadata is not None:
                self.metadata.update(dict(field_metadata))

        elif self.file_format == "anfatec":
            fields = self._anfatec_scan["fields"]
            key = (channel, direction)

            # not all channels necessarily have both forward and backward data
            if key not in fields:
                available_directions = [current_direction for current_channel, current_direction in fields if current_channel == channel]

                raise ValueError(
                    f"Direction '{direction}' is not available "
                    f"for channel '{channel}'. "
                    f"Available directions: {available_directions}"
                )

            # the reader handles scaling, missing pixels and the vertical flip
            # so there is no need to repeat any of that here
            data, warning = read_anfatec_channel(self._anfatec_scan, channel, direction)

            self.metadata["channel_title"] = channel
            self.metadata["channel_unit"] = fields[key]["unit"]

            # start from the header warnings each time so switching channels
            # does not carry over warnings from the previously selected image
            self.metadata["warnings"] = list(self._anfatec_scan["warnings"])

            if warning is not None:
                self.metadata["warnings"].append(warning)

        elif self.file_format == "ascii":
            # the image has already been scaled and oriented by the reader
            data = self._ascii_scan["data"]

        else:
            data = self.dataset[channel].sel(dir=direction)

            data = np.asarray(data.values, dtype=float)

        self.channel = channel
        self.direction = direction

        # load raw data
        self.raw = np.asarray(data, dtype=float).copy()

        # start from the unprocessed channel data
        self.processed = self.raw.copy()

        return self.processed

    def apply_processing(self, leveling="None", line_flattening="None"):
        if self.raw is None:
            return None

        # always restart from the original experimental data
        processed = np.asarray(self.raw, dtype=float).copy()

        # global leveling
        if leveling == "None":
            pass

        elif leveling == "Mean":
            finiteMask = np.isfinite(processed)

            if np.any(finiteMask):
                processed = processed - np.mean(processed[finiteMask])

        elif leveling == "Plane":
            X, Y = np.meshgrid(self.x_display_nm, self.y_display_nm)

            finiteMask = np.isfinite(processed)

            if np.count_nonzero(finiteMask) >= 3:
                A = np.column_stack(
                    (
                        X[finiteMask],
                        Y[finiteMask],
                        np.ones(np.count_nonzero(finiteMask))
                    )
                )

                coefficients, _, _, _ = np.linalg.lstsq(A, processed[finiteMask], rcond=None)

                a, b, c = coefficients
                plane = a * X + b * Y + c

                processed = processed - plane

        else:
            raise ValueError(f"Unknown leveling mode: {leveling}")

        # line-by-line flattening
        if line_flattening == "None":
            pass

        elif line_flattening == "Mean":
            for rowIndex in range(processed.shape[0]):
                row = processed[rowIndex, :]
                finiteMask = np.isfinite(row)

                if np.any(finiteMask):
                    rowMean = np.mean(row[finiteMask])
                    processed[rowIndex, finiteMask] = row[finiteMask] - rowMean

        elif line_flattening == "Median":
            for rowIndex in range(processed.shape[0]):
                row = processed[rowIndex, :]
                finiteMask = np.isfinite(row)

                if np.any(finiteMask):
                    rowMedian = np.median(row[finiteMask])
                    processed[rowIndex, finiteMask] = row[finiteMask] - rowMedian

        elif line_flattening == "Linear":
            x = self.x_display_nm

            for rowIndex in range(processed.shape[0]):
                row = processed[rowIndex, :]
                finiteMask = np.isfinite(row)

                if np.count_nonzero(finiteMask) < 2:
                    continue

                A = np.column_stack(
                    (
                        x[finiteMask],
                        np.ones(np.count_nonzero(finiteMask))
                    )
                )

                coefficients, _, _, _ = np.linalg.lstsq(A, row[finiteMask], rcond=None)

                slope, offset = coefficients
                lineBackground = slope * x + offset

                processed[rowIndex, finiteMask] = row[finiteMask] - lineBackground[finiteMask]

        else:
            raise ValueError(f"Unknown line flattening mode: {line_flattening}")

        self.leveling = leveling
        self.line_flattening = line_flattening
        self.processed = processed

        return self.processed

    def reset_processing(self):
        if self.raw is None:
            return

        self.processed = self.raw.copy()
        self.leveling = "None"
        self.line_flattening = "None"

    def get_extent(self):
        if self.file_format in ("anfatec", "ascii"):
            # imshow expects the outer edges of the image rather than the
            # first and last pixel centers. the scan is already centered at 0
            return [-self.x_range_nm / 2, self.x_range_nm / 2, -self.y_range_nm / 2, self.y_range_nm / 2]

        return [
            float(np.min(self.x_display_nm)),
            float(np.max(self.x_display_nm)),
            float(np.min(self.y_display_nm)),
            float(np.max(self.y_display_nm))
        ]

    