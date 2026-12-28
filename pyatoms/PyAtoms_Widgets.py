 # -*- coding: utf-8 -*-
"""
PyAtoms SIMULATOR WIDGETS
Created on Mon Nov 15 14:45:06 2021
@author: Asari

Modification Log
----------------
2026-12-27 - Jacob Gonzalez
	- Added experimental image import support for Anfatec TXT and ASCII TXT/CSV files
	- Updated channel and scan-direction selection based on the available image channels
	- Added a calibration dialog for ASCII matrices with missing physical metadata
	- Preserved the previously loaded experimental image when calibration is cancelled

2026-09-03 - Jacob Gonzalez
	- Stabilized Matplotlib plot geometry by disabling all the tight_layout() calls -> they were causing the real-space and FFT plots to shift between redraws
	- Updated the raw STM drift coordinate grid to match the standard lattice sampling grid, which eliminated a half-pixel offset between undrifted and zero drift images

2026-09-02 - Jacob Gonzalez
	- Added PyQt5/PyQt6 compatibility through QtPy
	- Replaced the Qt5-specific Matplotlib backend with the generic Qt backend
	- Updated QComboBox signal connections for PyQt5/PyQt6 compatibility
"""

import sys
import os
import webbrowser

# safely parses tuple values from imported settings
import ast

import numpy as np


from numpy import fft as npf
from numpy import cos as cos
from numpy import sin as sin
from numpy import tan as tan
from numpy import arcsin as arcsin
from numpy import arccos as arccos
from numpy import arctan as arctan

from numpy import sqrt as sqrt
from numpy import log as log
from numpy import pi as pi



from matplotlib.gridspec import GridSpec
import matplotlib.pyplot as plt
import matplotlib.image as mplimg
import matplotlib.patheffects as path_effects
from matplotlib.colors import hsv_to_rgb

from matplotlib.widgets import EllipseSelector
from matplotlib.patches import Ellipse

# PyQT imports for creating widgets/etc
from qtpy.QtWidgets import *#QApplication, QCheckBox, QFileDialog, QMessageBox, QWidget, QLabel, QButtonGroup, QPushButton, QSpinBox, QMenu, QComboBox, QMainWindow, QHBoxLayout, QVBoxLayout, QSlider, QGroupBox, QGridLayout, QRadioButton, QDialog, QLineEdit, QInputDialog, QToolTip
from qtpy.QtCore import *#Qt
from qtpy.QtGui import *#QPainter, QColor, QAction


# THESE TWO ARE FOR EMBEDDING MATPLOTLIB PLOTS INTO PYQT5 GUIs
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
# FigureCanvasQTAgg: It will provide the canvas for the figure
# NavigationToolbar2QT: It will provide the tool bar for the matplotlib figs (zooming in, panning, saving image, etc)
# https://www.geeksforgeeks.org/how-to-embed-matplotlib-graph-in-pyqt5/

from scipy.ndimage import gaussian_filter, map_coordinates

import traceback

from .hexatoms import hexatoms, evaluateHexLatticeAtCoords
from .squareatoms import squareatoms, evaluateSquareLatticeAtCoords
from .stripes import stripes, evaluateStripesAtCoords
from .moirelattice import moirelattice, calculateMoireWavelength, calculateMoireTwistAngle, calculateMoireLatticeConstant, calculateMixedMoireComponents
from .experimental_data import ExperimentalData, ASCIICalibrationRequired

# Unicode chart for greek letters: https://unicode.org/charts/PDF/U0370.pdf
# type '\u[CODE]'. Example: for alpha, it says 03B1, so type '\u03b1'
# Found instructions from https://stackoverflow.com/questions/8794839/theta-and-alpha-symbols-in-qlabel

class SimulatorWidget(QWidget):

	def __init__(self, parent, x, y, w, h):
		super().__init__(parent)

		# Define all default values
		self.moireBtn = "Single"
		self.modeBtn = "Simple"
		self.pix = 256
		self.L = 7
		self.center = 0,0

		self.theta_im = 0
		self.theta_tw = 0
		self.theta_tw2 = 0

		self.a = 0.246
		self.b = 0.246
		self.c = 0.246

		self.lattice1 = "Hexagonal"
		self.lattice2 = "Hexagonal"
		self.lattice3 = "Hexagonal"

		self.realResolution = self.L/(self.pix-1)
		self.freq = np.fft.fftfreq(self.pix, self.realResolution)
		self.kResolution = 2*pi/(self.pix*self.realResolution)

		self.e11 = 0
		self.e12 = 0
		self.e22 = 0
		self.d11 = 0
		self.d12 = 0
		self.d22 = 0
		self.f11 = 0
		self.f12 = 0
		self.f22 = 0

		self.strain1_frame = 'Local lattice axes'
		self.strain2_frame = 'Local lattice axes'
		self.strain3_frame = 'Local lattice axes'

		self.origin1 = "Hollow"
		self.origin2 = "Hollow"
		self.origin3 = "Hollow"

		self.alpha1 = 1
		self.beta1 = 0
		self.alpha2 = 1
		self.beta2 = 0
		self.alpha3 = 1
		self.beta3 = 0
		self.eta = 0.8
		self.xi = 1.0

		self.filter_bool = False
		self.sigma = 0
		self.sigma_real = self.sigma*self.L/(self.pix-1)

		self.filter_target = "Simulation"

		# experimental low-pass filtering is kept separate from preprocessing
		self.experimental_lowpass_enabled = False
		self.experimental_lowpass_sigma_nm = 0.0

		# settings for interactive 2d fft filtering
		self.fft_filter_enabled = False
		self.fft_filter_display = "Original"
		self.fft_selections = []
		self.fft_selector = None
		self.experimental_fft_selector = None
		self.fft_complex = None
		self.real_space_plot = None

		self.fft_active_selection = None

		self.fft_filtered_image = None

		# experimental FFT filtering stays on the native experimental grid
		self.experimental_fft_complex = None
		self.experimental_fft_filtered_image = None
		self.experimental_fft_mask = None

		# mask made from the selected FFT regions
		self.fft_mask = None

		# keep track of FFT slection patches currently drawn
		self.fft_selection_patches = []

		# keep track of FFT selection patches drawn on the experimental FFT
		self.experimental_fft_selection_patches = []

		# settings for the mirrored FFT selection preview
		self.fft_drag_start = None
		self.fft_drag_axis = None
		self.fft_mirror_preview = None
		self.fft_main_preview = None
		self.fft_press_cid = None
		self.fft_motion_cid = None
		self.fft_release_cid = None
		self.fft_click_cid = None

		self.experimental_fft_press_cid = None
		self.experimental_fft_motion_cid = None
		self.experimental_fft_release_cid = None
		self.experimental_fft_click_cid = None

		# line profile tool
		self.line_profile_selecting = False

		self.line_profile_start = None
		self.line_profile_end = None

		self.line_profile_preview = None
		self.experimental_line_profile_preview = None

		self.line_profile_artist = None

		self.line_profile_press_cid = None
		self.line_profile_motion_cid = None
		self.line_profile_release_cid = None

		self.experimental_line_profile_press_cid = None
		self.experimental_line_profile_motion_cid = None
		self.experimental_line_profile_release_cid = None

		self.line_profile_distance = None
		self.line_profile_values = None
		self.line_profile_source = None

		self.line_profile_experimental_distance = None
		self.line_profile_experimental_values = None
		self.line_profile_experimental_source = None
		self.line_profile_experimental_width_pixels = None

		self.line_profile_width_pixels = 1

		self.line_profile_color = None

		self.line_profile_show_numbers = True

		self.line_profile_label_artist = None

		self.line_profile_dialog = None

		self.line_profile_plot_axis = None
		self.line_profile_plot_canvas = None

		self.line_profile_plot_lines = {}
		self.line_profile_plot_experimental_lines = {}

		self.line_profile_plot_visibility = {}
		self.line_profile_plot_experimental_visibility = {}

		self.line_profile_plot_checkboxes = {}
		self.line_profile_plot_experimental_checkboxes = {}

		self.line_profile_plot_checkbox_layout = None

		self.line_profile_plot_controls_box = None
		self.line_profile_plot_temp_line = None
		self.line_profile_plot_info_label = None

		self.line_profile_start_artist = None
		self.line_profile_end_artist = None
		self.line_profile_dragging_endpoint = None

		self.line_profile_drag_start_mouse = None
		self.line_profile_drag_start_start = None
		self.line_profile_drag_start_end = None

		self.line_profiles = []
		self.active_line_profile_index = None
		self.line_profile_next_number = 1

		# line profiles drawn on the experimental image during comparison
		self.experimental_line_profile_artists = []

		self.line_profile_edit_press_cid = None
		self.line_profile_edit_motion_cid = None
		self.line_profile_edit_release_cid = None

		self.experimental_line_profile_edit_press_cid = None
		self.experimental_line_profile_edit_motion_cid = None
		self.experimental_line_profile_edit_release_cid = None

		# experimental STM data
		self.experimental_data = None
		self.experimental_file_path = None
		self.comparison_mode = False

		self.comparison_fft_window = "None"
		self.comparison_fft_scale = "Linear"

		# simulation plot colorbars
		self.cb_r = None
		self.cb_k = None

		self.saveFileName = ''

		self.c_min = 0.0
		self.vmax_fft = 0.5
		self.colormap_RS = 'magma'
		self.colormap_FFT = 'Blues_r'
		self.colormapList = ['magma', 'magma_r','viridis', 'viridis_r','inferno', 'inferno_r', 'Greys', 'Greys_r',
							'cividis', 'cividis_r','bone','bone_r','Blues', 'Blues_r','Purples',  'Purples_r',
							'Oranges', 'Oranges_r','YlOrBr','YlOrBr_r', 'YlOrRd', 'YlOrRd_r',
							'BuPu', 'BuPu_r','GnBu', 'GnBu_r', 'PuBu', 'PuBu_r',  'YlGnBu', 'YlGnBu_r',
							'pink','pink_r', 'gist_heat', 'gist_heat_r', 'RdBu','RdBu_r',
         				   	'RdYlBu', 'RdYlBu_r', 'Spectral', 'Spectral_r', 'bwr', 'bwr_r']


		self.figure =plt.figure(figsize=(10,10))

		self.Z, self.fftZ = hexatoms(self.pix, self.L, self.a, self.theta_im, self.e11, self.e12, self.e22, self.alpha1, self.beta1, self.origin1, self.center, self.strain1_frame)



		# STM topography time estimator
		self.vt = 20 # velocity of tip scanner, for calculating how long the image should take when doing actual stm measurements
		self.time_tot = (2 * self.pix * self.L) / self.vt # Total time in seconds
		self.hrs = int(self.time_tot // 3600)
		self.remain = self.time_tot - self.hrs*3600
		self.mins = int(self.remain // 60)
		self.sec = int(self.time_tot - (3600*self.hrs) - (60*self.mins))

		# Spectroscopy Map time estimator
		self.tps = 1 # time per spectra..
		self.time_map_tot = (self.tps*self.pix*self.pix) + self.time_tot #+ ((2* self.L) / (self.pix*self.vt))# Total time in seconds
		self.days_map = int(self.time_map_tot // 86400)
		self.remain_map = self.time_map_tot - (self.days_map*86400)
		self.hrs_map = int(self.remain_map // 3600)
		self.mins_map = int(self.time_map_tot - (self.days_map*86400) - (3600*self.hrs_map)) // 60


		self.harry_counter = 0

		# drift simulation defaults
		self.drift_bool = False
		self.drift_velocity = (0.0, 0.0)
		self.fast_scan_direction = "Horizontal"

	def initDriftParameters(self):
		"""
		creates GUI controls for the STM drift simulation

		simulates what the STM would display if the sample drifts relative to the tip
		"""

		groupBox = QWidget(self)
		groupBox.setToolTip(
			"Simulate the raw image an STM would record if the sample drifts relative to the lab."
		)

		# main vertical layout for this box
		vlayout = QVBoxLayout()
		vlayout.setContentsMargins(10, 10, 10, 10)
		vlayout.setSpacing(8)

		# checkbox
		self.drift_checkbox = QCheckBox("Show raw drifted image")
		self.drift_checkbox.setChecked(self.drift_bool)
		self.drift_checkbox.setToolTip(
			"If checked, the real-space image is sampled as if the sample drifted during the scan."
		)
		self.drift_checkbox.stateChanged.connect(self.updateDriftSettings)
		vlayout.addWidget(self.drift_checkbox)

		# drift velocity input
		self.drift_velocity_label = QLabel("Sample drift velocity:")
		self.drift_velocity_label.setToolTip(
			"Sample drift velocity relative to the tip as vx, vy in nm/s."
		)

		# acceptable
		# 0.01, 0
		# (0.01, 0)
		# -0.02, 0.015
		self.drift_velocity_input = QLineEdit(self)
		self.drift_velocity_input.setPlaceholderText(str(self.drift_velocity))
		self.drift_velocity_input.setFixedWidth(95)
		self.drift_velocity_input.setToolTip(
			"Input sample drift velocity as vx, vy in nm/s. Example: 0.01, -0.02"
		)

		self.drift_velocity_input.returnPressed.connect(self.updateDriftSettings)

		self.drift_velocity_units = QLabel("nm/s", self)
		self.drift_velocity_units.setMinimumWidth(35)

		self.drift_velocity_btn = QPushButton("Go", self)
		self.drift_velocity_btn.clicked.connect(self.updateDriftSettings)
		self.drift_velocity_btn.setAutoDefault(False)

		hbox_velocity = QHBoxLayout()
		hbox_velocity.addWidget(self.drift_velocity_label)
		hbox_velocity.addWidget(self.drift_velocity_input)
		hbox_velocity.addWidget(self.drift_velocity_units)
		hbox_velocity.addWidget(self.drift_velocity_btn)

		vlayout.addLayout(hbox_velocity)

		self.fast_scan_label = QLabel("Fast scan:")
		self.fast_scan_label.setToolTip(
			"Choose whether the saved forward scan is horizontal or vertical."
		)

		self.fast_scan_dropdown = QComboBox(self)
		self.fast_scan_dropdown.addItems(["Horizontal", "Vertical"])
		self.fast_scan_dropdown.setCurrentText(self.fast_scan_direction)

		self.fast_scan_dropdown.currentTextChanged.connect(self.updateDriftSettings)

		hbox_fast = QHBoxLayout()
		hbox_fast.addWidget(self.fast_scan_label)
		hbox_fast.addWidget(self.fast_scan_dropdown)

		vlayout.addLayout(hbox_fast)

		groupBox.setLayout(vlayout)

		return groupBox

	def updateDriftSettings(self):
		"""
		reads the drift GUI inputs and redraw the image.

		stores:
		- whether raw drift simulation is enabled
		- sample drift velocity vector (vx, vy)
		- horizontal or vertical fast scan
		"""

		try:
			# check whether the drift checkbox is turned on
			self.drift_bool = self.drift_checkbox.isChecked()

			# only update the velocity if the input box is not empty.
			if self.drift_velocity_input.text().strip() != "":

				velocity_text = self.drift_velocity_input.text().strip()

				# allow either:
				# 0.01, -0.02
				# or:
				# (0.01, -0.02)
				velocity_text = velocity_text.replace("(", "")
				velocity_text = velocity_text.replace(")", "")

				# split into vx and vy
				velocity_parts = velocity_text.split(",")

				# must be exactly two values!
				if len(velocity_parts) != 2:
					raise ValueError("Drift velocity must have exactly two comma-separated values.")

				# convert both values to floats
				vx = float(velocity_parts[0].strip())
				vy = float(velocity_parts[1].strip())

				self.drift_velocity = (vx, vy)

				# update the placeholder
				self.drift_velocity_input.setPlaceholderText(str(self.drift_velocity))

			# read the fast scan direction
			self.fast_scan_direction = self.fast_scan_dropdown.currentText()

			# redraw the image
			self.plotAtoms()

			self.harry_counter += 1
			self.updateHarryCounter()

		except ValueError:
			# this is specifically for bad velocity input
			self.drift_error = QMessageBox()
			self.drift_error.setWindowTitle("Error")
			self.drift_error.setText(
				"Type a valid drift velocity pair, e.g. 0.01, -0.02."
			)
			self.drift_error.setInformativeText(
				"Your input for drift velocity is: " + str(self.drift_velocity_input.text())
			)
			self.drift_error.setIcon(QMessageBox.Warning)
			self.drift_error.setStandardButtons(QMessageBox.Retry)
			x = self.drift_error.exec()

		except Exception:
			# catches the REAL crash and shows the traceback instead of quitting
			self.drift_error = QMessageBox()
			self.drift_error.setWindowTitle("Drift simulation error")
			self.drift_error.setText("Something went wrong while applying drift.")
			self.drift_error.setInformativeText(traceback.format_exc())
			self.drift_error.setIcon(QMessageBox.Critical)
			self.drift_error.setStandardButtons(QMessageBox.Retry)
			x = self.drift_error.exec()


	def evaluateLayerAtCoords(self, X, Y, lattice_type, a, theta, e11, e12, e22, alpha, beta, origin, strain_frame = "Local lattice axes"):
		"""
		evaluate one layer (hex or square) at coords x and y
		"""

		if lattice_type == 'Hexagonal':
			return evaluateHexLatticeAtCoords(X, Y, a, theta, e11, e12, e22, alpha, beta, origin, self.center, strain_frame)

		elif lattice_type == 'Square':
			return evaluateSquareLatticeAtCoords(X, Y, a, theta, e11, e12, e22, self.center, strain_frame)

		elif lattice_type == 'Stripes':
			return evaluateStripesAtCoords(X, Y, a, theta, e11, e12, e22, self.center, strain_frame)

		else:
			return np.zeros_like(X)

	def evaluateCurrentStructureAtCoords(self, X, Y):
		"""
		evaluate the currently selected structure directly at x, y

		uses same logic as moirelattice
		"""

		theta_im = self.theta_im
		theta_tw12 = self.theta_tw + theta_im
		theta_tw23 = self.theta_tw2 + self.theta_tw + theta_im

		# layer 1
		Z1 = self.evaluateLayerAtCoords(
			X, Y,
			self.lattice1,
			self.a,
			theta_im,
			self.e11, self.e12, self.e22,
			self.alpha1, self.beta1,
			self.origin1,
			self.strain1_frame
		)


		if self.moireBtn == 'Single':
			return Z1


		Z2 = self.evaluateLayerAtCoords(
			X, Y,
			self.lattice2,
			self.b,
			theta_tw12,
			self.d11, self.d12, self.d22,
			self.alpha2, self.beta2,
			self.origin2,
			self.strain2_frame
		)

		if self.moireBtn == 'Bilayer':

			if self.modeBtn == 'Simple':
				eta = self.eta

				if eta < 0.0:
					eta = 0.0
				elif eta > 1.0:
					eta = 1.0

				Z = (eta * Z1 * Z2) + (1 - eta) * (Z1 + Z2)

			elif self.modeBtn == 'Log':
				xi = self.xi

				if xi < 0.0:
					xi = 0.0
				elif xi > 10.0:
					xi = 10.0

				Z = np.log(1e-6 + Z1 + Z2*np.exp(-xi))

			else:
				Z = Z1

			if self.filter_bool == True:
				Z = gaussian_filter(Z, self.sigma, mode='mirror')

			return mat2gray(Z)


		Z3 = self.evaluateLayerAtCoords(
			X, Y,
			self.lattice3,
			self.c,
			theta_tw23,
			self.f11, self.f12, self.f22,
			self.alpha3, self.beta3,
			self.origin3,
			self.strain3_frame
		)

		if self.moireBtn == 'Trilayer':

			if self.modeBtn == 'Simple':
				eta = self.eta

				if eta < 0.0:
					eta = 0.0
				elif eta > 1.0:
					eta = 1.0

				Z = (eta * Z1 * Z2 * Z3) + (1 - eta) * (Z1 + Z2 + Z3)

			elif self.modeBtn == 'Log':
				xi = self.xi

				if xi < 0.0:
					xi = 0.0
				elif xi > 10.0:
					xi = 10.0

				Z = np.log(1e-6 + Z1 + Z2*np.exp(-xi) + Z3*np.exp(-2*xi))

			else:
				Z = Z1

			if self.filter_bool == True:
				Z = gaussian_filter(Z, self.sigma, mode='mirror')

			return mat2gray(Z)

		return Z1






	def applyRawDrift(self, Z_ideal):
		"""
		create the drifted STM image

		stm controller thinks it is scanning a normal square raster grid
		but if the sample drifts relative to the tip during the scan, each pixel
		actually samples a slightly shifted point on the sample
		"""
		if self.drift_bool == False:
			return Z_ideal

		pix = int(self.pix)

		L = float(self.L)

		vs = float(self.vt)

		if vs == 0:
			return Z_ideal

		dx = L / (pix - 1)
		dy = L / (pix - 1)

		# use the same spatial grid as the normal pyatoms lattice generation
		# (so zero drift reproduces the undrifted image xactly)
		x = np.arange(-(pix//2), (pix-1)//2 + 1) * dx
		y = np.arange(-(pix//2), (pix-1)//2 + 1) * dy
		X_scan, Y_scan = np.meshgrid(x, y)

		# pixel indices are needed to determine acquisition time
		rows, cols = np.indices((pix, pix))

		if self.fast_scan_direction == "Horizontal":
			t_acq = rows * (2 * L / vs) + cols * (dx / vs)

		elif self.fast_scan_direction == "Vertical":
			t_acq = cols * (2 * L / vs) + rows * (dy / vs)

		else:
			# for safety fallback use horizontal
			t_acq = rows * (2 * L / vs) + cols * (dx / vs)

		vx = float(self.drift_velocity[0])
		vy = float(self.drift_velocity[1])

		X_sample = X_scan - vx * t_acq
		Y_sample = Y_scan - vy * t_acq

		Z_raw = self.evaluateCurrentStructureAtCoords(X_sample, Y_sample)

		return Z_raw

	def initExperimentalDataWidget(self):
		groupBox = QGroupBox("Experimental STM data")

		layout = QVBoxLayout()
		layout.setContentsMargins(8, 8, 8, 8)
		layout.setSpacing(6)

		description = QLabel(
			    "Import a Nanonis SXM, Gwyddion GWY, Anfatec TXT or ASCII TXT/CSV file for comparison with the simulated lattice. "
    			"You can also drag and drop a supported STM file anywhere onto the PyAtoms window."
		)
		description.setWordWrap(True)

		self.experimental_import_btn = QPushButton("Import STM file", self)
		self.experimental_import_btn.setAutoDefault(False)
		self.experimental_import_btn.clicked.connect(self.chooseExperimentalFile)

		self.experimental_clear_btn = QPushButton("Clear file", self)
		self.experimental_clear_btn.setAutoDefault(False)
		self.experimental_clear_btn.setEnabled(False)
		self.experimental_clear_btn.clicked.connect(self.clearExperimentalFile)

		fileButtonLayout = QHBoxLayout()
		fileButtonLayout.addWidget(self.experimental_import_btn, 1)
		fileButtonLayout.addWidget(self.experimental_clear_btn)

		self.experimental_status_label = QLabel("No experimental data loaded.")
		self.experimental_status_label.setWordWrap(True)

		# experimental data controls
		controlsLayout = QGridLayout()
		controlsLayout.setHorizontalSpacing(12)
		controlsLayout.setVerticalSpacing(6)

		# channel
		channelLabel = QLabel("Channel:")

		self.experimental_channel_dropdown = QComboBox(self)
		self.experimental_channel_dropdown.setEnabled(False)
		self.experimental_channel_dropdown.currentTextChanged.connect(self.updateExperimentalSelection)

		# scan direction
		directionLabel = QLabel("Direction:")

		self.experimental_direction_dropdown = QComboBox(self)
		self.experimental_direction_dropdown.setEnabled(False)
		self.experimental_direction_dropdown.currentTextChanged.connect(self.updateExperimentalSelection)

		# global leveling
		levelingLabel = QLabel("Leveling:")

		self.experimental_leveling_dropdown = QComboBox(self)
		self.experimental_leveling_dropdown.addItems(["None", "Mean", "Plane"])
		self.experimental_leveling_dropdown.setCurrentText("None")
		self.experimental_leveling_dropdown.setEnabled(False)
		self.experimental_leveling_dropdown.currentTextChanged.connect(self.updateExperimentalProcessing)

		# line-by-line flattening
		lineFlattenLabel = QLabel("Line flattening:")

		self.experimental_line_flatten_dropdown = QComboBox(self)
		self.experimental_line_flatten_dropdown.addItems(["None", "Mean", "Median", "Linear"])
		self.experimental_line_flatten_dropdown.setCurrentText("None")
		self.experimental_line_flatten_dropdown.setEnabled(False)
		self.experimental_line_flatten_dropdown.currentTextChanged.connect(self.updateExperimentalProcessing)

		# FFT window
		fftWindowLabel = QLabel("FFT window:")

		self.comparison_fft_window_dropdown = QComboBox(self)
		self.comparison_fft_window_dropdown.addItems(["None", "Hann"])
		self.comparison_fft_window_dropdown.setCurrentText(self.comparison_fft_window)
		self.comparison_fft_window_dropdown.setEnabled(False)
		self.comparison_fft_window_dropdown.currentTextChanged.connect(self.updateComparisonFFTSettings)

		# FFT display scale
		fftScaleLabel = QLabel("FFT scale:")

		self.comparison_fft_scale_dropdown = QComboBox(self)
		self.comparison_fft_scale_dropdown.addItems(["Linear", "Log"])
		self.comparison_fft_scale_dropdown.setCurrentText(self.comparison_fft_scale)
		self.comparison_fft_scale_dropdown.setEnabled(False)
		self.comparison_fft_scale_dropdown.currentTextChanged.connect(self.updateComparisonFFTSettings)

		# row 1
		controlsLayout.addWidget(channelLabel, 0, 0)
		controlsLayout.addWidget(self.experimental_channel_dropdown, 0, 1)

		controlsLayout.addWidget(directionLabel, 0, 2)
		controlsLayout.addWidget(self.experimental_direction_dropdown, 0, 3)

		# row 2
		controlsLayout.addWidget(levelingLabel, 1, 0)
		controlsLayout.addWidget(self.experimental_leveling_dropdown, 1, 1)

		controlsLayout.addWidget(lineFlattenLabel, 1, 2)
		controlsLayout.addWidget(self.experimental_line_flatten_dropdown, 1, 3)

		# row 3
		controlsLayout.addWidget(fftWindowLabel, 2, 0)
		controlsLayout.addWidget(self.comparison_fft_window_dropdown, 2, 1)

		controlsLayout.addWidget(fftScaleLabel, 2, 2)
		controlsLayout.addWidget(self.comparison_fft_scale_dropdown, 2, 3)

		# let the dropdown columns take the available width
		controlsLayout.setColumnStretch(1, 1)
		controlsLayout.setColumnStretch(3, 1)

		layout.addWidget(description)
		layout.addLayout(fileButtonLayout)
		layout.addWidget(self.experimental_status_label)
		layout.addSpacing(4)
		layout.addLayout(controlsLayout)
		layout.addStretch(1)

		groupBox.setLayout(layout)

		return groupBox

	def chooseExperimentalFile(self):
		filePath, _ = QFileDialog.getOpenFileName(
			self,
			"Import experimental STM data",
			os.getcwd(),
			"STM data files (*.sxm *.gwy *.txt *.csv);;"
			"Nanonis SXM files (*.sxm);;"
			"Gwyddion files (*.gwy);;"
			"Anfatec parameter files (*.txt);;"
			"ASCII image matrices (*.txt *.csv)"
		)

		if filePath == "":
			return

		self.loadExperimentalFile(filePath)

	def promptASCIICalibration(self, filePath, shape, calibration):
		"""
		ask the user for any missing physical calibration information
		before loading an ascii image into the comparison mode
		"""

		ny, nx = shape

		dialog = QDialog(self)
		dialog.setWindowTitle("ASCII image calibration")
		dialog.setMinimumWidth(360)

		layout = QVBoxLayout(dialog)

		description = QLabel(f"{os.path.basename(filePath)}\n{nx} x {ny} pixels\n\nEnter the physical calibration of the original image.")
		description.setWordWrap(True)
		layout.addWidget(description)

		form = QFormLayout()

		widthInput = QLineEdit(dialog)
		heightInput = QLineEdit(dialog)

		widthInput.setPlaceholderText("Required")
		heightInput.setPlaceholderText("Required")

		# prefill the fields if the header contains physical scan dimensions
		if calibration["width_nm"] is not None:
			widthInput.setText(str(calibration["width_nm"]))

		if calibration["height_nm"] is not None:
			heightInput.setText(str(calibration["height_nm"]))

		form.addRow("Scan width (nm):", widthInput)
		form.addRow("Scan height (nm):", heightInput)

		# allow a custom unit since the matrix may represent something other
		# than topography or current
		unitInput = QComboBox(dialog)
		unitInput.setEditable(True)
		unitInput.addItems(["m", "nm", "pm", "Å", "µm", "A", "nA", "pA", "V", "mV", "S", "nS", "a.u.", "1"])

		if calibration["value_unit"] is None:
			unitInput.setCurrentIndex(-1)
			unitInput.lineEdit().setPlaceholderText("Select or enter a unit")
		else:
			unitInput.setCurrentText(calibration["value_unit"])

		form.addRow("Value unit:", unitInput)

		channelInput = QLineEdit(calibration["channel"] or "", dialog)
		channelInput.setPlaceholderText("Image")
		form.addRow("Channel:", channelInput)

		directionInput = QComboBox(dialog)
		directionInput.addItems(["unspecified", "forward", "backward"])
		directionInput.setCurrentText(calibration["direction"] or "unspecified")
		form.addRow("Scan direction:", directionInput)

		# the first stored row is not necessarily the top of an ascii image
		# leave the orientation unselected unless the header specifies it
		rowInput = QComboBox(dialog)
		rowInput.addItem("Select orientation", None)
		rowInput.addItem("Top of image", "top")
		rowInput.addItem("Bottom of image", "bottom")

		if calibration["first_row"] is not None:
			rowInput.setCurrentIndex(rowInput.findData(calibration["first_row"]))

		form.addRow("First stored row:", rowInput)

		layout.addLayout(form)

		buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, dialog)
		buttons.button(QDialogButtonBox.Ok).setText("Import")
		layout.addWidget(buttons)

		result = None

		def acceptCalibration():
			nonlocal result

			try:
				width = float(widthInput.text())
				height = float(heightInput.text())

				if not np.all(np.isfinite([width, height])) or min(width, height) <= 0:
					raise ValueError()

			except ValueError:
				QMessageBox.warning(dialog, "Invalid scan dimensions", "Enter a finite positive width and height in nm.")
				return

			unit = unitInput.currentText().strip()
			firstRow = rowInput.currentData()

			if not unit:
				QMessageBox.warning(dialog, "Missing value unit", "Specify the image value unit or select a.u. for arbitrary units.")
				return

			if firstRow not in ("top", "bottom"):
				QMessageBox.warning(dialog, "Missing orientation", "Select whether the first stored row is the top or bottom of the image.")
				return

			result = {"width_nm": width, "height_nm": height, "value_unit": unit,
					  "channel": channelInput.text().strip() or "Image",
					  "direction": directionInput.currentText(), "first_row": firstRow}

			dialog.accept()

		buttons.accepted.connect(acceptCalibration)
		buttons.rejected.connect(dialog.reject)

		dialog.exec()

		return result

	def loadExperimentalFile(self, filePath):
		if not filePath:
			return False

		if not filePath.lower().endswith((".sxm", ".gwy", ".txt", ".csv")):
			QMessageBox.warning(
				self,
				"Unsupported file",
				"PyAtoms supports Nanonis SXM, Gwyddion GWY, Anfatec TXT and ASCII TXT/CSV image matrices."
			)
			return False

		try:
			try:
				experimentalData = ExperimentalData(filePath)

			except ASCIICalibrationRequired as pending:
				calibration = self.promptASCIICalibration(filePath, pending.data.shape, pending.calibration)

				if calibration is None:
					return False

				# use the matrix that was already parsed before showing the dialog
				experimentalData = ExperimentalData(filePath, ascii_calibration=calibration, ascii_matrix=(pending.data, pending.metadata))

			# the topography channel is usually Z for Nanonis and Topo for Anfatec
			if "Z" in experimentalData.channels:
				channel = "Z"
			elif experimentalData.file_format == "anfatec" and "Topo" in experimentalData.channels:
				channel = "Topo"
			else:
				channel = experimentalData.channels[0]

			availableDirections = experimentalData.get_available_directions(channel)

			if not availableDirections:
				raise ValueError("No scan directions are available for the selected channel.")

			if "forward" in availableDirections:
				direction = "forward"
			else:
				direction = availableDirections[0]

			experimentalData.load_channel(channel, direction)

		except Exception as error:
			QMessageBox.critical(
				self,
				"Experimental data import error",
				"The experimental file could not be loaded.\n\n" + str(error)
			)
			return False

		self.experimental_data = experimentalData
		self.experimental_file_path = filePath

		# start with the full view whenever a new scan is imported
		self._experimental_view_key = None

		# populate the dropdowns without triggering their callbacks while they are being filled
		self.experimental_channel_dropdown.blockSignals(True)
		self.experimental_direction_dropdown.blockSignals(True)

		self.experimental_channel_dropdown.clear()
		self.experimental_channel_dropdown.addItems(experimentalData.channels)
		self.experimental_channel_dropdown.setCurrentText(channel)

		self.experimental_direction_dropdown.clear()
		self.experimental_direction_dropdown.addItems(availableDirections)
		self.experimental_direction_dropdown.setCurrentText(direction)

		self.experimental_channel_dropdown.blockSignals(False)
		self.experimental_direction_dropdown.blockSignals(False)

		self.experimental_channel_dropdown.setEnabled(True)
		self.experimental_direction_dropdown.setEnabled(True)

		self.experimental_leveling_dropdown.blockSignals(True)
		self.experimental_line_flatten_dropdown.blockSignals(True)

		self.experimental_leveling_dropdown.setCurrentText("None")
		self.experimental_line_flatten_dropdown.setCurrentText("None")

		self.experimental_leveling_dropdown.blockSignals(False)
		self.experimental_line_flatten_dropdown.blockSignals(False)

		self.experimental_leveling_dropdown.setEnabled(True)
		self.experimental_line_flatten_dropdown.setEnabled(True)
		self.comparison_fft_window_dropdown.setEnabled(True)
		self.comparison_fft_scale_dropdown.setEnabled(True)

		if hasattr(self, "filter_target_dropdown"):
			self.filter_target_label.show()
			self.filter_target_dropdown.show()
			self.filter_target_dropdown.setEnabled(True)

		self.experimental_status_label.setText(
			f"{experimentalData.file_name}\n"
			f"{experimentalData.nx} x {experimentalData.ny} pixels    "
			f"{experimentalData.x_range_nm:.3f} x {experimentalData.y_range_nm:.3f} nm"
		)

		self.experimental_status_label.setToolTip(filePath)
		self.experimental_clear_btn.setEnabled(True)

		self.comparison_mode = True

		if hasattr(self, "simulation_plot_tabs"):
			self.simulation_plot_tabs.setCurrentIndex(0)
			self.simulation_plot_tabs.show()

		self.updateExperimentalPlot()
		self.plotAtoms()

		return True

	def clearExperimentalFile(self):
		if self.experimental_data is None:
			return

		# close the xarray dataset if it has an open file handle
		try:
			self.experimental_data.dataset.close()
		except Exception:
			pass

		self.experimental_data = None
		self.experimental_file_path = None

		# reset file information
		self.experimental_status_label.setText("No experimental data loaded.")
		self.experimental_status_label.setToolTip("")

		# reset controls without triggering any callbacks
		self.experimental_channel_dropdown.blockSignals(True)
		self.experimental_direction_dropdown.blockSignals(True)
		self.experimental_leveling_dropdown.blockSignals(True)
		self.experimental_line_flatten_dropdown.blockSignals(True)

		self.experimental_channel_dropdown.clear()
		self.experimental_direction_dropdown.clear()

		self.experimental_leveling_dropdown.setCurrentText("None")
		self.experimental_line_flatten_dropdown.setCurrentText("None")

		self.experimental_channel_dropdown.blockSignals(False)
		self.experimental_direction_dropdown.blockSignals(False)
		self.experimental_leveling_dropdown.blockSignals(False)
		self.experimental_line_flatten_dropdown.blockSignals(False)

		self.experimental_channel_dropdown.setEnabled(False)
		self.experimental_direction_dropdown.setEnabled(False)
		self.experimental_leveling_dropdown.setEnabled(False)
		self.experimental_line_flatten_dropdown.setEnabled(False)
		self.comparison_fft_window_dropdown.setEnabled(False)
		self.comparison_fft_scale_dropdown.setEnabled(False)

		if hasattr(self, "filter_target_dropdown"):
			self.filter_target_dropdown.blockSignals(True)
			self.filter_target_dropdown.setCurrentText("Simulation")
			self.filter_target_dropdown.setEnabled(False)
			self.filter_target_dropdown.blockSignals(False)
			self.filter_target_label.hide()
			self.filter_target_dropdown.hide()

		self.filter_target = "Simulation"

		self.experimental_lowpass_enabled = False
		self.experimental_lowpass_sigma_nm = 0.0

		self.experimental_fft_complex = None
		self.experimental_fft_filtered_image = None
		self.experimental_fft_mask = None

		self.experimental_clear_btn.setEnabled(False)

		# remove old experimental plots
		if hasattr(self, "experimental_figure"):
			self.experimental_figure.clear()

		if hasattr(self, "experimental_fft_figure"):
			self.experimental_fft_figure.clear()

		if hasattr(self, "experimental_canvas"):
			self.experimental_canvas.draw_idle()

		if hasattr(self, "experimental_fft_canvas"):
			self.experimental_fft_canvas.draw_idle()

		# return to the normal simulation only view
		if hasattr(self, "experimental_plot_widget"):
			self.experimental_plot_widget.hide()

		self.comparison_mode = False

		if hasattr(self, "simulation_plot_tabs"):
			self.simulation_plot_tabs.hide()

		self.plotAtoms()

	def updateComparisonFFTSettings(self):
		self.comparison_fft_window = self.comparison_fft_window_dropdown.currentText()
		self.comparison_fft_scale = self.comparison_fft_scale_dropdown.currentText()

		if self.experimental_data is not None:
			self.updateExperimentalPlot()

		if self.comparison_mode:
			self.plotAtoms()

	def updateExperimentalSelection(self):
		if self.experimental_data is None:
			return

		channel = self.experimental_channel_dropdown.currentText()
		direction = self.experimental_direction_dropdown.currentText()

		if channel == "":
			return

		availableDirections = self.experimental_data.get_available_directions(channel)

		if not availableDirections:
			return

		# keep the current direction if the new channel has it, otherwise pick an available one
		if direction not in availableDirections:
			direction = "forward" if "forward" in availableDirections else availableDirections[0]

		leveling = self.experimental_leveling_dropdown.currentText()
		lineFlattening = self.experimental_line_flatten_dropdown.currentText()

		try:
			self.experimental_data.load_channel(channel, direction)
			self.experimental_data.apply_processing(leveling, lineFlattening)

		except Exception as error:
			QMessageBox.critical(
				self,
				"Experimental data error",
				"The selected experimental data could not be loaded.\n\n" + str(error)
			)
			return

		finally:
			# keep both dropdowns consistent with the loaded data without triggering another update
			loadedChannel = self.experimental_data.channel
			loadedDirection = self.experimental_data.direction

			self.experimental_channel_dropdown.blockSignals(True)
			self.experimental_direction_dropdown.blockSignals(True)

			try:
				self.experimental_channel_dropdown.setCurrentText(loadedChannel)

				self.experimental_direction_dropdown.clear()
				self.experimental_direction_dropdown.addItems(self.experimental_data.get_available_directions(loadedChannel))
				self.experimental_direction_dropdown.setCurrentText(loadedDirection)

			finally:
				self.experimental_channel_dropdown.blockSignals(False)
				self.experimental_direction_dropdown.blockSignals(False)

		# update the scan dimensions in case the new channel has a different resolution
		self.experimental_status_label.setText(
			f"{self.experimental_data.file_name}\n"
			f"{self.experimental_data.nx} x {self.experimental_data.ny} pixels    "
			f"{self.experimental_data.x_range_nm:.3f} x {self.experimental_data.y_range_nm:.3f} nm"
		)

		self.updateExperimentalPlot()
		self.refreshExperimentalLineProfileData()

	def updateExperimentalProcessing(self):
		if self.experimental_data is None:
			return

		leveling = self.experimental_leveling_dropdown.currentText()
		lineFlattening = self.experimental_line_flatten_dropdown.currentText()

		if leveling == "" or lineFlattening == "":
			return

		try:
			self.experimental_data.apply_processing(leveling, lineFlattening)

		except Exception as error:
			QMessageBox.critical(
				self,
				"Experimental processing error",
				"The experimental data could not be processed.\n\n" + str(error)
			)
			return

		self.updateExperimentalPlot()
		self.refreshExperimentalLineProfileData()

	def initExperimentalMatplotlibFig(self):
		groupBox = QGroupBox("Experimental")

		# creating a Vertical Box layout for storing widgets
		mainLayout = QVBoxLayout()

		# tabs for switching between the experimental real-space image and FFT
		self.experimental_plot_tabs = QTabBar(self)
		self.experimental_plot_tabs.addTab("Real space")
		self.experimental_plot_tabs.addTab("FFT")
		self.experimental_plot_tabs.setCurrentIndex(0)

		# center the tabs above the plot
		tabLayout = QHBoxLayout()
		tabLayout.addStretch(1)
		tabLayout.addWidget(self.experimental_plot_tabs)
		tabLayout.addStretch(1)

		mainLayout.addLayout(tabLayout)

		# stack the two experimental plot pages so only one is visible at a time
		self.experimental_plot_stack = QStackedWidget(self)

		# real-space tab
		realSpacePage = QWidget()
		realSpaceLayout = QVBoxLayout(realSpacePage)
		realSpaceLayout.setContentsMargins(0, 0, 0, 0)

		self.experimental_figure = plt.Figure(figsize=(5, 5))
		self.experimental_canvas = FigureCanvas(self.experimental_figure)
		self.experimental_toolbar = NavigationToolbar(self.experimental_canvas, realSpacePage)

		realSpaceLayout.addWidget(self.experimental_toolbar)
		realSpaceLayout.addWidget(self.experimental_canvas)

		# FFT tab
		fftPage = QWidget()
		fftLayout = QVBoxLayout(fftPage)
		fftLayout.setContentsMargins(0, 0, 0, 0)

		self.experimental_fft_figure = plt.Figure(figsize=(5, 5))
		self.experimental_fft_canvas = FigureCanvas(self.experimental_fft_figure)
		self.experimental_fft_toolbar = NavigationToolbar(self.experimental_fft_canvas, fftPage)

		fftLayout.addWidget(self.experimental_fft_toolbar)
		fftLayout.addWidget(self.experimental_fft_canvas)

		self.experimental_plot_stack.addWidget(realSpacePage)
		self.experimental_plot_stack.addWidget(fftPage)

		self.experimental_plot_tabs.currentChanged.connect(
			self.experimental_plot_stack.setCurrentIndex
		)

		mainLayout.addWidget(self.experimental_plot_stack)

		groupBox.setLayout(mainLayout)

		self.experimental_plot_widget = groupBox

		return groupBox

	def calculateComparisonFFTDisplay(self, image, dx, dy):
		image = np.asarray(image, dtype=float)

		ny, nx = image.shape

		# replace invalid pixels and remove the DC offset
		finiteMask = np.isfinite(image)

		if np.any(finiteMask):
			imageMean = np.mean(image[finiteMask])
			fftInput = np.nan_to_num(
				image - imageMean,
				nan=0.0,
				posinf=0.0,
				neginf=0.0
			)
		else:
			fftInput = np.zeros_like(image)

		# optionally reduce edge discontinuities before taking the FFT
		if self.comparison_fft_window == "Hann":
			windowX = np.hanning(nx)
			windowY = np.hanning(ny)
			window2D = np.outer(windowY, windowX)

			fftInput = fftInput * window2D

		elif self.comparison_fft_window != "None":
			raise ValueError(
				f"Unknown FFT window: {self.comparison_fft_window}"
			)

		fftComplex = np.fft.fftshift(np.fft.fft2(fftInput))
		fftMagnitude = np.abs(fftComplex)

		# choose the FFT display scale
		if self.comparison_fft_scale == "Log":
			fftScaled = np.log1p(fftMagnitude)

		elif self.comparison_fft_scale == "Linear":
			fftScaled = fftMagnitude

		else:
			raise ValueError(
				f"Unknown FFT scale: {self.comparison_fft_scale}"
			)

		# use robust display normalization so a few intense Fourier components
		# do not hide weaker reciprocal-space features
		displayMin = np.percentile(fftScaled, 70.0)
		displayMax = np.percentile(fftScaled, 99.9)

		if displayMax > displayMin:
			fftDisplay = (fftScaled - displayMin) / (displayMax - displayMin)
			fftDisplay = np.clip(fftDisplay, 0.0, 1.0)
		else:
			fftDisplay = np.zeros_like(fftScaled)

		# physical reciprocal-space coordinates
		kx = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(nx, d=dx))
		ky = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(ny, d=dy))

		dkx = abs(kx[1] - kx[0])
		dky = abs(ky[1] - ky[0])

		fftExtent = [
			kx[0] - dkx / 2,
			kx[-1] + dkx / 2,
			ky[0] - dky / 2,
			ky[-1] + dky / 2
		]

		return fftDisplay, fftExtent

	def getExperimentalDisplayImage(self):
		if self.experimental_data is None:
			return None

		if self.experimental_data.processed is None:
			return None

		image = np.asarray(self.experimental_data.processed, dtype=float)

		if not self.experimental_lowpass_enabled:
			return image

		sigmaNm = float(self.experimental_lowpass_sigma_nm)

		if sigmaNm <= 0:
			return image

		xCoords = np.asarray(self.experimental_data.x_display_nm, dtype=float)

		yCoords = np.asarray(self.experimental_data.y_display_nm, dtype=float)

		if len(xCoords) < 2 or len(yCoords) < 2:
			return image

		dx = abs(float(np.mean(np.diff(xCoords))))
		dy = abs(float(np.mean(np.diff(yCoords))))

		if dx <= 0 or dy <= 0:
			return image

		# same physical Gaussian width in both directions BUT converted independently to the native experimental pixel grid
		sigmaX = sigmaNm / dx
		sigmaY = sigmaNm / dy

		finiteMask = np.isfinite(image)

		# the normal case: no missing pixels!
		if np.all(finiteMask):
			return gaussian_filter(
				image,
				sigma=(sigmaY, sigmaX),
				mode="mirror"
			)

		# handle missing pixels without allowing NaNs to infect the whole filtered image
		values = np.nan_to_num(
			image,
			nan=0.0,
			posinf=0.0,
			neginf=0.0
		)

		weights = finiteMask.astype(float)

		filteredValues = gaussian_filter(
			values,
			sigma=(sigmaY, sigmaX),
			mode="mirror"
		)

		filteredWeights = gaussian_filter(
			weights,
			sigma=(sigmaY, sigmaX),
			mode="mirror"
		)

		filteredImage = np.full(
			image.shape,
			np.nan,
			dtype=float
		)

		validMask = filteredWeights > 1e-12

		filteredImage[validMask] = (
			filteredValues[validMask]
			/ filteredWeights[validMask]
		)

		return filteredImage


	def updateExperimentalPlot(self):
		if self.experimental_data is None:
			return

		if self.experimental_data.processed is None:
			return

		if not hasattr(self, "experimental_figure"):
			return

		image = self.getExperimentalDisplayImage()

		if image is None:
			return

		# save the current view before clearing the figures
		view_key = (image.shape, tuple(self.experimental_data.get_extent()))

		real_limits = None
		fft_limits = None

		# only keep the bounds if we're still working on the same image grid
		if getattr(self, "_experimental_view_key", None) == view_key:

			if getattr(self, "experimental_ax", None) in self.experimental_figure.axes:
				real_limits = (self.experimental_ax.get_xlim(), self.experimental_ax.get_ylim())

			if getattr(self, "experimental_fft_ax", None) in self.experimental_fft_figure.axes:
				fft_limits = (self.experimental_fft_ax.get_xlim(), self.experimental_fft_ax.get_ylim())

		# check whether the user manually changed the colorbar limits
		real_clim = None
		fft_clim = None

		if getattr(self, "_experimental_view_key", None) == view_key:

			if getattr(self, "_experimental_contrast_channel", None) == self.experimental_data.channel:
				current_clim = self.experimental_image_plot.get_clim()

				if current_clim != getattr(self, "_experimental_auto_clim", None):
					real_clim = current_clim

			if getattr(self, "_experimental_fft_vmax", None) == self.vmax_fft:
				current_clim = self.experimental_fft_plot.get_clim()

				if current_clim != getattr(self, "_experimental_fft_auto_clim", None):
					fft_clim = current_clim

		# real-space image
		self.experimental_figure.clear()

		self.experimental_ax = self.experimental_figure.add_subplot(111)

		self.experimental_image_plot = self.experimental_ax.imshow(
			image,
			cmap=self.colormap_RS,
			extent=self.experimental_data.get_extent(),
			origin="lower",
			aspect="equal"
		)

		self.experimental_ax.set_xlabel("x (nm)")
		self.experimental_ax.set_ylabel("y (nm)")

		self.experimental_ax.set_title(
			f"{self.experimental_data.channel} - {self.experimental_data.direction}"
		)

		self.experimental_ax.grid(False)

		realColorbar = self.experimental_figure.colorbar(
			self.experimental_image_plot,
			ax=self.experimental_ax,
			fraction=0.046,
			pad=0.04
		)

		realColorbar.ax.tick_params(width=0.5)

		# FFT
		self.experimental_fft_figure.clear()
		self.experimental_fft_ax = self.experimental_fft_figure.add_subplot(111)

		ny, nx = image.shape

		# calculate the FFT using the shared comparison display settings
		dx = abs(float(np.mean(np.diff(self.experimental_data.x_nm))))
		dy = abs(float(np.mean(np.diff(self.experimental_data.y_nm))))

		fftDisplay, fftExtent = self.calculateComparisonFFTDisplay(
			image,
			dx,
			dy
		)

		self.experimental_fft_plot = self.experimental_fft_ax.imshow(
			fftDisplay,
			cmap=self.colormap_FFT,
			extent=fftExtent,
			origin="lower",
			aspect="equal",
			vmin=0.0,
			vmax=self.vmax_fft
		)

		self.experimental_fft_ax.set_xlabel("$k_x$ (nm⁻¹)")
		self.experimental_fft_ax.set_ylabel("$k_y$ (nm⁻¹)")
		self.experimental_fft_ax.set_title("FFT")
		self.experimental_fft_ax.grid(False)

		fftColorbar = self.experimental_fft_figure.colorbar(
			self.experimental_fft_plot,
			ax=self.experimental_fft_ax,
			fraction=0.046,
			pad=0.04
		)

		fftColorbar.ax.tick_params(width=0.5)

		# keep track of the automatic limits before restoring any manual changes
		self._experimental_auto_clim = self.experimental_image_plot.get_clim()
		self._experimental_fft_auto_clim = self.experimental_fft_plot.get_clim()
		self._experimental_contrast_channel = self.experimental_data.channel
		self._experimental_fft_vmax = self.vmax_fft

		if real_clim is not None:
			self.experimental_image_plot.set_clim(*real_clim)

		if fft_clim is not None:
			self.experimental_fft_plot.set_clim(*fft_clim)

		# show the experimental low-pass filter width in reciprocal space
		if (
			self.experimental_lowpass_enabled
			and self.experimental_lowpass_sigma_nm != 0
		):
			sigma_k = 1/self.experimental_lowpass_sigma_nm # The width of gaussian in k-space
			circ_k = plt.Circle(
				(0,0),
				sigma_k*np.sqrt(2*np.log(2)),
				fill=False,
				color='red'
			)
			self.experimental_fft_ax.add_artist(circ_k)

		# redraw any stored 2D FFT selections on the experimental FFT
		self.drawExperimentalFFTSelections()

		self.redrawExperimentalLineProfiles()

		# reset the toolbar history since we just made new axes
		self.experimental_toolbar.update()
		self.experimental_fft_toolbar.update()

		# save the full image bounds so the home button still works
		self.experimental_toolbar.push_current()
		self.experimental_fft_toolbar.push_current()

		# restore the zoom from before the image was updated
		if real_limits is not None:
			self.experimental_ax.set_xlim(real_limits[0])
			self.experimental_ax.set_ylim(real_limits[1])
			self.experimental_toolbar.push_current()

		if fft_limits is not None:
			self.experimental_fft_ax.set_xlim(fft_limits[0])
			self.experimental_fft_ax.set_ylim(fft_limits[1])
			self.experimental_fft_toolbar.push_current()

		self._experimental_view_key = view_key

		self.experimental_canvas.draw_idle()
		self.experimental_fft_canvas.draw_idle()

		# recreate the interactive selector after rebuilding the experimental FFT axes
		if self.fft_filter_enabled:
			self.createExperimentalFFTSelector()

		# rebuild the experimental FFT filter after the experimental image changes
		if hasattr(self, "filter_tabs") and self.filter_tabs.currentIndex() == 1:
			self.buildFFTMask()

			if self.fft_filter_display != "Original":
				self.updateFFTFilteredImage()

		if hasattr(self, "experimental_plot_widget"):
			self.experimental_plot_widget.show()

	def initImageParameters(self):
		groupBox = QGroupBox("Image parameters")

		self.image_tabs = QTabWidget(self)

		self.image_tab = QWidget(self)
		self.drift_tab = QWidget(self)

		self.image_tabs.addTab(self.image_tab, "Basic")
		self.image_tabs.addTab(self.drift_tab, "Drift")

		vlayout = QVBoxLayout(self)

		# Pixels
		self.pix_res_label = QLabel("Real resolution: " + "       %.3f nm/pix"  % (self.realResolution) +
		 "\nK-space resolution: " + "%.3f nm⁻¹/pix"  % (self.kResolution), self)

		hbox0 = QHBoxLayout(self)
		hbox0.addWidget(self.pix_res_label)

		vlayout.addLayout(hbox0)
		vlayout.setSpacing(3) # To reduce the spacing (vertical?) between the widgets. saves so much space

		# Pixels
		self.pix_label = QLabel("Pixels:")
		self.pix_label.setToolTip("Create a square (pix x pix) image")
		self.pix_input = QLineEdit(self)
		self.pix_input.returnPressed.connect(self.updatePix) # Connect this intput dialog whenever the enter/return button is pressed
		## !!!! use # .editingFinished.connect instead of .returnPressed.connect because it detects when enter/tab is pressed or if you click on a different widget in the gui. then it'll update
		## From https://doc.qt.io/qt-6/qlineedit.html#editingFinished
		# self.pix_input.editingFinished.connect(self.updatePix) # nvm it doesnt work correctly
		self.pix_input.setPlaceholderText(str(self.pix))
		self.pix_input.setFixedWidth(70)
		self.pix_input.setToolTip("Create a square (pix x pix) image")

		self.pix_btn = QPushButton("Go", self) # Create a QPushButton so users can press enter and/or click this button to update!
		self.pix_btn.clicked.connect(self.updatePix)
		self.pix_btn.setAutoDefault(False)

		# Define label to display the value of the slider next to the textbox
		self.pix_SliderLabel = QLabel(" pix", self)
		# self.pix_SliderLabel.setAlignment(Qt.AlignCenter | Qt.AlignVCenter)
		self.pix_SliderLabel.setMinimumWidth(30)

		hbox = QHBoxLayout(self)
		hbox.addWidget(self.pix_label)
		hbox.addWidget(self.pix_input)
		hbox.addWidget(self.pix_SliderLabel)
		hbox.addWidget(self.pix_btn)

		vlayout.addLayout(hbox)
		vlayout.setSpacing(3) # To reduce the spacing (vertical?) between the widgets. saves so much space


		# Length of image
		self.length_Label = QLabel("Image length, L: ")
		self.length_Label.setToolTip("Length of image in nanometers")
		self.L_input = QLineEdit(self)
		self.L_input.returnPressed.connect(self.updateL) # Connect this intput dialog whenever the enter/return button is pressed
		# self.L_input.returnPressed.connect(self.update_vt) # Connect to update_vt function to calculate the new estimate time of STM image bc it depends on the length of image
		self.L_input.setPlaceholderText(str(self.L))
		self.L_input.setFixedWidth(70)
		self.L_input.setToolTip("Length of image in nanometers")

		# Literally just creates the little label next to the text box that says the units
		self.L_Label = QLabel(" nm", self) # Display the corrected value. only up to 2 decimal pts
		# self.L_Label.setAlignment(Qt.AlignCenter | Qt.AlignVCenter)
		self.L_Label.setMinimumWidth(30)

		self.L_btn = QPushButton("Go", self) # Create a QPushButton so users can press enter and/or click this button to update! connect to the same update function!
		self.L_btn.clicked.connect(self.updateL)
		self.L_btn.setAutoDefault(False)

		hbox2 = QHBoxLayout(self)
		hbox2.addWidget(self.length_Label)
		hbox2.addWidget(self.L_input)
		hbox2.addWidget(self.L_Label)
		hbox2.addWidget(self.L_btn)

		vlayout.addLayout(hbox2)



		# Image twist angle theta
		self.theta_label = QLabel("Scan angle, \u03b8:")
		self.theta_label.setToolTip("Rotates the entire image by the input offset angle")
		self.theta_im_input = QLineEdit(self)
		self.theta_im_input.returnPressed.connect(self.updateTheta) # Connect this intput dialog whenever the enter/return button is pressed
		self.theta_im_input.setPlaceholderText(str(self.theta_im))
		self.theta_im_input.setFixedWidth(70)
		self.theta_im_input.setToolTip("Rotates the entire image by the input offset angle")

		# Literally just creates the little label next to the text box that says the units
		self.thetaLabel = QLabel('deg', self)
		# self.thetaLabel.setAlignment(Qt.AlignCenter | Qt.AlignVCenter) # Idk what this does
		self.thetaLabel.setMinimumWidth(30)

		self.theta_btn = QPushButton("Go", self) # Create a QPushButton so users can press enter and/or click this button to update! connect to the same update function!
		self.theta_btn.clicked.connect(self.updateTheta)
		self.theta_btn.setAutoDefault(False)

		# Place the text box and display value text next to each other horizontally
		hbox3 = QHBoxLayout()
		hbox3.addWidget(self.theta_label)
		hbox3.addWidget(self.theta_im_input)
		# hbox3.addSpacing(10)
		hbox3.addWidget(self.thetaLabel)
		hbox3.addWidget(self.theta_btn)

		vlayout.addLayout(hbox3) # Add the widgets and value text to the groupbox

				# Center or image offset
		self.center_label = QLabel("Image offset:")
		self.center_label.setToolTip("x,y distance (nm) to offset the center of the image. Default is no offset: 0,0")
		self.center_input = QLineEdit(self)
		self.center_input.returnPressed.connect(self.updateCenter) # Connect this input dialog whenever the enter/return button is pressed
		## !!!! use # .editingFinished.connect instead of .returnPressed.connect because it detects when enter/tab is pressed or if you click on a different widget in the gui. then it'll update
		## From https://doc.qt.io/qt-6/qlineedit.html#editingFinished
		# self.pix_input.editingFinished.connect(self.updatePix) # nvm it doesnt work correctly
		self.center_input.setPlaceholderText(str(self.center))
		self.center_input.setFixedWidth(70)
		self.center_input.setToolTip("Input the offset (nm, nm) for the image. Default is (0,0)")

		self.center_btn = QPushButton("Go", self) # Create a QPushButton so users can press enter and/or click this button to update!
		self.center_btn.clicked.connect(self.updateCenter)
		self.center_btn.setAutoDefault(False)

		# Define label to display the value of the slider next to the textbox
		self.center_SliderLabel = QLabel(" nm", self)
		# self.pix_SliderLabel.setAlignment(Qt.AlignCenter | Qt.AlignVCenter)
		self.center_SliderLabel.setMinimumWidth(30)

		hbox4 = QHBoxLayout(self)
		hbox4.addWidget(self.center_label)
		hbox4.addWidget(self.center_input)
		hbox4.addWidget(self.center_SliderLabel)
		hbox4.addWidget(self.center_btn)

		vlayout.addLayout(hbox4)
		vlayout.setSpacing(3) # To reduce the spacing (vertical?) between the widgets. saves so much space

		self.image_tab.setLayout(vlayout)

		drift_layout = QVBoxLayout(self)
		drift_layout.setAlignment(Qt.AlignTop)
		drift_layout.addWidget(self.initDriftParameters())
		self.drift_tab.setLayout(drift_layout)

		main_layout = QVBoxLayout(self)
		main_layout.setContentsMargins(4, 4, 4, 4)

		main_layout.addWidget(self.image_tabs)

		groupBox.setLayout(main_layout)

		return groupBox

	def updatePix(self):

		# if self.pix_input.hasFocus(): # to only try updating if you are clicked on/typing in the pix_input box. bc otherwise, if you put an invalid input, error messages keep popping up even after you click away from it.. its annoying.. jk it doesnt work :( onnly if you press enter it works, not if you do tab / click away)
		try: 	# I used eval() instead of float() in case an input is a mathematical expression like '3.2-1.9'
				# https://stackoverflow.com/questions/9383740/what-does-pythons-eval-do
			# Checking for errors in the input before assigning self.pix to the input, to avoid the program crashing if input is complex number/typo
			pix_temp = eval(self.pix_input.text())

			# validate before changing self.pix so bad inputs dont mess up the current image
			if isinstance(pix_temp, (bool, np.bool_)) or not isinstance(pix_temp, (int, float, np.integer, np.floating)):
				raise ValueError
			elif not np.isfinite(pix_temp) or not 2 <= pix_temp < 8192 or pix_temp != int(pix_temp):
				raise ValueError
			else:
				self.pix = int(pix_temp)
				self.pix_SliderLabel.setText(' pix')
				self.pix_input.setPlaceholderText(str(self.pix))
				self.updateSigma()
				self.update_calc()
				self.update_map_calc()
				self.plotAtoms()
				self.updateResolutions()
				self.harry_counter += 1
				self.updateHarryCounter()
		except:
			# try/except to handle errors in case the input is a string, so it doesnt just crash, instead it pops up an error window
			# https://www.w3schools.com/python/python_try_except.asp
			# Pop up button syntax: https://pythonprogramminglanguage.com/pyqt5-message-box/
			self.pix_error = QMessageBox()
			self.pix_error.setWindowTitle("Error")
			# if self.pix >= 8192:
			# self.pix_error.setText('Number of pixels exceeds 8192. Please enter a smaller number.')
			# else:
			self.pix_error.setText("Type in a whole number or numerical expression between 2 and 8191.")

			self.pix_error.setInformativeText("Your input for pix is: " +  str(self.pix_input.text()))
			self.pix_error.setIcon(QMessageBox.Warning)
			self.pix_error.setStandardButtons(QMessageBox.Retry)
			x = self.pix_error.exec()

	def updateL(self):
		try: 	# I used eval() instead of float() in case an input is a mathematical expression like '3.2-1.9'
				# https://stackoverflow.com/questions/9383740/what-does-pythons-eval-do

			# Checking for errors in the input before assigning self.L to the input, to avoid the program crashing if input is complex number/typo
			L_temp = eval(self.L_input.text())

			# make sure the image length is positive and finite before updating it
			if isinstance(L_temp, (bool, np.bool_)) or not isinstance(L_temp, (int, float, np.integer, np.floating)):
				raise ValueError
			elif not np.isfinite(L_temp) or not 0 < L_temp < 8192:
				raise ValueError
			else:
				self.L = float(L_temp)
				self.L_input.setPlaceholderText(str(self.L))
				self.L_Label.setText(' nm')
				self.updateSigma()
				self.update_calc()
				self.update_map_calc()
				self.plotAtoms()
				self.updateResolutions()
				self.harry_counter += 1
				self.updateHarryCounter()
		except:
			# try/except to handle errors in case the input is a string, so it doesnt just crash, instead it pops up an error window
			# https://www.w3schools.com/python/python_try_except.asp
			# Pop up button syntax: https://pythonprogramminglanguage.com/pyqt5-message-box/
			self.L_error = QMessageBox()
			self.L_error.setWindowTitle("Error")
			self.L_error.setText("Type in a positive number or numerical expression smaller than 8192 nm.")
			self.L_error.setInformativeText("Your input for L is: " +  str(self.L_input.text()))
			self.L_error.setIcon(QMessageBox.Warning)
			self.L_error.setStandardButtons(QMessageBox.Retry)
			x = self.L_error.exec()

	def updateResolutions(self):
		self.realResolution = self.L/(self.pix-1)
		self.kResolution = 2*pi/(self.pix*self.realResolution)
		self.pix_res_label.setText("Real resolution: " + "       %.3f nm/pix"  % (self.realResolution) +
		 "\nK-space resolution: " + "%.3f nm⁻¹/pix"  % (self.kResolution))

	def updateTheta(self):
		try:
			self.theta_im = eval(self.theta_im_input.text())
			# self.thetaLabel.adjustSize()
			self.theta_im_input.setPlaceholderText(str(self.theta_im))
			self.plotAtoms()
			self.harry_counter += 1
			self.updateHarryCounter()
		except:
			self.theta_im_error = QMessageBox()
			self.theta_im_error.setWindowTitle("Error")
			self.theta_im_error.setText("Type in a number or numerical expression")
			self.theta_im_error.setInformativeText("Your input for theta_im is: " +  str(self.theta_im_input.text()))
			self.theta_im_error.setIcon(QMessageBox.Warning)
			self.theta_im_error.setStandardButtons(QMessageBox.Retry)
			x = self.theta_im_error.exec()

	def updateCenter(self):
		try: 	# I used eval() instead of float() in case an input is a mathematical expression like '3.2-1.9'
				# https://stackoverflow.com/questions/9383740/what-does-pythons-eval-do
			# Checking for errors in the input before assigning self.center to the input, to avoid the program crashing if input is complex number/typo
			center_temp = eval(self.center_input.text())
			if len(center_temp) !=2:
				raise ValueError
			elif type(center_temp) == complex:
				raise ValueError
			else:
				self.center = eval(self.center_input.text())
				self.center_SliderLabel.setText(' nm')
				self.center_input.setPlaceholderText(str(self.center))
				self.update_calc()
				self.update_map_calc()
				self.plotAtoms()
				self.harry_counter += 1
				self.updateHarryCounter()
		except:
			# try/except to handle errors in case the input is incorrect format, so it doesnt just crash, instead it pops up an error window
			# https://www.w3schools.com/python/python_try_except.asp
			# Pop up button syntax: https://pythonprogramminglanguage.com/pyqt5-message-box/

			self.center_error = QMessageBox()
			self.center_error.setWindowTitle("Error")
			self.center_error.setText("Type in a valid pair of real numbers separated by a single comma, e.g. 5.4,-1.2.")

			self.center_error.setInformativeText("Your input for center is: " +  str(self.center_input.text()))
			self.center_error.setIcon(QMessageBox.Warning)
			self.center_error.setStandardButtons(QMessageBox.Retry)
			x = self.center_error.exec()

	def initMoireBtn(self):
		groupBox = QGroupBox("Number of lattices and multilayer model")
		groupBox.setToolTip("Choose whether to create a moir\u00e9/superlattice pattern with two or three lattices, or plot only a single lattice")

		self.noMoire = QRadioButton("Single")
		self.noMoire.setToolTip("Create a single lattice using Lattice 1 parameters")
		self.yesMoire = QRadioButton("Bilayer")
		self.yesMoire.setToolTip("Create a bilayer moir\u00e9 lattice")
		self.trilayer = QRadioButton("Trilayer")
		self.trilayer.setToolTip("Create a trilayer moir\u00e9 lattice")

		self.noMoire.setChecked(True) # Default value is no moire lattice. plot only 1 lattice


		## IMPORTANTTTT: have to connect all buttons to the SAME update__button function so theyll be like mutually exclusive.
		## so if you click one, it means the others are set to false, etc. this is defined in the updating moire btn function
		self.yesMoire.toggled.connect(self.updateMoireBtn)
		self.noMoire.toggled.connect(self.updateMoireBtn)
		self.trilayer.toggled.connect(self.updateMoireBtn)

		# Create QButtonGroup to be mutually exclusive  buttons, from https://www.programcreek.com/python/example/108083/PyQt5.QtWidgets.QButtonGroup
		self.moire_btn_group = QButtonGroup(self)
		self.moire_btn_group.addButton(self.noMoire)
		self.moire_btn_group.addButton(self.yesMoire)
		self.moire_btn_group.addButton(self.trilayer)

		self.SimpleMode_btn = QRadioButton("Simple")
		self.SimpleMode_btn.setChecked(True)
		self.SimpleMode_btn.setToolTip("Moiré simple mode: Relative sum of lattices and product of lattices")

		# Create vt input text box
		self.eta_input = QLineEdit(self)
		self.eta_input.returnPressed.connect(self.update_eta) # Connect this intput dialog whenever the enter/return button is pressed
		self.eta_input.setPlaceholderText(str(self.eta))
		self.eta_input.setFixedWidth(60)
		self.eta_input.setToolTip("\u03b7*(Z1*Z2) + (1-\u03b7)*(Z1+Z2)\nPick a value between 0 and 1 for \u03b7")

		self.eta_btn = QPushButton("Go", self) # Create a QPushButton so users can press enter and/or click this button to update!
		self.eta_btn.clicked.connect(self.update_eta)
		self.eta_btn.setAutoDefault(False)

		# Define label to display the value of the slider next to the textbox
		self.eta_label = QLabel("0 \u2264 \u03B7 \u2264 1:", self)

		self.LogMode_btn = QRadioButton("Log")
		self.LogMode_btn.setChecked(False)
		self.LogMode_btn.setToolTip("Moiré log mode: log of sum of lattices with layer-dependence")

		# Create vt input text box
		self.xi_input = QLineEdit(self)
		self.xi_input.returnPressed.connect(self.update_xi) # Connect this intput dialog whenever the enter/return button is pressed
		self.xi_input.setPlaceholderText(str(self.xi))
		self.xi_input.setFixedWidth(60)
		self.xi_input.setToolTip("log(Z1 + Z2*e^{-\u03be}) \nPick a value between 0 and 10 for \u03be")

		self.xi_btn = QPushButton("Go", self) # Create a QPushButton so users can press enter and/or click this button to update!
		self.xi_btn.clicked.connect(self.update_xi)
		self.xi_btn.setAutoDefault(False)

		# Define label to display the value of the slider next to the textbox
		self.xi_label = QLabel("0 \u2264 \u03BE \u2264 10:", self)

		self.SimpleMode_btn.toggled.connect(self.updateModeBtn)
		self.LogMode_btn.toggled.connect(self.updateModeBtn)

		# Create QButtonGroup to be mutually exclusive  buttons, from https://www.programcreek.com/python/example/108083/PyQt5.QtWidgets.QButtonGroup
		self.mode_btn_group = QButtonGroup(self)
		self.mode_btn_group.addButton(self.SimpleMode_btn)
		self.mode_btn_group.addButton(self.LogMode_btn)

		hbox = QHBoxLayout()
		hbox.addWidget(self.noMoire)
		hbox.addWidget(self.yesMoire)
		hbox.addWidget(self.trilayer)

		vlayout = QVBoxLayout()
		vlayout.setContentsMargins(10, 10, 10, 10)
		vlayout.setSpacing(4)

		# Single / Bilayer / Trilayer
		vlayout.addLayout(hbox)

		# use the available vertical space
		vlayout.addStretch(1)

		# Simple mode
		hlayout1 = QHBoxLayout()
		hlayout1.addWidget(self.SimpleMode_btn)
		hlayout1.addWidget(self.eta_label)
		hlayout1.addWidget(self.eta_input)
		hlayout1.addWidget(self.eta_btn)

		vlayout.addLayout(hlayout1)

		# use the available vertical space
		vlayout.addStretch(1)

		# Log mode
		hlayout2 = QHBoxLayout()
		hlayout2.addWidget(self.LogMode_btn)
		hlayout2.addWidget(self.xi_label)
		hlayout2.addWidget(self.xi_input)
		hlayout2.addWidget(self.xi_btn)

		vlayout.addLayout(hlayout2)

		groupBox.setLayout(vlayout)
		# groupBox.setLayout(hbox)
		# groupBox.setContentsMargins(0,0,0,0) # Sets the left , top , right , and bottom margins to use around the layout.

		return groupBox

	def updateMoireBtn(self):
		radio_btn = self.sender()
		if radio_btn.isChecked():
			if radio_btn.text() == "Bilayer":
				self.moireBtn = "Bilayer"
			elif radio_btn.text() == "Single":
				self.moireBtn = "Single"
			elif radio_btn.text() == "Trilayer":
				self.moireBtn = "Trilayer"
			# Update the plot every time user changes the button choice

			self.updateMoireCalcLayerVisibility()
		try:
			self.plotAtoms()
			self.harry_counter += 0.5 # because for radio buttons, it runs the code twice for some reason. so add a TOTAL of 1 each time the user changes the radio btn
			self.updateHarryCounter()
		except:
			self.moire_btn_error = QMessageBox()
			self.moire_btn_error.setWindowTitle("Error")
			self.moire_btn_error.setText("Check all text line inputs.")
			self.moire_btn_error.setInformativeText("There may be a typo somewhere.")
			self.moire_btn_error.setIcon(QMessageBox.Warning)
			self.moire_btn_error.setStandardButtons(QMessageBox.Retry)
			x = self.moire_btn_error.exec()

	def updateModeBtn(self):
		radio_btn = self.sender()
		if radio_btn.isChecked():
			if radio_btn.text() == "Simple":
				self.modeBtn = "Simple"
			elif radio_btn.text() == "Log":
				self.modeBtn = "Log"
			# Update the plot every time user changes the button choice
		try:
			self.plotAtoms()
			self.harry_counter += 0.5 # because for radio buttons, it runs the code twice for some reason. so add a TOTAL of 1 each time the user changes the radio btn
			self.updateHarryCounter()
		except:
			self.mode_btn_error = QMessageBox()
			self.mode_btn_error.setWindowTitle("Error")
			self.mode_btn_error.setText("Check all text line inputs.")
			self.mode_btn_error.setInformativeText("There may be a typo somewhere.")
			self.mode_btn_error.setIcon(QMessageBox.Warning)
			self.mode_btn_error.setStandardButtons(QMessageBox.Retry)
			x = self.mode_btn_error.exec()

	def initTimeEstimatorTabs(self):
		"""
		combine both time estimators into one tabbed widget

		the group-box title changes with the selected tab!
		"""

		groupBox = QGroupBox("SPM image time estimator")

		layout = QVBoxLayout()
		layout.setContentsMargins(4, 4, 4, 4)
		layout.setSpacing(2)

		self.time_estimator_tabs = QTabWidget()
		self.time_estimator_tabs.setContentsMargins(0, 0, 0, 0)

		topography_widget = self.initCalcWidget()
		map_widget = self.initMapCalcWidget()

		# remove each nested estimator's border and title spacing
		topography_widget.setTitle("")
		topography_widget.setStyleSheet(
			"QGroupBox { border: none; margin-top: 0px; }"
		)

		map_widget.setTitle("")
		map_widget.setStyleSheet(
			"QGroupBox { border: none; margin-top: 0px; }"
		)

		self.time_estimator_tabs.addTab(
			topography_widget,
			"Topography"
		)

		self.time_estimator_tabs.addTab(
			map_widget,
			"Spectroscopy map"
		)

		def updateEstimatorTitle(index):
			if index == 0:
				groupBox.setTitle("SPM image time estimator")
			else:
				groupBox.setTitle("Spectroscopy map time estimator")

		# update the outer group box title whenever we switch tabs
		# QTabWidget.currentChanged provides the new tab index, and
		# QGroupBox.setTitle changes the displayed group-box title:
		# https://doc.qt.io/qtforpython-6/PySide6/QtWidgets/QTabWidget.html
		# https://doc.qt.io/qtforpython-6/PySide6/QtWidgets/QGroupBox.html
		self.time_estimator_tabs.currentChanged.connect(
			updateEstimatorTitle
		)

		layout.addWidget(self.time_estimator_tabs)
		groupBox.setLayout(layout)

		return groupBox

	def initCalcWidget(self):
		groupBox = QGroupBox("SPM image time estimator")
		groupBox.setToolTip("Calculate estimated time to take STM topography")
		vlayout = QVBoxLayout(self)

		self.calc_topo_btn = QCheckBox("Calculate     ")
		self.calc_topo_btn.setChecked(False)
		self.calc_topo_btn.stateChanged.connect(self.update_calc)
		self.calc_topo_btn.setToolTip("Check to calculate")

		hbox = QHBoxLayout(self)
		hbox.addWidget(self.calc_topo_btn)

		vlayout = QVBoxLayout(self)
		vlayout.setAlignment(Qt.AlignTop)
		# vlayout.addLayout(hbox)

		# Create vt input text box
		self.vt_input = QLineEdit(self)
		self.vt_input.returnPressed.connect(self.update_vt) # Connect this intput dialog whenever the enter/return button is pressed
		# self.vt_input.returnPressed.connect(self.update_tps)
		self.vt_input.setPlaceholderText(str(self.vt))
		self.vt_input.setFixedWidth(60)

		self.vt_btn = QPushButton("Go", self) # Create a QPushButton so users can press enter and/or click this button to update!
		self.vt_btn.clicked.connect(self.update_vt)
		self.vt_btn.setAutoDefault(False)

		# Define label to display the value of the slider next to the textbox
		self.vt_label = QLabel("Tip speed: ", self)
		self.vt_label.setToolTip("Velocity of tip")
		# self.vt_label.setAlignment(Qt.AlignCenter | Qt.AlignVCenter)
		self.vt_label.setMinimumWidth(30)
		self.vt_nm_label = QLabel(" nm/s", self)
		# self.vt_nm_label.setAlignment(Qt.AlignCenter | Qt.AlignVCenter)
		self.vt_nm_label.setMinimumWidth(30)


		self.topo_eta_label = QLabel("Est. time: " + str(self.hrs) + 'h ' + str(self.mins) + 'min ' + str(self.sec) + 's')

		hbox.addWidget(self.topo_eta_label)


		hbox2 = QHBoxLayout(self)
		hbox2.addWidget(self.vt_label)
		hbox2.addWidget(self.vt_input)
		hbox2.addWidget(self.vt_nm_label)
		hbox2.addWidget(self.vt_btn)

		vlayout.addLayout(hbox)
		vlayout.addLayout(hbox2)

		vlayout.setSpacing(1)

		groupBox.setLayout(vlayout)

		return groupBox

	def update_calc(self):
		if (self.calc_topo_btn).isChecked():
			# Calculate the estimated time it will take to take an STM topograph image
			# with the given pix, L, velocity of tip scanner vt
			self.time_tot = (2 * self.pix * self.L) / self.vt # Total time in seconds

			self.hrs = int(self.time_tot // 3600)
			self.remain = self.time_tot - self.hrs*3600
			self.mins = int(self.remain // 60)
			self.sec = int(self.time_tot - (3600*self.hrs) - (60*self.mins))

			self.topo_eta_label.setText("Est. time: " + str(self.hrs) + 'h ' + str(self.mins) + 'min ' + str(self.sec) + 's')
		else:
			pass

	def update_vt(self):

		# if self.vt_input.hasFocus(): # commenting out bc it doesnt work like i wanted it to :(

		if self.calc_topo_btn.isChecked():
			try: 	# I used eval() instead of float() in case an input is a mathematical expression like '3.2-1.9'
					# https://stackoverflow.com/questions/9383740/what-does-pythons-eval-do
				self.vt = eval(self.vt_input.text())
				self.vt_input.setPlaceholderText(str(self.vt))

				self.update_calc()
				self.update_map_calc()
				self.harry_counter += 1
				self.updateHarryCounter()

			except:
				# try/except to handle errors in case the input is a string, so it doesnt just crash, instead it pops up an error window
				# https://www.w3schools.com/python/python_try_except.asp
				# Pop up button syntax: https://pythonprogramminglanguage.com/pyqt5-message-box/
				self.vt_error = QMessageBox()
				self.vt_error.setWindowTitle("Error")
				self.vt_error.setText("Type in a number or numerical expression.")
				self.vt_error.setInformativeText("Your input for vt is: " +  str(self.vt_input.text()))
				self.vt_error.setIcon(QMessageBox.Warning)
				self.vt_error.setStandardButtons(QMessageBox.Retry)
				x = self.vt_error.exec()
		else:
			pass

	def initMapCalcWidget(self):
		groupBox = QGroupBox("Spectroscopy map time estimator")
		groupBox.setToolTip("Calculate estimated time to take spectroscopy map")
		vlayout = QVBoxLayout(self)

		self.calc_map_btn = QCheckBox("Calculate     ")
		self.calc_map_btn.setChecked(False)
		self.calc_map_btn.stateChanged.connect(self.update_map_calc)
		self.calc_map_btn.setToolTip("Check to calculate")

		hbox = QHBoxLayout(self)
		hbox.addWidget(self.calc_map_btn)

		vlayout = QVBoxLayout(self)
		vlayout.setAlignment(Qt.AlignTop)
		# vlayout.addLayout(hbox)

		# Create tps (time per spectra) input text box
		self.tps_input = QLineEdit(self)
		self.tps_input.returnPressed.connect(self.update_tps) # Connect this intput dialog whenever the enter/return button is pressed
		self.tps_input.setPlaceholderText(str(self.tps))
		self.tps_input.setFixedWidth(40)

		self.tps_btn = QPushButton("Go", self) # Create a QPushButton so users can press enter and/or click this button to update!
		self.tps_btn.clicked.connect(self.update_tps)
		self.tps_btn.setAutoDefault(False)

		# Define label to display the value of the slider next to the textbox
		self.tps_label = QLabel("Time per\nspectra: ", self)
		self.tps_label.setToolTip("Time per spectra")

		self.tps_label.setMinimumWidth(30)
		self.tps_s_label = QLabel(" s", self)

		self.tps_s_label.setMinimumWidth(30)

		self.map_eta_label = QLabel("Est. time: " + str(self.days_map) + 'd' + str(self.hrs_map) + 'h' + str(self.mins_map) + 'm')

		hbox.addWidget(self.map_eta_label)


		hbox2 = QHBoxLayout(self)
		hbox2.addWidget(self.tps_label)
		hbox2.addWidget(self.tps_input)
		hbox2.addWidget(self.tps_s_label)
		hbox2.addWidget(self.tps_btn)

		vlayout.addLayout(hbox)
		vlayout.addLayout(hbox2)

		vlayout.setSpacing(3)

		groupBox.setLayout(vlayout)

		return groupBox

	def initMoireCalcWidget(self):
		"""
		Create the moire calculator with separate tabs for
		forward and inverse calculations.
		"""

		groupBox = QGroupBox("Moiré calculator")
		groupBox.setToolTip("Calculate properties of a moiré pattern")

		main_layout = QVBoxLayout()
		self.moire_calc_tabs = QTabWidget()

		# forward calculation tab
		forward_widget = QWidget()
		forward_layout = QGridLayout()

		self.moire_forward_layout = forward_layout

		# create labels for layers 1 and 2
		lattice1_label = QLabel("Layer 1 lattice constant:")
		lattice2_label = QLabel("Layer 2 lattice constant:")
		twist12_label = QLabel("Relative twist angle θ₁₂:")

		# store the wavelength label and unit so mixed pairs can hide them
		self.moire12_label = QLabel("Moiré wavelength λ₁₂:")
		self.moire12_unit = QLabel("nm")

		# create labels used only in trilayer mode
		self.moire_lattice3_label = QLabel("Layer 3 lattice constant:")
		self.moire_twist23_label = QLabel("Relative twist angle θ₂₃:")
		self.moire23_label = QLabel("Moiré wavelength λ₂₃:")
		self.moire_twist13_label = QLabel("Relative twist angle θ₁₃:")
		self.moire13_label = QLabel("Moiré wavelength λ₁₃:")

		# create the forward-calculator display boxes
		self.moire_lattice1_display = QLineEdit()
		self.moire_lattice2_display = QLineEdit()
		self.moire_twist12_display = QLineEdit()
		self.moire_wavelength12_display = QLineEdit()

		self.moire_lattice3_display = QLineEdit()
		self.moire_twist23_display = QLineEdit()
		self.moire_wavelength23_display = QLineEdit()
		self.moire_twist13_display = QLineEdit()
		self.moire_wavelength13_display = QLineEdit()

		# display the current layer values
		self.moire_lattice1_display.setText(str(self.a))
		self.moire_lattice2_display.setText(str(self.b))
		self.moire_twist12_display.setText(str(self.theta_tw))

		self.moire_lattice3_display.setText(str(self.c))
		self.moire_twist23_display.setText(str(self.theta_tw2))

		# calculate the initial layer 1-2 wavelength
		wavelength12 = calculateMoireWavelength(self.a, self.b, self.theta_tw)

		if np.isinf(wavelength12):
			self.moire_wavelength12_display.setText("∞")
		else:
			self.moire_wavelength12_display.setText(f"{wavelength12:.3f}")

		# calculate the initial layer 2-3 wavelength
		wavelength23 = calculateMoireWavelength(self.b, self.c, self.theta_tw2)

		if np.isinf(wavelength23):
			self.moire_wavelength23_display.setText("∞")
		else:
			self.moire_wavelength23_display.setText(f"{wavelength23:.3f}")

		# calculate the initial layer 1-3 angle and wavelength
		theta13 = self.theta_tw + self.theta_tw2
		self.moire_twist13_display.setText(f"{theta13:.3f}")

		wavelength13 = calculateMoireWavelength(self.a, self.c, theta13)

		if np.isinf(wavelength13):
			self.moire_wavelength13_display.setText("∞")
		else:
			self.moire_wavelength13_display.setText(f"{wavelength13:.3f}")

		# make all forward-calculator boxes read-only
		self.moire_lattice1_display.setReadOnly(True)
		self.moire_lattice2_display.setReadOnly(True)
		self.moire_twist12_display.setReadOnly(True)
		self.moire_wavelength12_display.setReadOnly(True)

		self.moire_lattice3_display.setReadOnly(True)
		self.moire_twist23_display.setReadOnly(True)
		self.moire_wavelength23_display.setReadOnly(True)
		self.moire_twist13_display.setReadOnly(True)
		self.moire_wavelength13_display.setReadOnly(True)

		# keep the display boxes compact
		self.moire_lattice1_display.setFixedWidth(70)
		self.moire_lattice2_display.setFixedWidth(70)
		self.moire_twist12_display.setFixedWidth(70)
		self.moire_wavelength12_display.setFixedWidth(70)

		self.moire_lattice3_display.setFixedWidth(70)
		self.moire_twist23_display.setFixedWidth(70)
		self.moire_wavelength23_display.setFixedWidth(70)
		self.moire_twist13_display.setFixedWidth(70)
		self.moire_wavelength13_display.setFixedWidth(70)

		# add the unit labels
		lattice1_unit = QLabel("nm")
		lattice2_unit = QLabel("nm")
		twist12_unit = QLabel("°")

		self.moire_lattice3_unit = QLabel("nm")
		self.moire_twist23_unit = QLabel("°")
		self.moire23_unit = QLabel("nm")
		self.moire_twist13_unit = QLabel("°")
		self.moire13_unit = QLabel("nm")

		# add the rows corresponding to layers 1 and 2
		forward_layout.addWidget(lattice1_label, 0, 0)
		forward_layout.addWidget(self.moire_lattice1_display, 0, 1)
		forward_layout.addWidget(lattice1_unit, 0, 2)

		forward_layout.addWidget(lattice2_label, 1, 0)
		forward_layout.addWidget(self.moire_lattice2_display, 1, 1)
		forward_layout.addWidget(lattice2_unit, 1, 2)

		forward_layout.addWidget(twist12_label, 2, 0)
		forward_layout.addWidget(self.moire_twist12_display, 2, 1)
		forward_layout.addWidget(twist12_unit, 2, 2)

		forward_layout.addWidget(self.moire12_label, 3, 0)
		forward_layout.addWidget(self.moire_wavelength12_display, 3, 1)
		forward_layout.addWidget(self.moire12_unit, 3, 2)

		# add the trilayer rows

		# column 3 is an expandable gap b etween the two groups
		forward_layout.setColumnStretch(3, 1)

		# layer 3
		forward_layout.addWidget(self.moire_lattice3_label, 0, 4)
		forward_layout.addWidget(self.moire_lattice3_display, 0, 5)
		forward_layout.addWidget(self.moire_lattice3_unit, 0, 6)

		forward_layout.addWidget(self.moire_twist23_label, 1, 4)
		forward_layout.addWidget(self.moire_twist23_display, 1, 5)
		forward_layout.addWidget(self.moire_twist23_unit, 1, 6)

		forward_layout.addWidget(self.moire23_label, 2, 4)
		forward_layout.addWidget(self.moire_wavelength23_display, 2, 5)
		forward_layout.addWidget(self.moire23_unit, 2, 6)

		forward_layout.addWidget(self.moire_twist13_label, 3, 4)
		forward_layout.addWidget(self.moire_twist13_display, 3, 5)
		forward_layout.addWidget(self.moire_twist13_unit, 3, 6)

		forward_layout.addWidget(self.moire13_label, 4, 4)
		forward_layout.addWidget(self.moire_wavelength13_display, 4, 5)
		forward_layout.addWidget(self.moire13_unit, 4, 6)

		# show the longest moire components for a mixed square/hexagonal pair
		self.mixed_moire_components_label = QLabel()
		self.mixed_moire_components_label.setWordWrap(True)
		self.mixed_moire_components_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
		self.mixed_moire_components_label.hide()

		forward_layout.addWidget(self.mixed_moire_components_label, 5, 0, 1, 7)

		forward_widget.setLayout(forward_layout)

		# inverse calculation tab
		inverse_widget = QWidget()
		inverse_layout = QGridLayout()

		# choose which layer pair the calculation uses
		inverse_pair_label = QLabel("Layer pair:")

		self.inverse_pair_selector = QComboBox()
		self.inverse_pair_selector.addItems(["Layers 1–2", "Layers 2–3", "Layers 1–3"])
		self.inverse_pair_selector.currentIndexChanged.connect(self.updateInverseMoirePair)

		# create labels
		self.inverse_lattice1_label = QLabel("Layer 1 lattice constant:")
		self.inverse_lattice2_label = QLabel("Layer 2 lattice constant:")
		self.inverse_twist12_label = QLabel("Relative twist angle θ₁₂:")
		self.inverse_moire12_label = QLabel("Moiré wavelength λ₁₂:")

		# create editable input boxes
		self.inverse_lattice1_input = QLineEdit()
		self.inverse_lattice2_input = QLineEdit()
		self.inverse_twist12_input = QLineEdit()
		self.inverse_moire12_input = QLineEdit()

		# pressing enter in any input runs the calculation
		self.inverse_lattice1_input.returnPressed.connect(self.findMissingMoireValue)
		self.inverse_lattice2_input.returnPressed.connect(self.findMissingMoireValue)
		self.inverse_twist12_input.returnPressed.connect(self.findMissingMoireValue)
		self.inverse_moire12_input.returnPressed.connect(self.findMissingMoireValue)

		# keep the boxes compact
		self.inverse_lattice1_input.setFixedWidth(70)
		self.inverse_lattice2_input.setFixedWidth(70)
		self.inverse_twist12_input.setFixedWidth(70)
		self.inverse_moire12_input.setFixedWidth(70)

		# show that one field should be left empty
		self.inverse_lattice1_input.setPlaceholderText("blank")
		self.inverse_lattice2_input.setPlaceholderText("blank")
		self.inverse_twist12_input.setPlaceholderText("blank")
		self.inverse_moire12_input.setPlaceholderText("blank")

		# create unit labels
		inverse_lattice1_unit = QLabel("nm")
		inverse_lattice2_unit = QLabel("nm")
		inverse_twist12_unit = QLabel("°")
		inverse_moire12_unit = QLabel("nm")

		# store the last unambiguous result
		self.moire_result_name = None
		self.moire_result_value = None

		# create the calculation buttons
		self.inverse_calculate_button = QPushButton("Calculate missing value")
		self.inverse_calculate_button.clicked.connect(self.findMissingMoireValue)

		self.inverse_apply_button = QPushButton("Apply result")
		self.inverse_apply_button.setEnabled(False)
		self.inverse_apply_button.clicked.connect(self.applyMoireResult)

		# create the status and explanation labels
		self.inverse_status_label = QLabel("Enter three values and leave one blank.")
		self.inverse_status_label.setWordWrap(True)

		inverse_note = QLabel("Apply result to copy completed values to the main lattice settings.")
		inverse_note.setWordWrap(True)

		# add the layer-pair selector
		inverse_layout.addWidget(inverse_pair_label, 0, 0)
		inverse_layout.addWidget(self.inverse_pair_selector, 0, 1, 1, 2)

		# add the inverse-calculator input rows
		inverse_layout.addWidget(self.inverse_lattice1_label, 1, 0)
		inverse_layout.addWidget(self.inverse_lattice1_input, 1, 1)
		inverse_layout.addWidget(inverse_lattice1_unit, 1, 2)

		inverse_layout.addWidget(self.inverse_lattice2_label, 2, 0)
		inverse_layout.addWidget(self.inverse_lattice2_input, 2, 1)
		inverse_layout.addWidget(inverse_lattice2_unit, 2, 2)

		inverse_layout.addWidget(self.inverse_twist12_label, 3, 0)
		inverse_layout.addWidget(self.inverse_twist12_input, 3, 1)
		inverse_layout.addWidget(inverse_twist12_unit, 3, 2)

		inverse_layout.addWidget(self.inverse_moire12_label, 4, 0)
		inverse_layout.addWidget(self.inverse_moire12_input, 4, 1)
		inverse_layout.addWidget(inverse_moire12_unit, 4, 2)

		# right side: calculation controls and messages
		actionsWidget = QWidget()

		actionsLayout = QVBoxLayout(actionsWidget)
		actionsLayout.setContentsMargins(12, 0, 0, 0)
		actionsLayout.setSpacing(6)
		actionsLayout.setAlignment(Qt.AlignTop)

		actionsLayout.addWidget(self.inverse_calculate_button)
		actionsLayout.addWidget(self.inverse_apply_button)

		actionsLayout.addSpacing(6)
		actionsLayout.addWidget(self.inverse_status_label)
		actionsLayout.addWidget(inverse_note)

		# place the actions beside the input rows
		inverse_layout.addWidget(actionsWidget, 0, 3, 5, 1)

		# let the right side actions area use the spare horizontal space
		inverse_layout.setColumnStretch(0, 0)
		inverse_layout.setColumnStretch(1, 0)
		inverse_layout.setColumnStretch(2, 0)
		inverse_layout.setColumnStretch(3, 1)

		inverse_widget.setLayout(inverse_layout)

		# add both pages to the tab widget
		self.moire_calc_tabs.addTab(forward_widget, "Calculate wavelength")
		self.moire_calc_tabs.addTab(inverse_widget, "Solve missing value")

		self.moire_calc_tabs.currentChanged.connect(
			lambda index: QTimer.singleShot(0, self.updateMoireCalcTabHeight)
		)

		main_layout.addWidget(self.moire_calc_tabs)
		groupBox.setLayout(main_layout)

		# load the initial inverse-calculator pair
		self.updateInverseMoirePair()

		# set the initial row visibility and forward results
		self.updateMoireCalcLayerVisibility()
		self.updateMoireCalcDisplays()

		QTimer.singleShot(0, self.updateMoireCalcTabHeight)

		return groupBox

	def initLineProfileWidget(self):
		groupBox = QGroupBox("Line profile")

		mainLayout = QVBoxLayout()
		mainLayout.setContentsMargins(8, 8, 8, 8)
		mainLayout.setSpacing(8)
		mainLayout.setAlignment(Qt.AlignTop)

		controlsLayout = QHBoxLayout()
		controlsLayout.setSpacing(20)
		controlsLayout.setAlignment(Qt.AlignTop)

		# left side: description and line selection controls
		selectionWidget = QWidget()
		selectionLayout = QVBoxLayout(selectionWidget)
		selectionLayout.setContentsMargins(0, 0, 0, 0)
		selectionLayout.setSpacing(6)
		selectionLayout.setAlignment(Qt.AlignTop)

		description = QLabel(
			"Draw a line on the real-space image to extract "
			"the simulated signal along that path."
		)
		description.setWordWrap(True)
		description.setMaximumWidth(420)

		description.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)

		self.line_profile_select_btn = QPushButton(
			"Select line",
			self
		)
		self.line_profile_select_btn.setAutoDefault(False)
		self.line_profile_select_btn.clicked.connect(self.toggleLineProfileSelection)

		self.line_profile_delete_btn = QPushButton(
			"Delete selected",
			self
		)

		self.line_profile_delete_btn.setAutoDefault(False)
		self.line_profile_delete_btn.setEnabled(False)

		self.line_profile_delete_btn.clicked.connect(self.deleteSelectedLineProfile)

		self.line_profile_clear_btn = QPushButton("Clear all", self)

		self.line_profile_clear_btn.setAutoDefault(False)

		self.line_profile_clear_btn.clicked.connect(self.clearLineProfile)

		selectionButtons = QHBoxLayout()
		selectionButtons.addWidget(self.line_profile_select_btn)
		selectionButtons.addWidget(self.line_profile_delete_btn)
		selectionButtons.addWidget(self.line_profile_clear_btn)

		hintLabel = QLabel(
			"Drag either endpoint to resize the profile. "
			"Drag the line itself to move the entire profile."
		)
		hintLabel.setWordWrap(True)
		hintLabel.setMaximumWidth(420)

		hintLabel.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)

		selectionLayout.addWidget(description)
		selectionLayout.addLayout(selectionButtons)
		selectionLayout.addWidget(hintLabel)

		# right side: width and output controls
		outputWidget = QWidget()
		outputLayout = QVBoxLayout(outputWidget)
		outputLayout.setContentsMargins(0, 0, 0, 0)
		outputLayout.setSpacing(6)
		outputLayout.setAlignment(Qt.AlignTop)

		widthLayout = QHBoxLayout()

		widthLabel = QLabel("Width:")

		self.line_profile_width_input = QSpinBox(self)
		self.line_profile_width_input.setRange(1, 99)
		self.line_profile_width_input.setValue(self.line_profile_width_pixels)
		self.line_profile_width_input.setSuffix(" px")
		self.line_profile_width_input.setFixedWidth(90)
		self.line_profile_width_input.valueChanged.connect(self.updateLineProfileWidth)

		self.line_profile_number_checkbox = QCheckBox("Number lines", self)
		self.line_profile_number_checkbox.setChecked(self.line_profile_show_numbers)
		self.line_profile_number_checkbox.toggled.connect(self.updateLineProfileNumberVisibility)

		widthLayout.addWidget(widthLabel)
		widthLayout.addWidget(self.line_profile_width_input)
		widthLayout.addSpacing(12)
		widthLayout.addWidget(self.line_profile_number_checkbox)
		widthLayout.addStretch(1)

		outputLayout.addLayout(widthLayout)

		self.line_profile_show_btn = QPushButton(
			"Show profile",
			self
		)
		self.line_profile_show_btn.setAutoDefault(False)
		self.line_profile_show_btn.setEnabled(False)
		self.line_profile_show_btn.clicked.connect(self.showLineProfile)

		self.line_profile_status_label = QLabel(
			"No line selected."
		)
		self.line_profile_status_label.setWordWrap(True)

		outputLayout.addWidget(self.line_profile_show_btn)
		outputLayout.addWidget(self.line_profile_status_label)

		# assemble the two sections
		mainLayout.addWidget(selectionWidget, 3)
		mainLayout.addWidget(outputWidget, 2)

		mainLayout.addLayout(controlsLayout)

		self.line_profile_table = QTableWidget(self)

		self.line_profile_table.setColumnCount(6)

		self.line_profile_table.setHorizontalHeaderLabels(
			[
			"n",
			"x₁",
			"y₁",
			"x₂",
			"y₂",
			"Width"
			]
		)

		self.line_profile_table.setRowCount(0)

		self.line_profile_table.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed)

		self.line_profile_table.setSelectionBehavior(QAbstractItemView.SelectRows)

		self.line_profile_table.setSelectionMode(QAbstractItemView.SingleSelection)

		self.line_profile_table.verticalHeader().setVisible(False)

		self.line_profile_table.setMinimumHeight(110)
		self.line_profile_table.setMaximumHeight(130)

		self.line_profile_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)

		self.line_profile_table.cellClicked.connect(self.onLineProfileTableClicked)

		self.line_profile_table.itemChanged.connect(self.onLineProfileTableEdited)

		mainLayout.addWidget(self.line_profile_table)

		groupBox.setLayout(mainLayout)

		return groupBox

	def updateLineProfileNumberVisibility(self, checked):
		self.line_profile_show_numbers = bool(checked)

		for profile in self.line_profiles:
			labelArtist = profile.get("label_artist")

			if labelArtist is not None:
				labelArtist.set_visible(self.line_profile_show_numbers)


		# also cover the currently active artist in case it has not been stored yet
		if self.line_profile_label_artist is not None:
			self.line_profile_label_artist.set_visible(self.line_profile_show_numbers)

		self.redrawExperimentalLineProfiles()

		self.canvas.draw_idle()

	def prepareNewLineProfile(self):
		# save the currently active profile before starting anotehr one
		if(self.line_profile_start is not None and self.line_profile_end is not None):
			self.syncActiveLineProfile()

		# leave the old artists on the plot BUT detach the single-profile editing state from them
		self.line_profile_start = None
		self.line_profile_end = None

		self.line_profile_distance = None
		self.line_profile_values = None
		self.line_profile_source = None

		self.line_profile_experimental_distance = None
		self.line_profile_experimental_values = None
		self.line_profile_experimental_source = None
		self.line_profile_experimental_width_pixels = None

		self.line_profile_color = None

		self.line_profile_artist = None
		self.line_profile_start_artist = None
		self.line_profile_end_artist = None
		self.line_profile_label_artist = None

		self.active_line_profile_index = None

		self.line_profile_dragging_endpoint = None

		self.line_profile_drag_start_mouse = None
		self.line_profile_drag_start_start = None
		self.line_profile_drag_start_end = None

	def getSimulationCoordinates(self, numberPixels=None):
		# match the coordinate grid used by the lattice generators
		if numberPixels is None:
			numberPixels = self.pix

		spacing = self.L / (numberPixels - 1)

		return (np.arange(numberPixels, dtype=float) - numberPixels // 2) * spacing

	def getSimulationExtent(self):
		# imshow requires pixel boundaries, NOT centers
		coordinates = self.getSimulationCoordinates()
		spacing = self.L / (self.pix - 1)

		lower = coordinates[0] - spacing / 2
		upper = coordinates[-1] + spacing / 2

		return [lower, upper, lower, upper]

	def simulationPhysicalToPixel(self, values, numberPixels):
		#convert physical coords to fractional array indices
		spacing = self.L / (numberPixels - 1)

		return np.asarray(values, dtype=float) / spacing + numberPixels // 2

	def getLinkedLineProfileBounds(self):
		# bounds of the actual sim sample centers
		coordinates = self.getSimulationCoordinates()

		xMin = float(coordinates[0])
		xMax = float(coordinates[-1])
		yMin = float(coordinates[0])
		yMax = float(coordinates[-1])

		# in comparison mode, restrict the line to the area shared by sim and exp
		if self.comparison_mode and self.experimental_data is not None:
			xCoords = np.asarray(self.experimental_data.x_display_nm, dtype=float)
			yCoords = np.asarray(self.experimental_data.y_display_nm, dtype=float)

			if len(xCoords) < 2 or len(yCoords) < 2:
				return None

			expXMin = float(np.min(xCoords))
			expXMax = float(np.max(xCoords))
			expYMin = float(np.min(yCoords))
			expYMax = float(np.max(yCoords))

			xMin = max(xMin, expXMin)
			xMax = min(xMax, expXMax)

			yMin = max(yMin, expYMin)
			yMax = min(yMax, expYMax)

		if xMin >= xMax or yMin >= yMax:
			return None

		return xMin, xMax, yMin, yMax

	def toggleLineProfileSelection(self):
		if self.line_profile_selecting:
			self.stopLineProfileSelection()

			# remove the temporary graph curve if a new profile was cancelled
			if self.line_profile_plot_temp_line is not None:
				try:
					self.line_profile_plot_temp_line.remove()
				except Exception:
					pass

				self.line_profile_plot_temp_line = None

				self.updateOpenLineProfileLegend()

				if self.line_profile_plot_axis is not None:
					self.line_profile_plot_axis.relim()
					self.line_profile_plot_axis.autoscale_view()

				if self.line_profile_plot_canvas is not None:
					self.line_profile_plot_canvas.draw_idle()

			self.line_profile_status_label.setText("Selection cancelled.")

			return

		if not hasattr(self, "ax_real"):
			return

		# line profiles are real-space measurements
		if self.comparison_mode:
			if hasattr(self, "simulation_plot_tabs"):
				self.simulation_plot_tabs.setCurrentIndex(0)

			if hasattr(self, "experimental_plot_tabs"):
				self.experimental_plot_tabs.setCurrentIndex(0)

		# avoid fighting with Matplotlib pan/zoom on Simulation
		if hasattr(self, "toolbar") and self.toolbar.mode:
			self.line_profile_status_label.setText(
				"Turn off pan/zoom in the Simulation toolbar first."
			)

			return

		# also avoid fighting with pan or zoom on exp
		if (
			self.comparison_mode
			and hasattr(self, "experimental_toolbar")
			and self.experimental_toolbar.mode
		):
			self.line_profile_status_label.setText(
				"Turn off pan/zoom in the Experimental toolbar first."
			)

			return

		self.prepareNewLineProfile()

		self.line_profile_selecting = True
		self.line_profile_select_btn.setText("Cancel selection")

		if self.comparison_mode and self.experimental_data is not None:
			self.line_profile_status_label.setText(
				"Click and drag on either real-space image."
			)
		else:
			self.line_profile_status_label.setText(
				"Click and drag across the real-space image."
			)

		# sim canvas
		self.line_profile_press_cid = self.canvas.mpl_connect(
			"button_press_event",
			self.onLineProfilePress
		)

		self.line_profile_motion_cid = self.canvas.mpl_connect(
			"motion_notify_event",
			self.onLineProfileMotion
		)

		self.line_profile_release_cid = self.canvas.mpl_connect(
			"button_release_event",
			self.onLineProfileRelease
		)

		# exp canvas
		if (
			self.comparison_mode
			and self.experimental_data is not None
			and hasattr(self, "experimental_canvas")
		):
			self.experimental_line_profile_press_cid = (
				self.experimental_canvas.mpl_connect(
					"button_press_event",
					self.onLineProfilePress
				)
			)

			self.experimental_line_profile_motion_cid = (
				self.experimental_canvas.mpl_connect(
					"motion_notify_event",
					self.onLineProfileMotion
				)
			)

			self.experimental_line_profile_release_cid = (
				self.experimental_canvas.mpl_connect(
					"button_release_event",
					self.onLineProfileRelease
				)
			)

	def stopLineProfileSelection(self):
		self.line_profile_selecting = False
		self.line_profile_select_btn.setText("Select line")

		# simulation selection callbacks
		if self.line_profile_press_cid is not None:
			self.canvas.mpl_disconnect(self.line_profile_press_cid)
			self.line_profile_press_cid = None

		if self.line_profile_motion_cid is not None:
			self.canvas.mpl_disconnect(self.line_profile_motion_cid)
			self.line_profile_motion_cid = None

		if self.line_profile_release_cid is not None:
			self.canvas.mpl_disconnect(self.line_profile_release_cid)
			self.line_profile_release_cid = None

		# experimental selection callbacks
		if (
			self.experimental_line_profile_press_cid is not None
			and hasattr(self, "experimental_canvas")
		):
			self.experimental_canvas.mpl_disconnect(
				self.experimental_line_profile_press_cid
			)

			self.experimental_line_profile_press_cid = None

		if (
			self.experimental_line_profile_motion_cid is not None
			and hasattr(self, "experimental_canvas")
		):
			self.experimental_canvas.mpl_disconnect(
				self.experimental_line_profile_motion_cid
			)

			self.experimental_line_profile_motion_cid = None

		if (
			self.experimental_line_profile_release_cid is not None
			and hasattr(self, "experimental_canvas")
		):
			self.experimental_canvas.mpl_disconnect(
				self.experimental_line_profile_release_cid
			)

			self.experimental_line_profile_release_cid = None

		# remove simulation preview
		if self.line_profile_preview is not None:
			try:
				self.line_profile_preview.remove()
			except Exception:
				pass

			self.line_profile_preview = None

		# remove experimental preview
		if self.experimental_line_profile_preview is not None:
			try:
				self.experimental_line_profile_preview.remove()
			except Exception:
				pass

			self.experimental_line_profile_preview = None

		self.canvas.draw_idle()

		if hasattr(self, "experimental_canvas"):
			self.experimental_canvas.draw_idle()

	def onLineProfilePress(self, event):
		if not self.line_profile_selecting:
			return

		onSimulation = event.inaxes == self.ax_real

		onExperimental = (
			self.comparison_mode
			and self.experimental_data is not None
			and hasattr(self, "experimental_ax")
			and event.inaxes == self.experimental_ax
		)

		if not onSimulation and not onExperimental:
			return

		if event.button != 1:
			return

		if event.xdata is None or event.ydata is None:
			return

		x = float(event.xdata)
		y = float(event.ydata)

		bounds = self.getLinkedLineProfileBounds()

		if bounds is None:
			self.line_profile_status_label.setText(
				"Simulation and Experimental do not share a usable region."
			)
			return

		xMin, xMax, yMin, yMax = bounds

		if x < xMin or x > xMax or y < yMin or y > yMax:
			self.line_profile_status_label.setText(
				"Start the line inside the region shared by both images."
			)
			return

		self.line_profile_start = (x, y)

		if self.line_profile_color is None:
			self.line_profile_color = self.generateLineProfileColor()

		# remove old Simulation preview
		if self.line_profile_preview is not None:
			try:
				self.line_profile_preview.remove()
			except Exception:
				pass

			self.line_profile_preview = None

		# remove old Experimental preview
		if self.experimental_line_profile_preview is not None:
			try:
				self.experimental_line_profile_preview.remove()
			except Exception:
				pass

			self.experimental_line_profile_preview = None

		# always preview on Simulation
		self.line_profile_preview, = self.ax_real.plot(
			[x, x],
			[y, y],
			color=self.line_profile_color,
			linewidth=1.2,
			zorder=10
		)

		# and mirror the preview on Experimental
		if (
			self.comparison_mode
			and self.experimental_data is not None
			and hasattr(self, "experimental_ax")
		):
			self.experimental_line_profile_preview, = self.experimental_ax.plot(
				[x, x],
				[y, y],
				color=self.line_profile_color,
				linewidth=1.2,
				zorder=10
			)

		# if the profile graph is already open then draw a temporary curve
		if (
			self.line_profile_dialog is not None
			and self.line_profile_dialog.isVisible()
			and self.line_profile_plot_axis is not None
		):
			profileNumber = self.line_profile_next_number

			self.line_profile_plot_temp_line, = self.line_profile_plot_axis.plot(
				[],
				[],
				color=self.line_profile_color,
				linewidth=1.5,
				label=f"Profile {profileNumber}"
			)

			self.updateOpenLineProfileLegend()
			self.line_profile_plot_canvas.draw_idle()

		self.canvas.draw_idle()

		if hasattr(self, "experimental_canvas"):
			self.experimental_canvas.draw_idle()

	def onLineProfileMotion(self, event):
		if not self.line_profile_selecting:
			return

		if self.line_profile_start is None:
			return

		onSimulation = event.inaxes == self.ax_real

		onExperimental = (
			self.comparison_mode
			and self.experimental_data is not None
			and hasattr(self, "experimental_ax")
			and event.inaxes == self.experimental_ax
		)

		if not onSimulation and not onExperimental:
			return

		if event.xdata is None or event.ydata is None:
			return

		bounds = self.getLinkedLineProfileBounds()

		if bounds is None:
			return

		xMin, xMax, yMin, yMax = bounds

		x1, y1 = self.line_profile_start

		x2 = np.clip(float(event.xdata), xMin, xMax)
		y2 = np.clip(float(event.ydata), yMin, yMax)

		if self.line_profile_preview is not None:
			self.line_profile_preview.set_data(
				[x1, x2],
				[y1, y2]
			)

		if self.experimental_line_profile_preview is not None:
			self.experimental_line_profile_preview.set_data(
				[x1, x2],
				[y1, y2]
			)

		# temporarily use the drag endpoint to calculate both profiles live
		self.line_profile_end = (x2, y2)

		self.calculateLineProfile()
		self.calculateExperimentalLineProfile()

		if (
			self.line_profile_plot_temp_line is not None
			and self.line_profile_distance is not None
			and self.line_profile_values is not None
		):
			tempValues = self.line_profile_values

			if self.comparison_mode and self.experimental_data is not None:
				tempValues = self.normalizeLineProfileValues(tempValues)

			self.line_profile_plot_temp_line.set_data(
				self.line_profile_distance,
				tempValues
			)

			self.line_profile_plot_axis.relim()
			self.line_profile_plot_axis.autoscale_view()
			self.line_profile_plot_canvas.draw_idle()

		self.canvas.draw_idle()

		if hasattr(self, "experimental_canvas"):
			self.experimental_canvas.draw_idle()

	def onLineProfileRelease(self, event):
		if not self.line_profile_selecting:
			return

		if self.line_profile_start is None:
			return

		onSimulation = event.inaxes == self.ax_real

		onExperimental = (
			self.comparison_mode
			and self.experimental_data is not None
			and hasattr(self, "experimental_ax")
			and event.inaxes == self.experimental_ax
		)

		if not onSimulation and not onExperimental:
			return

		if event.xdata is None or event.ydata is None:
			return

		bounds = self.getLinkedLineProfileBounds()

		if bounds is None:
			return

		xMin, xMax, yMin, yMax = bounds

		x1, y1 = self.line_profile_start

		x2 = np.clip(float(event.xdata), xMin, xMax)
		y2 = np.clip(float(event.ydata), yMin, yMax)

		length = np.hypot(
			x2 - x1,
			y2 - y1
		)

		if length == 0:
			return

		self.line_profile_end = (x2, y2)

		self.stopLineProfileSelection()

		self.setLineProfileGeometry(
			self.line_profile_start,
			self.line_profile_end
		)

	def generateLineProfileColor(self):
		# sample the active real-space colormap
		try:
			cmap = plt.get_cmap(self.colormap_RS)
		except Exception:
			cmap = plt.get_cmap("viridis")

		cmapSamples = np.asarray(cmap(np.linspace(0.05, 0.95, 13)))[:, :3]

		# collect colors already assigned to profiles
		existingColors = []

		for profile in self.line_profiles:
			color = profile.get("color")

			if color is not None:
				existingColors.append(np.asarray(color, dtype=float))

		# golden-angle hue spacing gives a psuedo-random distribution of colors that is visually distinct
		goldenFraction = 0.618033988749895

		bestColor = None
		bestScore = -np.inf

		for index in range(48):
			hue = (0.07 + index * goldenFraction) % 1.0

			candidate = np.asarray(hsv_to_rgb([hue, 0.88, 0.96]), dtype=float)

			# prefer colors unlike the active colormap
			cmapDistances = np.linalg.norm(cmapSamples - candidate, axis=1)

			cmapScore = np.percentile(cmapDistances, 25)

			# also strongly prefer colors unlike existing profiles
			if len(existingColors) > 0:
				existingArray = np.asarray(existingColors)

				existingScore = np.min(np.linalg.norm(existingArray - candidate, axis=1))

			else:
				existingScore = 1.0

			score = cmapScore + 1.35 * existingScore

			if score > bestScore:
				bestScore = score
				bestColor = candidate

		if bestColor is None:
			bestColor = np.asarray([0.0, 1.0, 1.0])

		return tuple(float(value) for value in bestColor)

	def getLineProfileOutlineColor(self, startPoint, endPoint):
		try:
			Z_display = np.asarray(self.getFFTFilteredImage(), dtype=float)

			if Z_display.ndim != 2:
				return "white"

			ny, nx = Z_display.shape

			x1, y1 = startPoint
			x2, y2 = endPoint

			# sample points along the line
			xPhysical = np.linspace(x1, x2, 64)
			yPhysical = np.linspace(y1, y2, 64)

			xPixels = self.simulationPhysicalToPixel(xPhysical, nx)
			yPixels = self.simulationPhysicalToPixel(yPhysical, ny)

			sampledValues = map_coordinates(Z_display, [yPixels, xPixels], order=1, mode="nearest")

			# use the same normalization as the actual displayed image
			if hasattr(self, "real_space_plot") and self.real_space_plot is not None:
				normalizedValues = self.real_space_plot.norm(sampledValues)

			else:
				zMin = np.nanmin(Z_display)
				zMax = np.nanmax(Z_display)

				if zMax > zMin:
					normalizedValues = (sampledValues - zMin) / (zMax - zMin)

				else:
					normalizedValues = np.full(sampledValues.shape, 0.5)

			normalizedValues = np.asarray(normalizedValues, dtype=float)

			normalizedValues = np.nan_to_num(normalizedValues, nan=0.5, posinf=1.0, neginf=0.0)

			cmap = plt.get_cmap(self.colormap_RS)

			rgb = np.asarray(cmap(np.clip(normalizedValues, 0.0, 1.0)))[:, :3]

			# perceived luminance of the displayed background
			luminance = (0.2126 * rgb[:, 0] + 0.7152 * rgb[:, 1] + 0.0722 * rgb[:, 2])

			medianLuminance = np.median(luminance)

			if medianLuminance >= 0.5:
				return "black"

			return "white"

		except Exception:
			return "white"

	def getExperimentalLineProfileOutlineColor(self, startPoint, endPoint):
		try:
			if self.experimental_data is None:
				return "white"

			result = self.getExperimentalLineProfile(
				startPoint,
				endPoint,
				1
			)

			if result is None:
				return "white"

			_, sampledValues, _, _ = result

			sampledValues = np.asarray(sampledValues, dtype=float)

			finiteMask = np.isfinite(sampledValues)

			if not np.any(finiteMask):
				return "white"

			sampledValues = sampledValues[finiteMask]

			# use the same normalization as the displayed Experimental image
			if (
				hasattr(self, "experimental_image_plot")
				and self.experimental_image_plot is not None
			):
				normalizedValues = self.experimental_image_plot.norm(
					sampledValues
				)

			else:
				zMin = np.nanmin(sampledValues)
				zMax = np.nanmax(sampledValues)

				if zMax > zMin:
					normalizedValues = (
						sampledValues - zMin
					) / (
						zMax - zMin
					)

				else:
					normalizedValues = np.full(
						sampledValues.shape,
						0.5
					)

			normalizedValues = np.asarray(
				normalizedValues,
				dtype=float
			)

			normalizedValues = np.nan_to_num(
				normalizedValues,
				nan=0.5,
				posinf=1.0,
				neginf=0.0
			)

			cmap = plt.get_cmap(self.colormap_RS)

			rgb = np.asarray(
				cmap(
					np.clip(
						normalizedValues,
						0.0,
						1.0
					)
				)
			)[:, :3]

			luminance = (
				0.2126 * rgb[:, 0]
				+ 0.7152 * rgb[:, 1]
				+ 0.0722 * rgb[:, 2]
			)

			medianLuminance = np.median(luminance)

			if medianLuminance >= 0.5:
				return "black"

			return "white"

		except Exception:
			return "white"

	def updateActiveLineProfileConstrast(self):
		if self.line_profile_start is None:
			return

		if self.line_profile_end is None:
			return

		outlineColor = self.getLineProfileOutlineColor(self.line_profile_start, self.line_profile_end)

		for artist in (self.line_profile_artist, self.line_profile_start_artist, self.line_profile_end_artist):
			if artist is None:
				continue

			artist.set_path_effects([path_effects.Stroke(linewidth=2.5, foreground=outlineColor), path_effects.Normal()])

		if self.line_profile_label_artist is not None:
			self.line_profile_label_artist.set_path_effects([path_effects.Stroke(linewidth=2, foreground=outlineColor), path_effects.Normal()])


	def createLineProfileArtists(self, startPoint, endPoint, color, number):
		x1, y1 = startPoint
		x2, y2 = endPoint

		lineArtist, = self.ax_real.plot(
			[x1, x2],
			[y1, y2],
			color=color,
			linewidth=1.2,
			picker=6
		)

		dx = x2 - x1
		dy = y2 - y1
		length = np.hypot(dx, dy)

		outlineColor = self.getLineProfileOutlineColor(startPoint, endPoint)

		if length == 0:
			lineArtist.set_path_effects([path_effects.Stroke(linewidth=2.5, foreground=outlineColor), path_effects.Normal()])

			return lineArtist, None, None, None

		normalX = -dy / length
		normalY = dx / length

		midX = (x1 + x2) / 2
		midY = (y1 + y2) / 2

		labelOffset = 0.025 * self.L

		labelX = midX + labelOffset * normalX
		labelY = midY + labelOffset * normalY

		# keep the label inside the image
		labelMargin = 0.025 * self.L
		halfL = self.L / 2

		labelX = np.clip(labelX, -halfL + labelMargin, halfL - labelMargin)
		labelY = np.clip(labelY, -halfL + labelMargin, halfL - labelMargin)

		labelArtist = self.ax_real.text(
			labelX,
			labelY,
			str(number),
			color=color,
			fontweight="normal",
			fontsize=7,
			ha="center",
			va="center",
			zorder=10
		)

		labelArtist.set_visible(self.line_profile_show_numbers)

		labelArtist.set_path_effects([path_effects.Stroke(linewidth=2, foreground=outlineColor), path_effects.Normal()])

		capHalfLength = 0.008 * self.L

		startCapX = [
			x1 - capHalfLength * normalX,
			x1 + capHalfLength * normalX
		]

		startCapY = [
			y1 - capHalfLength * normalY,
			y1 + capHalfLength * normalY
		]

		endCapX = [
			x2 - capHalfLength * normalX,
			x2 + capHalfLength * normalX
		]

		endCapY = [
			y2 - capHalfLength * normalY,
			y2 + capHalfLength * normalY
		]

		startArtist, = self.ax_real.plot(
			startCapX,
			startCapY,
			color=color,
			linewidth=1.2,
			picker=8
		)

		endArtist, = self.ax_real.plot(
			endCapX,
			endCapY,
			color=color,
			linewidth=1.2,
			picker=8
		)

		for artist in lineArtist, startArtist, endArtist:
			artist.set_path_effects([path_effects.Stroke(linewidth=2.5, foreground=outlineColor), path_effects.Normal()])

		return lineArtist, startArtist, endArtist, labelArtist

	def clearExperimentalLineProfileArtists(self):
		for artist in self.experimental_line_profile_artists:
			try:
				artist.remove()
			except Exception:
				pass

		self.experimental_line_profile_artists = []


	def redrawExperimentalLineProfiles(self):
		if not self.comparison_mode:
			return

		if self.experimental_data is None:
			return

		if not hasattr(self, "experimental_ax"):
			return

		self.clearExperimentalLineProfileArtists()

		for index, profile in enumerate(self.line_profiles):
			startPoint = profile["start"]
			endPoint = profile["end"]

			# while editing the active profile, use its current live coordinates
			if (
				index == self.active_line_profile_index
				and self.line_profile_start is not None
				and self.line_profile_end is not None
			):
				startPoint = self.line_profile_start
				endPoint = self.line_profile_end

			x1, y1 = startPoint
			x2, y2 = endPoint

			color = profile.get("color", "cyan")
			number = profile["number"]

			outlineColor = self.getExperimentalLineProfileOutlineColor(
				startPoint,
				endPoint
			)

			lineArtist, = self.experimental_ax.plot(
				[x1, x2],
				[y1, y2],
				color=color,
				linewidth=1.2,
				zorder=10
			)

			self.experimental_line_profile_artists.append(lineArtist)

			lineArtist.set_path_effects([
				path_effects.Stroke(
					linewidth=2.5,
					foreground=outlineColor
				),
				path_effects.Normal()
			])

			dx = x2 - x1
			dy = y2 - y1
			length = np.hypot(dx, dy)

			if length == 0:
				continue

			normalX = -dy / length
			normalY = dx / length

			capHalfLength = 0.008 * self.L

			startCap, = self.experimental_ax.plot(
				[
					x1 - capHalfLength * normalX,
					x1 + capHalfLength * normalX
				],
				[
					y1 - capHalfLength * normalY,
					y1 + capHalfLength * normalY
				],
				color=color,
				linewidth=1.2,
				zorder=10
			)

			endCap, = self.experimental_ax.plot(
				[
					x2 - capHalfLength * normalX,
					x2 + capHalfLength * normalX
				],
				[
					y2 - capHalfLength * normalY,
					y2 + capHalfLength * normalY
				],
				color=color,
				linewidth=1.2,
				zorder=10
			)

			for artist in (startCap, endCap):
				artist.set_path_effects([
					path_effects.Stroke(
						linewidth=2.5,
						foreground=outlineColor
					),
					path_effects.Normal()
				])

			self.experimental_line_profile_artists.append(startCap)
			self.experimental_line_profile_artists.append(endCap)

			if self.line_profile_show_numbers:
				midX = (x1 + x2) / 2
				midY = (y1 + y2) / 2

				labelOffset = 0.025 * self.L

				labelArtist = self.experimental_ax.text(
					midX + labelOffset * normalX,
					midY + labelOffset * normalY,
					str(number),
					color=color,
					fontweight="normal",
					fontsize=7,
					ha="center",
					va="center",
					zorder=11
				)

				labelArtist.set_path_effects([
					path_effects.Stroke(
						linewidth=2,
						foreground=outlineColor
					),
					path_effects.Normal()
				])

				self.experimental_line_profile_artists.append(labelArtist)

		self.experimental_canvas.draw_idle()

	def drawStoredLineProfileSelection(self):
		if self.line_profile_start is None:
			return

		if self.line_profile_end is None:
			return

		self.removeLineProfileArtists()

		if self.line_profile_color is None:
			self.line_profile_color = self.generateLineProfileColor()

		if self.active_line_profile_index is None:
			profileNumber = self.line_profile_next_number
		else:
			profileNumber = self.line_profiles[self.active_line_profile_index]["number"]

		self.line_profile_artist, self.line_profile_start_artist, self.line_profile_end_artist, self.line_profile_label_artist = self.createLineProfileArtists(
			startPoint=self.line_profile_start,
			endPoint=self.line_profile_end,
			color=self.line_profile_color,
			number=profileNumber
		)
		self.ensureLineProfileEditConnections()

	def redrawAllLineProfiles(self):
		if len(self.line_profiles) == 0:
			return

		activeIndex = self.active_line_profile_index

		for profile in self.line_profiles:
			startPoint = profile["start"]
			endPoint = profile["end"]

			profileColor = profile.get("color")

			if profileColor is None:
				profileColor = self.generateLineProfileColor()

				profile["color"] = profileColor

			lineArtist, startArtist, endArtist, labelArtist = self.createLineProfileArtists(startPoint=startPoint, endPoint=endPoint, color=profileColor, number=profile["number"])

			profile["line_artist"] = lineArtist
			profile["start_artist"] = startArtist
			profile["end_artist"] = endArtist
			profile["label_artist"] = labelArtist

			self.line_profile_color = tuple(profile["color"])
			self.line_profile_start = tuple(profile["start"])
			self.line_profile_end = tuple(profile["end"])
			self.line_profile_width_pixels = int(profile["width_pixels"])

			self.calculateLineProfile()
			self.calculateExperimentalLineProfile()

			profile["distance"] = self.line_profile_distance
			profile["values"] = self.line_profile_values
			profile["source"] = self.line_profile_source

			profile["experimental_distance"] = self.line_profile_experimental_distance
			profile["experimental_values"] = self.line_profile_experimental_values
			profile["experimental_source"] = self.line_profile_experimental_source
			profile["experimental_width_pixels"] = self.line_profile_experimental_width_pixels

		# restore whichever profile was active before the redraw
		if activeIndex is not None and 0 <= activeIndex < len(self.line_profiles):
			profile = self.line_profiles[activeIndex]
			self.active_line_profile_index = activeIndex
			self.line_profile_start = tuple(profile["start"])
			self.line_profile_end = tuple(profile["end"])
			self.line_profile_width_pixels = int(profile["width_pixels"])
			self.line_profile_distance = profile.get("distance")
			self.line_profile_values = profile.get("values")
			self.line_profile_source = profile.get("source")
			self.line_profile_experimental_distance = profile.get("experimental_distance")
			self.line_profile_experimental_values = profile.get("experimental_values")
			self.line_profile_experimental_source = profile.get("experimental_source")
			self.line_profile_experimental_width_pixels = profile.get("experimental_width_pixels")
			self.line_profile_artist = profile.get("line_artist")
			self.line_profile_start_artist = profile.get("start_artist")
			self.line_profile_end_artist = profile.get("end_artist")
			self.line_profile_color = tuple(profile["color"])
			self.line_profile_label_artist = profile.get("label_artist")

			if hasattr(self, "line_profile_width_input"):
				self.line_profile_width_input.blockSignals(True)
				self.line_profile_width_input.setValue(self.line_profile_width_pixels)
				self.line_profile_width_input.blockSignals(False)

			self.updateLineProfileControls()

			if hasattr(self, "line_profile_table"):
				self.line_profile_table.selectRow(activeIndex)

		self.ensureLineProfileEditConnections()
		self.refreshLineProfileTable()

	def removeLineProfileArtists(self):
		for artistName in (
			"line_profile_artist",
			"line_profile_start_artist",
			"line_profile_end_artist",
			"line_profile_label_artist"
		):
			artist = getattr(self, artistName, None)

			if artist is not None:
				try:
					artist.remove()
				except Exception:
					pass

			setattr(self, artistName, None)

	def ensureLineProfileEditConnections(self):
		# simulation canvas
		if self.line_profile_edit_press_cid is None:
			self.line_profile_edit_press_cid = self.canvas.mpl_connect(
				"button_press_event",
				self.onLineProfileEditPress
			)

		if self.line_profile_edit_motion_cid is None:
			self.line_profile_edit_motion_cid = self.canvas.mpl_connect(
				"motion_notify_event",
				self.onLineProfileEditMotion
			)

		if self.line_profile_edit_release_cid is None:
			self.line_profile_edit_release_cid = self.canvas.mpl_connect(
				"button_release_event",
				self.onLineProfileEditRelease
			)

		# experimental canvas
		if (
			self.comparison_mode
			and self.experimental_data is not None
			and hasattr(self, "experimental_canvas")
		):
			if self.experimental_line_profile_edit_press_cid is None:
				self.experimental_line_profile_edit_press_cid = (
					self.experimental_canvas.mpl_connect(
						"button_press_event",
						self.onLineProfileEditPress
					)
				)

			if self.experimental_line_profile_edit_motion_cid is None:
				self.experimental_line_profile_edit_motion_cid = (
					self.experimental_canvas.mpl_connect(
						"motion_notify_event",
						self.onLineProfileEditMotion
					)
				)

			if self.experimental_line_profile_edit_release_cid is None:
				self.experimental_line_profile_edit_release_cid = (
					self.experimental_canvas.mpl_connect(
						"button_release_event",
						self.onLineProfileEditRelease
					)
				)

	def disconnectLineProfileEditConnections(self):
		if self.line_profile_edit_press_cid is not None:
			self.canvas.mpl_disconnect(self.line_profile_edit_press_cid)
			self.line_profile_edit_press_cid = None

		if self.line_profile_edit_motion_cid is not None:
			self.canvas.mpl_disconnect(self.line_profile_edit_motion_cid)
			self.line_profile_edit_motion_cid = None

		if self.line_profile_edit_release_cid is not None:
			self.canvas.mpl_disconnect(self.line_profile_edit_release_cid)
			self.line_profile_edit_release_cid = None

		if (
			self.experimental_line_profile_edit_press_cid is not None
			and hasattr(self, "experimental_canvas")
		):
			self.experimental_canvas.mpl_disconnect(
				self.experimental_line_profile_edit_press_cid
			)

			self.experimental_line_profile_edit_press_cid = None

		if (
			self.experimental_line_profile_edit_motion_cid is not None
			and hasattr(self, "experimental_canvas")
		):
			self.experimental_canvas.mpl_disconnect(
				self.experimental_line_profile_edit_motion_cid
			)

			self.experimental_line_profile_edit_motion_cid = None

		if (
			self.experimental_line_profile_edit_release_cid is not None
			and hasattr(self, "experimental_canvas")
		):
			self.experimental_canvas.mpl_disconnect(
				self.experimental_line_profile_edit_release_cid
			)

			self.experimental_line_profile_edit_release_cid = None

	def findLineProfileAtEvent(self, event):
		onSimulation = event.inaxes == self.ax_real

		onExperimental = (
			self.comparison_mode
			and self.experimental_data is not None
			and hasattr(self, "experimental_ax")
			and event.inaxes == self.experimental_ax
		)

		if not onSimulation and not onExperimental:
			return None, None

		if event.x is None or event.y is None:
			return None, None

		clickPoint = np.asarray(
			[event.x, event.y],
			dtype=float
		)

		# tolerances measured in display pixels
		endpointTolerance = 8.0
		lineTolerance = 6.0

		# search newest profiles first because they are drawn on top
		for index in range(len(self.line_profiles) - 1, -1, -1):
			profile = self.line_profiles[index]

			startDisplay = np.asarray(
				event.inaxes.transData.transform(profile["start"]),
				dtype=float
			)

			endDisplay = np.asarray(
				event.inaxes.transData.transform(profile["end"]),
				dtype=float
			)

			# endpoints get priority
			if np.linalg.norm(clickPoint - startDisplay) <= endpointTolerance:
				return index, "start"

			if np.linalg.norm(clickPoint - endDisplay) <= endpointTolerance:
				return index, "end"

			# distance from the mouse to the line segment
			lineVector = endDisplay - startDisplay

			lineLengthSquared = np.dot(
				lineVector,
				lineVector
			)

			if lineLengthSquared == 0:
				continue

			fraction = np.dot(
				clickPoint - startDisplay,
				lineVector
			) / lineLengthSquared

			fraction = np.clip(fraction, 0.0, 1.0)

			closestPoint = (
				startDisplay
				+ fraction * lineVector
			)

			if np.linalg.norm(clickPoint - closestPoint) <= lineTolerance:
				return index, "line"

		return None, None

	def activateLineProfile(self, index):
		if(index < 0 or index >= len(self.line_profiles)):
			return

		# save the currently active line before switching away from it
		if (self.active_line_profile_index is not None and self.line_profile_start is not None and self.line_profile_end is not None):
			self.syncActiveLineProfile()

		profile = self.line_profiles[index]

		self.active_line_profile_index = index

		self.line_profile_start = tuple(profile["start"])

		self.line_profile_end = tuple(profile["end"])

		self.line_profile_width_pixels = int(profile["width_pixels"])

		profileColor = profile.get("color")

		if profileColor is None:
			profileColor = self.generateLineProfileColor()

			profile["color"] = profileColor

		self.line_profile_color = tuple(profileColor)

		self.line_profile_distance = profile.get("distance")

		self.line_profile_values = profile.get("values")

		self.line_profile_source = profile.get("source")

		self.line_profile_experimental_distance = profile.get("experimental_distance")

		self.line_profile_experimental_values = profile.get("experimental_values")

		self.line_profile_experimental_source = profile.get("experimental_source")

		self.line_profile_experimental_width_pixels = profile.get("experimental_width_pixels")

		self.line_profile_artist = profile.get("line_artist")

		self.line_profile_start_artist = profile.get("start_artist")

		self.line_profile_end_artist = profile.get("end_artist")

		self.line_profile_label_artist = profile.get("label_artist")

		# update the width control without triggering its callback
		if hasattr(self, "line_profile_width_input"):
			self.line_profile_width_input.blockSignals(True)
			self.line_profile_width_input.setValue(self.line_profile_width_pixels)
			self.line_profile_width_input.blockSignals(False)

		self.line_profile_show_btn.setEnabled(True)
		self.line_profile_delete_btn.setEnabled(True)

		self.updateLineProfileControls()

		if hasattr(self, "line_profile_table"):
			self.line_profile_table.selectRow(index)

		self.updateOpenLineProfileInfo()

	def onLineProfileEditPress(self, event):
		if self.line_profile_selecting:
			return

		if event.button != 1:
			return

		clickedProfileIndex, clickedPart = self.findLineProfileAtEvent(event)

		if clickedProfileIndex is None:
			return

		if clickedProfileIndex != self.active_line_profile_index:
			self.activateLineProfile(clickedProfileIndex)

		self.line_profile_dragging_endpoint = clickedPart

		if clickedPart == "start":
			if self.line_profile_start_artist is not None:
				self.line_profile_start_artist.set_linewidth(1.7)

		elif clickedPart == "end":
			if self.line_profile_end_artist is not None:
				self.line_profile_end_artist.set_linewidth(1.7)

		elif clickedPart == "line":
			self.line_profile_drag_start_mouse = (
				float(event.xdata),
				float(event.ydata)
			)

			self.line_profile_drag_start_start = self.line_profile_start
			self.line_profile_drag_start_end = self.line_profile_end

			if self.line_profile_artist is not None:
				self.line_profile_artist.set_linewidth(1.7)

		self.canvas.draw_idle()

		if hasattr(self, "experimental_canvas"):
			self.experimental_canvas.draw_idle()

	def onLineProfileEditMotion(self, event):
		if self.line_profile_dragging_endpoint is None:
			return

		onSimulation = event.inaxes == self.ax_real

		onExperimental = (
			self.comparison_mode
			and self.experimental_data is not None
			and hasattr(self, "experimental_ax")
			and event.inaxes == self.experimental_ax
		)

		if not onSimulation and not onExperimental:
			return

		if event.xdata is None or event.ydata is None:
			return

		bounds = self.getLinkedLineProfileBounds()

		if bounds is None:
			return

		xMin, xMax, yMin, yMax = bounds

		x = np.clip(float(event.xdata), xMin, xMax)
		y = np.clip(float(event.ydata), yMin, yMax)

		# move only the start endpoint
		if self.line_profile_dragging_endpoint == "start":
			self.line_profile_start = (x, y)

		# move only the end endpoint
		elif self.line_profile_dragging_endpoint == "end":
			self.line_profile_end = (x, y)

		# move the entire line without changing its length or angle
		elif self.line_profile_dragging_endpoint == "line":
			if self.line_profile_drag_start_mouse is None:
				return

			if self.line_profile_drag_start_start is None:
				return

			if self.line_profile_drag_start_end is None:
				return

			mouseStartX, mouseStartY = self.line_profile_drag_start_mouse

			startX1, startY1 = self.line_profile_drag_start_start
			startX2, startY2 = self.line_profile_drag_start_end

			dx = x - mouseStartX
			dy = y - mouseStartY

			minDx = xMin - min(startX1, startX2)
			maxDx = xMax - max(startX1, startX2)

			minDy = yMin - min(startY1, startY2)
			maxDy = yMax - max(startY1, startY2)

			dx = np.clip(dx, minDx, maxDx)
			dy = np.clip(dy, minDy, maxDy)

			self.line_profile_start = (
				startX1 + dx,
				startY1 + dy
			)

			self.line_profile_end = (
				startX2 + dx,
				startY2 + dy
			)

		self.updateLineProfileArtists()
		self.redrawExperimentalLineProfiles()
		self.updateLineProfileControls()

		self.calculateLineProfile()
		self.calculateExperimentalLineProfile()

		self.updateOpenLineProfilePlot()
		self.updateOpenLineProfileInfo()

		self.canvas.draw_idle()

	def onLineProfileEditRelease(self, event):
		if self.line_profile_dragging_endpoint is None:
			return

		if self.line_profile_start_artist is not None:
			self.line_profile_start_artist.set_linewidth(1.2)

		if self.line_profile_end_artist is not None:
			self.line_profile_end_artist.set_linewidth(1.2)

		if self.line_profile_artist is not None:
			self.line_profile_artist.set_linewidth(1.2)

		self.line_profile_dragging_endpoint = None

		self.line_profile_drag_start_mouse = None
		self.line_profile_drag_start_start = None
		self.line_profile_drag_start_end = None

		self.calculateLineProfile()
		self.calculateExperimentalLineProfile()

		self.updateActiveLineProfileConstrast()

		self.syncActiveLineProfile()
		self.updateLineProfileControls()

		self.canvas.draw_idle()

	def updateLineProfileArtists(self):
		if self.line_profile_start is None:
			return

		if self.line_profile_end is None:
			return

		x1, y1 = self.line_profile_start
		x2, y2 = self.line_profile_end

		if self.line_profile_artist is not None:
			self.line_profile_artist.set_data(
				[x1, x2],
				[y1, y2]
			)

		dx = x2 - x1
		dy = y2 - y1
		length = np.hypot(dx, dy)

		if length == 0:
			return

		normalX = -dy / length
		normalY = dx / length

		capHalfLength = 0.008 * self.L

		if self.line_profile_start_artist is not None:
			self.line_profile_start_artist.set_data(
				[
					x1 - capHalfLength * normalX,
					x1 + capHalfLength * normalX
				],
				[
					y1 - capHalfLength * normalY,
					y1 + capHalfLength * normalY
				]
			)

		if self.line_profile_end_artist is not None:
			self.line_profile_end_artist.set_data(
				[
					x2 - capHalfLength * normalX,
					x2 + capHalfLength * normalX
				],
				[
					y2 - capHalfLength * normalY,
					y2 + capHalfLength * normalY
				]
			)

		if self.line_profile_label_artist is not None:
			midX = (x1 + x2) / 2
			midY = (y1 + y2) / 2

			labelOffset = 0.025 * self.L

			labelX = midX + labelOffset * normalX
			labelY = midY + labelOffset * normalY

			# keep the label inside the image
			labelMargin = 0.025 * self.L
			halfL = self.L / 2

			labelX = np.clip(labelX, -halfL + labelMargin, halfL - labelMargin)
			labelY = np.clip(labelY, -halfL + labelMargin, halfL - labelMargin)

			self.line_profile_label_artist.set_position((labelX, labelY))

	def updateLineProfileControls(self):
		if self.line_profile_start is None:
			return

		if self.line_profile_end is None:
			return

		x1, y1 = self.line_profile_start
		x2, y2 = self.line_profile_end

		dx = x2 - x1
		dy = y2 - y1

		length = np.hypot(dx, dy)

		angle = np.degrees(
			np.arctan2(dy, dx)
		)

		self.line_profile_status_label.setText(
			f"Length: {length:.4f} nm	"
			f"Angle: {angle:.2f}°	"
			f"Width: {self.line_profile_width_pixels} px"
		)

	def onLineProfileTableClicked(self, row, column):
		if row < 0:
			return

		if row >= len(self.line_profiles):
			return

		self.activateLineProfile(row)

		self.canvas.draw_idle()

	def onLineProfileTableEdited(self, item):
		row = item.row()
		column = item.column()
		editedText = item.text().strip()

		if row < 0 or row >= len(self.line_profiles):
			return

		if column < 1 or column > 5:
			return

		profile = self.line_profiles[row]

		# retrieve the original full-precision values
		x1, y1 = profile["start"]
		x2, y2 = profile["end"]
		width = int(profile["width_pixels"])

		coordinates = [x1, y1, x2, y2]

		try:
			value = float(editedText)

			if not np.isfinite(value):
				raise ValueError("Enter a finite numerical value.")

			# only change the coordinate that was edited --> we dont want to round the other coordinates
			if 1 <= column <= 4:
				coordinates[column - 1] = value

			# width has to be a positive integer
			elif column == 5:
				if not value.is_integer() or value < 1:
					raise ValueError(
						"Width must be a positive integer."
					)

				maxWidth = min(self.pix, self.line_profile_width_input.maximum())

				if value > maxWidth:
					raise ValueError(f"Width cannot exceed {maxWidth} pixels.")

				width = int(value)

			x1, y1, x2, y2 = coordinates

			# make sure the endpoints dont coincide (zero length line)
			length = np.hypot(x2 - x1, y2 - y1)

			if length <= 0:
				raise ValueError(
					"Line length must be greater than zero."
				)

			# check where the simulation and experimental images overlap
			bounds = self.getLinkedLineProfileBounds()

			if bounds is None:
				raise ValueError(
					"Simulation and Experimental do not share a usable region."
				)

			xMin, xMax, yMin, yMax = bounds

			for x, y in ((x1, y1), (x2, y2)):
				if not (
					xMin <= x <= xMax
					and yMin <= y <= yMax
				):
					raise ValueError(
						"The requested line extends outside the shared image region."
					)

		except ValueError as error:
			# put the original values back into the table
			self.refreshLineProfileTable()
			self.line_profile_status_label.setText(str(error))
			return

		# activate the line being edited before changing its geometry
		if self.active_line_profile_index != row:
			self.activateLineProfile(row)

		self.line_profile_width_pixels = width

		# keep width control synchronized with edits made in the table
		previousSignalState = self.line_profile_width_input.blockSignals(True)
		try:
			self.line_profile_width_input.setValue(width)
		finally:
			self.line_profile_width_input.blockSignals(previousSignalState)


		# use the existing geometry and synchronization functions so we dont have to update everything separately
		self.setLineProfileGeometry(
			(x1, y1),
			(x2, y2)
		)

		self.updateOpenLineProfilePlot()
		self.updateOpenLineProfileInfo()

		self.canvas.draw_idle()

	def refreshLineProfileTable(self):
		if not hasattr(self, "line_profile_table"):
			return

		# prevent updates from triggering the editing handler
		previousSignalState = self.line_profile_table.blockSignals(True)

		try:
			self.line_profile_table.setRowCount(len(self.line_profiles))

			for row, profile in enumerate(self.line_profiles):
				x1, y1 = profile["start"]
				x2, y2 = profile["end"]

				values = (
					str(profile["number"]),
					f"{x1:.3f}",
					f"{y1:.3f}",
					f"{x2:.3f}",
					f"{y2:.3f}",
					str(profile["width_pixels"])
				)

				for col, value in enumerate(values):
					item = QTableWidgetItem(value)

					item.setTextAlignment(Qt.AlignCenter)

					# only allow the coordinates and width to be edited
					if col == 0:
						item.setFlags(item.flags() & ~Qt.ItemIsEditable)
					else:
						item.setFlags(item.flags() | Qt.ItemIsEditable)

					# use the profile number cell to show the color of the line
					if col == 0:
						color = profile.get("color")

						if color is not None:
							qColor = QColor.fromRgbF(
								float(color[0]),
								float(color[1]),
								float(color[2])
							)

							item.setBackground(qColor)

							colorLuminance = (
								0.2126 * color[0]
								+ 0.7152 * color[1]
								+ 0.0722 * color[2]
							)

							if colorLuminance >= 0.5:
								item.setForeground(QColor("black"))
							else:
								item.setForeground(QColor("white"))

							font = item.font()
							font.setBold(True)
							item.setFont(font)

					self.line_profile_table.setItem(row, col, item)

		finally:
			self.line_profile_table.blockSignals(previousSignalState)


	def syncActiveLineProfile(self):
		if self.line_profile_start is None:
			return

		if self.line_profile_end is None:
			return

		if self.line_profile_color is None:
			self.line_profile_color = self.generateLineProfileColor()

		profile = {
			"start": self.line_profile_start,
			"end": self.line_profile_end,
			"width_pixels": self.line_profile_width_pixels,
			"color": tuple(self.line_profile_color),

			"distance": self.line_profile_distance,
			"values": self.line_profile_values,
			"source": self.line_profile_source,

			"experimental_distance": self.line_profile_experimental_distance,
			"experimental_values": self.line_profile_experimental_values,
			"experimental_source": self.line_profile_experimental_source,
			"experimental_width_pixels": self.line_profile_experimental_width_pixels,

			"line_artist": self.line_profile_artist,
			"start_artist": self.line_profile_start_artist,
			"end_artist": self.line_profile_end_artist,
			"label_artist": self.line_profile_label_artist
		}

		if self.active_line_profile_index is None:
			profile["number"] = self.line_profile_next_number

			self.line_profiles.append(profile)

			self.active_line_profile_index = len(self.line_profiles) - 1

			self.line_profile_next_number += 1

		else:
			profile["number"] = self.line_profiles[self.active_line_profile_index]["number"]

			self.line_profiles[self.active_line_profile_index] = profile

		self.refreshLineProfileTable()

		if self.active_line_profile_index is not None and hasattr(self, "line_profile_table"):
			self.line_profile_table.selectRow(self.active_line_profile_index)

	def setLineProfileGeometry(self, startPoint, endPoint):
		x1, y1 = startPoint
		x2, y2 = endPoint

		length = np.hypot(
			x2 - x1,
			y2 - y1
		)

		if length <= 0:
			self.line_profile_status_label.setText(
				"Line length must be greater than zero."
			)
			return

		bounds = self.getLinkedLineProfileBounds()

		if bounds is None:
			self.line_profile_status_label.setText(
				"Simulation and Experimental do not share a usable region."
			)
			return

		xMin, xMax, yMin, yMax = bounds

		for x, y in (
			(x1, y1),
			(x2, y2)
		):
			if (
				x < xMin
				or x > xMax
				or y < yMin
				or y > yMax
			):
				self.line_profile_status_label.setText(
					"The requested line extends outside the shared image region."
				)
				return

		self.line_profile_start = (
			float(x1),
			float(y1)
		)

		self.line_profile_end = (
			float(x2),
			float(y2)
		)

		self.drawStoredLineProfileSelection()
		self.calculateLineProfile()
		self.calculateExperimentalLineProfile()
		self.syncActiveLineProfile()
		self.redrawExperimentalLineProfiles()
		self.updateLineProfileControls()
		self.line_profile_show_btn.setEnabled(True)
		self.line_profile_delete_btn.setEnabled(True)

		if self.active_line_profile_index is not None:
			profile = self.line_profiles[self.active_line_profile_index]
			self.addProfileToOpenLineProfilePlot(profile)

		self.updateOpenLineProfileInfo()

		self.canvas.draw_idle()

	def applyLineProfileEndpoints(self):
		try:
			x1 = float(self.line_profile_x1_input.text())

			y1 = float(self.line_profile_y1_input.text())

			x2 = float(self.line_profile_x2_input.text())

			y2 = float(self.line_profile_y2_input.text())

		except ValueError:
			self.line_profile_status_label.setText(
				"Enter valid numeric endpoint coordinates."
			)
			return

		self.setLineProfileGeometry(
			(x1, y1),
			(x2, y2)
		)

	def applyLineProfileLengthAngle(self):
		try:
			x1 = float(self.line_profile_x1_input.text())

			y1 = float(self.line_profile_y1_input.text())

			length = float(self.line_profile_length_input.text())

			angleDegrees = float(self.line_profile_angle_input.text())

		except ValueError:
			self.line_profile_status_label.setText(
				"Enter valid numeric geometry values."
			)
			return

		if length <= 0:
			self.line_profile_status_label.setText(
				"Line length must be greater than zero."
			)
			return

		angleRadians = np.radians(angleDegrees)

		x2 = (x1 + length * np.cos(angleRadians))

		y2 = (y1 + length * np.sin(angleRadians))

		self.setLineProfileGeometry(
			(x1, y1),
			(x2, y2)
		)

	def updateLineProfileWidth(self, width):
		self.line_profile_width_pixels = int(width)

		if self.line_profile_start is not None and self.line_profile_end is not None:
			self.calculateLineProfile()
			self.calculateExperimentalLineProfile()
			self.syncActiveLineProfile()
			self.updateLineProfileControls()
			self.updateOpenLineProfilePlot()
			self.updateOpenLineProfileInfo()

	def calculateLineProfile(self):
		if self.line_profile_start is None:
			return

		if self.line_profile_end is None:
			return

		Z_display = np.asarray(self.getFFTFilteredImage())

		if Z_display.ndim != 2:
			return

		ny, nx = Z_display.shape

		x1, y1 = self.line_profile_start
		x2, y2 = self.line_profile_end

		length = np.hypot(
			x2 - x1,
			y2 - y1
		)

		if length == 0:
			return

		pixelSpacing = self.L / max(nx - 1, 1)

		numberSamples = max(
			2,
			int(np.ceil(length / pixelSpacing)) + 1
		)

		xPhysical = np.linspace(
			x1,
			x2,
			numberSamples
		)

		yPhysical = np.linspace(
			y1,
			y2,
			numberSamples
		)

		# convert physical coordinates using actual sim sampling grid
		xPixels = self.simulationPhysicalToPixel(xPhysical, nx)
		yPixels = self.simulationPhysicalToPixel(yPhysical, ny)

		# direction of the selected line in image-pixel coordinates
		dxPixels = xPixels[-1] - xPixels[0]
		dyPixels = yPixels[-1] - yPixels[0]

		pixelLength = np.hypot(dxPixels, dyPixels)

		if pixelLength == 0:
			return

		# unit vector perpendicualr to the selected line
		normalX = -dyPixels / pixelLength
		normalY = dxPixels / pixelLength

		widthPixels = max(1, int(self.line_profile_width_pixels))

		# center the averaging strip on the selected line (also works for even widths, in which case the individual sampling paths
		# lie symmetricaly at half pixel offsets)
		offsets = (np.arange(widthPixels, dtype=float) - (widthPixels - 1) / 2)

		profiles = []

		for offset in offsets:
			sampleX = (xPixels + offset * normalX)

			sampleY = (yPixels + offset * normalY)

			sampledProfile = map_coordinates(
				Z_display,
				[sampleY, sampleX],
				order=1,
				mode="nearest"
			)

			profiles.append(sampledProfile)

		profile = np.mean(np.asarray(profiles), axis=0)

		distance = np.linspace(
			0,
			length,
			numberSamples
		)

		self.line_profile_distance = distance
		self.line_profile_values = profile
		self.line_profile_source = self.fft_filter_display

	def getExperimentalLineProfile(self, startPoint, endPoint, simulationWidthPixels):
		if self.experimental_data is None:
			return None

		if self.experimental_data.processed is None:
			return None

		# use the image currently being analyzed/displayed
		if hasattr(self, "filter_tabs") and self.filter_tabs.currentIndex() == 1:
			image = self.getExperimentalFFTFilteredImage()

		else:
			image = self.getExperimentalDisplayImage()

		if image is None:
			return None

		if image.ndim != 2:
			return None

		xCoords = np.asarray(self.experimental_data.x_display_nm, dtype=float)
		yCoords = np.asarray(self.experimental_data.y_display_nm, dtype=float)

		if len(xCoords) < 2 or len(yCoords) < 2:
			return None

		x1, y1 = startPoint
		x2, y2 = endPoint

		dxLine = x2 - x1
		dyLine = y2 - y1

		length = np.hypot(dxLine, dyLine)

		if length == 0:
			return None

		# unit vectors parallel and perpendicular to the selected line
		tangentX = dxLine / length
		tangentY = dyLine / length

		normalX = -tangentY
		normalY = tangentX

		# native experimental pixel spacing
		dxExperimental = abs(float(np.mean(np.diff(xCoords))))
		dyExperimental = abs(float(np.mean(np.diff(yCoords))))

		if dxExperimental == 0 or dyExperimental == 0:
			return None

		# effective experimental pixel spacing along the selected line
		linePixelSpacing = 1.0 / np.sqrt(
			(tangentX / dxExperimental) ** 2
			+ (tangentY / dyExperimental) ** 2
		)

		numberSamples = max(
			2,
			int(np.ceil(length / linePixelSpacing)) + 1
		)

		distance = np.linspace(0.0, length, numberSamples)

		xPhysical = np.linspace(x1, x2, numberSamples)
		yPhysical = np.linspace(y1, y2, numberSamples)

		# convert the simulation width from pixels to nm
		# the original simulation profile uses the following offsets
		# -(width-1)/2 ... +(width-1)/2 pixels
		simulationPixelSpacing = self.L / max(self.pix - 1, 1)

		widthPixels = max(1, int(simulationWidthPixels))

		physicalWidth = (
			(widthPixels - 1)
			* simulationPixelSpacing
		)

		if physicalWidth == 0:
			experimentalWidthPixels = 1
			offsetsNm = np.asarray([0.0])

		else:
			# experimental pixel spacing perpendicular to the line
			normalPixelSpacing = 1.0 / np.sqrt(
				(normalX / dxExperimental) ** 2
				+ (normalY / dyExperimental) ** 2
			)

			experimentalWidthPixels = max(
				2,
				int(np.ceil(physicalWidth / normalPixelSpacing)) + 1
			)

			offsetsNm = np.linspace(
				-physicalWidth / 2,
				physicalWidth / 2,
				experimentalWidthPixels
			)

		def physicalToPixel(values, coordinates):
			pixelIndices = np.arange(len(coordinates), dtype=float)

			if coordinates[0] <= coordinates[-1]:
				return np.interp(
					values,
					coordinates,
					pixelIndices
				)

			return np.interp(
				values,
				coordinates[::-1],
				pixelIndices[::-1]
			)

		xMin = float(np.min(xCoords))
		xMax = float(np.max(xCoords))

		yMin = float(np.min(yCoords))
		yMax = float(np.max(yCoords))

		profiles = []

		for offsetNm in offsetsNm:
			sampleXPhysical = xPhysical + offsetNm * normalX
			sampleYPhysical = yPhysical + offsetNm * normalY

			insideImage = (
				(sampleXPhysical >= xMin)
				& (sampleXPhysical <= xMax)
				& (sampleYPhysical >= yMin)
				& (sampleYPhysical <= yMax)
			)

			xPixels = physicalToPixel(sampleXPhysical, xCoords)
			yPixels = physicalToPixel(sampleYPhysical, yCoords)

			sampledProfile = map_coordinates(
				image,
				[yPixels, xPixels],
				order=1,
				mode="nearest"
			)

			# dont extrapolate outside the actual experimental scan
			sampledProfile = np.asarray(sampledProfile, dtype=float)
			sampledProfile[~insideImage] = np.nan

			profiles.append(sampledProfile)

		profiles = np.asarray(profiles, dtype=float)

		validCounts = np.sum(np.isfinite(profiles), axis=0)
		summedValues = np.nansum(profiles, axis=0)

		profile = np.full(numberSamples, np.nan, dtype=float)

		validMask = validCounts > 0

		profile[validMask] = (
			summedValues[validMask]
			/ validCounts[validMask]
		)

		source = (
			f"{self.experimental_data.channel} - "
			f"{self.experimental_data.direction}"
		)

		return (
			distance,
			profile,
			experimentalWidthPixels,
			source
		)


	def calculateExperimentalLineProfile(self):
		if self.line_profile_start is None:
			return

		if self.line_profile_end is None:
			return

		result = self.getExperimentalLineProfile(
			self.line_profile_start,
			self.line_profile_end,
			self.line_profile_width_pixels
		)

		if result is None:
			self.line_profile_experimental_distance = None
			self.line_profile_experimental_values = None
			self.line_profile_experimental_source = None
			self.line_profile_experimental_width_pixels = None
			return

		(
			self.line_profile_experimental_distance,
			self.line_profile_experimental_values,
			self.line_profile_experimental_width_pixels,
			self.line_profile_experimental_source
		) = result

	def refreshSimulationLineProfileData(self):
		if len(self.line_profiles) == 0:
			return

		activeIndex = self.active_line_profile_index

		for profile in self.line_profiles:
			self.line_profile_start = tuple(profile["start"])
			self.line_profile_end = tuple(profile["end"])
			self.line_profile_width_pixels = int(profile["width_pixels"])

			self.calculateLineProfile()

			profile["distance"] = self.line_profile_distance
			profile["values"] = self.line_profile_values
			profile["source"] = self.line_profile_source

		if activeIndex is not None and 0 <= activeIndex < len(self.line_profiles):
			profile = self.line_profiles[activeIndex]

			self.active_line_profile_index = activeIndex
			self.line_profile_start = tuple(profile["start"])
			self.line_profile_end = tuple(profile["end"])
			self.line_profile_width_pixels = int(profile["width_pixels"])
			self.line_profile_distance = profile.get("distance")
			self.line_profile_values = profile.get("values")
			self.line_profile_source = profile.get("source")

	def refreshExperimentalLineProfileData(self):
		for profile in self.line_profiles:
			result = self.getExperimentalLineProfile(
				profile["start"],
				profile["end"],
				profile["width_pixels"]
			)

			if result is None:
				profile["experimental_distance"] = None
				profile["experimental_values"] = None
				profile["experimental_source"] = None
				profile["experimental_width_pixels"] = None

				continue

			(
				profile["experimental_distance"],
				profile["experimental_values"],
				profile["experimental_width_pixels"],
				profile["experimental_source"]
			) = result

		if (
			self.active_line_profile_index is not None
			and 0 <= self.active_line_profile_index < len(self.line_profiles)
		):
			profile = self.line_profiles[self.active_line_profile_index]

			self.line_profile_experimental_distance = profile.get("experimental_distance")
			self.line_profile_experimental_values = profile.get("experimental_values")
			self.line_profile_experimental_source = profile.get("experimental_source")
			self.line_profile_experimental_width_pixels = profile.get("experimental_width_pixels")

		self.refreshOpenLineProfilePlot()


	def normalizeLineProfileValues(self, values):
		if values is None:
			return None

		values = np.asarray(values, dtype=float)

		normalized = np.full(values.shape, np.nan, dtype=float)

		finiteMask = np.isfinite(values)

		if not np.any(finiteMask):
			return normalized

		minValue = np.min(values[finiteMask])
		maxValue = np.max(values[finiteMask])

		if maxValue > minValue:
			normalized[finiteMask] = (
				values[finiteMask] - minValue
			) / (
				maxValue - minValue
			)

		else:
			normalized[finiteMask] = 0.0

		return normalized

	def showLineProfile(self):
		if len(self.line_profiles) == 0:
			return

		if self.active_line_profile_index is None:
			return

		if self.active_line_profile_index < 0 or self.active_line_profile_index >= len(self.line_profiles):
			return

		# if the window is already open then keep using it
		if self.line_profile_dialog is not None and self.line_profile_dialog.isVisible():
			self.line_profile_dialog.raise_()
			self.line_profile_dialog.activateWindow()
			return

		dialog = QDialog(self)
		self.line_profile_dialog = dialog

		dialog.setWindowTitle("PyAtoms line profiles")
		dialog.resize(700, 550)

		layout = QVBoxLayout(dialog)

		figure = plt.Figure(figsize=(7, 4))
		canvas = FigureCanvas(figure)
		toolbar = NavigationToolbar(canvas, dialog)
		axis = figure.add_subplot(111)

		axis.set_xlabel("Distance along line (nm)")

		if self.comparison_mode and self.experimental_data is not None:
			axis.set_ylabel("Normalized signal")
		else:
			axis.set_ylabel("Simulated topographic signal (arb. units)")

		axis.set_title("Line profiles")

		self.line_profile_plot_axis = axis
		self.line_profile_plot_canvas = canvas

		self.line_profile_plot_lines = {}
		self.line_profile_plot_experimental_lines = {}

		self.line_profile_plot_checkboxes = {}
		self.line_profile_plot_experimental_checkboxes = {}

		self.line_profile_plot_temp_line = None

		# profile visibility controls
		profileControlsBox = QGroupBox("Profiles shown", dialog)
		profileControlsLayout = QVBoxLayout(profileControlsBox)

		checkboxLayout = QGridLayout()

		self.line_profile_plot_controls_box = profileControlsBox
		self.line_profile_plot_checkbox_layout = checkboxLayout

		if self.comparison_mode and self.experimental_data is not None:
			simulationHeader = QLabel("Simulation")
			experimentalHeader = QLabel("Experimental")

			simulationHeader.setAlignment(Qt.AlignCenter)
			experimentalHeader.setAlignment(Qt.AlignCenter)

			checkboxLayout.addWidget(simulationHeader, 0, 0)
			checkboxLayout.addWidget(experimentalHeader, 0, 1)

		profileControlsLayout.addLayout(checkboxLayout)

		showAllButton = QPushButton("Show all", profileControlsBox)
		hideAllButton = QPushButton("Hide all", profileControlsBox)

		showAllButton.clicked.connect(
			lambda: self.setAllOpenLineProfileVisibility(True)
		)

		hideAllButton.clicked.connect(
			lambda: self.setAllOpenLineProfileVisibility(False)
		)

		allVisibilityLayout = QHBoxLayout()
		allVisibilityLayout.addWidget(showAllButton)
		allVisibilityLayout.addWidget(hideAllButton)
		allVisibilityLayout.addStretch(1)

		profileControlsLayout.addLayout(allVisibilityLayout)

		if self.comparison_mode and self.experimental_data is not None:
			showSimulationButton = QPushButton("Show simulations", profileControlsBox)
			hideSimulationButton = QPushButton("Hide simulations", profileControlsBox)

			showExperimentalButton = QPushButton("Show experimental", profileControlsBox)
			hideExperimentalButton = QPushButton("Hide experimental", profileControlsBox)

			showSimulationButton.clicked.connect(
				lambda: self.setAllOpenLineProfileSimulationVisibility(True)
			)

			hideSimulationButton.clicked.connect(
				lambda: self.setAllOpenLineProfileSimulationVisibility(False)
			)

			showExperimentalButton.clicked.connect(
				lambda: self.setAllOpenLineProfileExperimentalVisibility(True)
			)

			hideExperimentalButton.clicked.connect(
				lambda: self.setAllOpenLineProfileExperimentalVisibility(False)
			)

			dataVisibilityLayout = QHBoxLayout()

			dataVisibilityLayout.addWidget(showSimulationButton)
			dataVisibilityLayout.addWidget(hideSimulationButton)

			dataVisibilityLayout.addSpacing(12)

			dataVisibilityLayout.addWidget(showExperimentalButton)
			dataVisibilityLayout.addWidget(hideExperimentalButton)

			dataVisibilityLayout.addStretch(1)

			profileControlsLayout.addLayout(dataVisibilityLayout)

		# add every currently stored profile
		for profile in self.line_profiles:
			self.addProfileToOpenLineProfilePlot(profile)

		activeProfile = self.line_profiles[self.active_line_profile_index]

		x1, y1 = activeProfile["start"]
		x2, y2 = activeProfile["end"]

		length = np.hypot(x2 - x1, y2 - y1)

		infoLabel = QLabel(
			"Selected profile %d    "
			"Start: (%.3f, %.3f) nm    "
			"End: (%.3f, %.3f) nm    "
			"Length: %.3f nm    "
			"Width: %d px"
			% (
				activeProfile["number"],
				x1,
				y1,
				x2,
				y2,
				length,
				activeProfile["width_pixels"]
			)
		)

		self.line_profile_plot_info_label = infoLabel

		saveButton = QPushButton("Save selected profile", dialog)
		saveButton.clicked.connect(self.saveLineProfile)

		saveAllButton = QPushButton("Save all profiles", dialog)
		saveAllButton.clicked.connect(self.saveAllLineProfiles)

		closeButton = QPushButton("Close", dialog)
		closeButton.clicked.connect(dialog.close)

		buttonLayout = QHBoxLayout()
		buttonLayout.addWidget(saveButton)
		buttonLayout.addWidget(saveAllButton)
		buttonLayout.addStretch(1)
		buttonLayout.addWidget(closeButton)

		layout.addWidget(toolbar)
		layout.addWidget(canvas)
		layout.addWidget(profileControlsBox)
		layout.addWidget(infoLabel)
		layout.addLayout(buttonLayout)

		self.updateOpenLineProfileLegend()

		figure.tight_layout()
		canvas.draw()

		dialog.show()

	def updateOpenLineProfileLegend(self):
		if self.line_profile_plot_axis is None:
			return

		visibleLines = [
			line
			for line in self.line_profile_plot_lines.values()
			if line.get_visible()
		]

		visibleLines.extend(
			[
				line
				for line in self.line_profile_plot_experimental_lines.values()
				if line.get_visible()
			]
		)

		# also include the line thats currently being drawn
		if self.line_profile_plot_temp_line is not None:
			if self.line_profile_plot_temp_line.get_visible():
				visibleLines.append(self.line_profile_plot_temp_line)

		existingLegend = self.line_profile_plot_axis.get_legend()

		if existingLegend is not None:
			existingLegend.remove()

		if len(visibleLines) > 0:
			self.line_profile_plot_axis.legend(
				handles=visibleLines,
				labels=[line.get_label() for line in visibleLines]
			)


	def setOpenLineProfileVisibility(self, profileNumber, checked):
		visible = bool(checked)

		plotLine = self.line_profile_plot_lines.get(profileNumber)

		if plotLine is None:
			return

		plotLine.set_visible(visible)
		self.line_profile_plot_visibility[profileNumber] = visible

		self.updateOpenLineProfileLegend()

		if self.line_profile_plot_canvas is not None:
			self.line_profile_plot_canvas.draw_idle()

	def setOpenLineProfileExperimentalVisibility(self, profileNumber, checked):
		visible = bool(checked)

		plotLine = self.line_profile_plot_experimental_lines.get(profileNumber)

		if plotLine is None:
			return

		plotLine.set_visible(visible)
		self.line_profile_plot_experimental_visibility[profileNumber] = visible

		self.updateOpenLineProfileLegend()

		if self.line_profile_plot_canvas is not None:
			self.line_profile_plot_canvas.draw_idle()


	def setAllOpenLineProfileVisibility(self, visible):
		self.setAllOpenLineProfileSimulationVisibility(visible)

		if self.comparison_mode and self.experimental_data is not None:
			self.setAllOpenLineProfileExperimentalVisibility(visible)


	def setAllOpenLineProfileSimulationVisibility(self, visible):
		visible = bool(visible)

		for profileNumber, plotLine in self.line_profile_plot_lines.items():
			plotLine.set_visible(visible)
			self.line_profile_plot_visibility[profileNumber] = visible

			checkbox = self.line_profile_plot_checkboxes.get(profileNumber)

			if checkbox is not None:
				checkbox.blockSignals(True)
				checkbox.setChecked(visible)
				checkbox.blockSignals(False)

		self.updateOpenLineProfileLegend()

		if self.line_profile_plot_canvas is not None:
			self.line_profile_plot_canvas.draw_idle()


	def setAllOpenLineProfileExperimentalVisibility(self, visible):
		visible = bool(visible)

		for profileNumber, plotLine in self.line_profile_plot_experimental_lines.items():
			plotLine.set_visible(visible)
			self.line_profile_plot_experimental_visibility[profileNumber] = visible

			checkbox = self.line_profile_plot_experimental_checkboxes.get(
				profileNumber
			)

			if checkbox is not None:
				checkbox.blockSignals(True)
				checkbox.setChecked(visible)
				checkbox.blockSignals(False)

		self.updateOpenLineProfileLegend()

		if self.line_profile_plot_canvas is not None:
			self.line_profile_plot_canvas.draw_idle()


	def addProfileToOpenLineProfilePlot(self, profile):
		if self.line_profile_plot_axis is None:
			return

		if self.line_profile_plot_checkbox_layout is None:
			return

		if self.line_profile_plot_controls_box is None:
			return

		profileNumber = profile["number"]

		comparisonActive = (
			self.comparison_mode
			and self.experimental_data is not None
			and profile.get("experimental_values") is not None
		)

		experimentalVisible = self.line_profile_plot_experimental_visibility.get(profileNumber, True)

		self.line_profile_plot_experimental_visibility[profileNumber] = experimentalVisible

		simulationValues = profile["values"]

		if comparisonActive:
			simulationValues = self.normalizeLineProfileValues(simulationValues)

		# if this simulation profile already has a curve then update it
		existingLine = self.line_profile_plot_lines.get(profileNumber)

		if existingLine is not None:
			existingLine.set_data(
				profile["distance"],
				simulationValues
			)

			if comparisonActive:
				existingLine.set_label(f"Simulation {profileNumber}")
			else:
				existingLine.set_label(f"Profile {profileNumber}")

		else:
			visible = self.line_profile_plot_visibility.get(profileNumber, True)
			self.line_profile_plot_visibility[profileNumber] = visible

			# if this profile began as the temporary line being drawn then reuse that curve
			if self.line_profile_plot_temp_line is not None:
				plotLine = self.line_profile_plot_temp_line
				self.line_profile_plot_temp_line = None

				plotLine.set_data(
					profile["distance"],
					simulationValues
				)

				plotLine.set_color(profile["color"])

				if comparisonActive:
					plotLine.set_label(f"Simulation {profileNumber}")
				else:
					plotLine.set_label(f"Profile {profileNumber}")

				plotLine.set_visible(visible)

			else:
				if comparisonActive:
					label = f"Simulation {profileNumber}"
				else:
					label = f"Profile {profileNumber}"

				plotLine, = self.line_profile_plot_axis.plot(
					profile["distance"],
					simulationValues,
					color=profile["color"],
					linewidth=1.5,
					label=label,
					visible=visible
				)

			self.line_profile_plot_lines[profileNumber] = plotLine

		# add or update the experimental version of this same physical line
		if comparisonActive:
			experimentalDistance = profile.get("experimental_distance")
			experimentalValues = self.normalizeLineProfileValues(profile.get("experimental_values"))

			experimentalLine = self.line_profile_plot_experimental_lines.get(profileNumber)

			if experimentalLine is None:
				experimentalLine, = self.line_profile_plot_axis.plot(
					experimentalDistance,
					experimentalValues,
					color=profile["color"],
					linewidth=1.5,
					linestyle="--",
					label=f"Experimental {profileNumber}",
					visible=experimentalVisible
				)

				self.line_profile_plot_experimental_lines[profileNumber] = experimentalLine

			else:
				experimentalLine.set_data(
					experimentalDistance,
					experimentalValues
				)

				experimentalLine.set_color(profile["color"])
				experimentalLine.set_label(f"Experimental {profileNumber}")
				experimentalLine.set_visible(experimentalVisible)

		# create the simulation checkbox once
		if profileNumber not in self.line_profile_plot_checkboxes:
			visible = self.line_profile_plot_visibility.get(profileNumber, True)

			simulationCheckbox = QCheckBox(
				f"Profile {profileNumber}",
				self.line_profile_plot_controls_box
			)

			simulationCheckbox.setChecked(visible)

			simulationCheckbox.toggled.connect(
				lambda checked, number=profileNumber:
				self.setOpenLineProfileVisibility(number, checked)
			)

			if self.comparison_mode and self.experimental_data is not None:
				row = len(self.line_profile_plot_checkboxes) + 1
			else:
				row = len(self.line_profile_plot_checkboxes)

			self.line_profile_plot_checkbox_layout.addWidget(
				simulationCheckbox,
				row,
				0
			)

			self.line_profile_plot_checkboxes[
				profileNumber
			] = simulationCheckbox


		# create the exp checkbox once
		if (
			comparisonActive
			and profileNumber not in self.line_profile_plot_experimental_checkboxes
		):
			experimentalVisible = self.line_profile_plot_experimental_visibility.get(
				profileNumber,
				True
			)

			experimentalCheckbox = QCheckBox(
				f"Profile {profileNumber}",
				self.line_profile_plot_controls_box
			)

			experimentalCheckbox.setChecked(experimentalVisible)

			experimentalCheckbox.toggled.connect(
				lambda checked, number=profileNumber:
				self.setOpenLineProfileExperimentalVisibility(number, checked)
			)

			row = len(self.line_profile_plot_experimental_checkboxes) + 1

			self.line_profile_plot_checkbox_layout.addWidget(
				experimentalCheckbox,
				row,
				1
			)

			self.line_profile_plot_experimental_checkboxes[
				profileNumber
			] = experimentalCheckbox

		self.updateOpenLineProfileLegend()

		self.line_profile_plot_axis.relim()
		self.line_profile_plot_axis.autoscale_view()

		if self.line_profile_plot_canvas is not None:
			self.line_profile_plot_canvas.draw_idle()

	def refreshOpenLineProfilePlot(self):
		if self.line_profile_dialog is None or not self.line_profile_dialog.isVisible():
			return

		if self.line_profile_plot_axis is None or self.line_profile_plot_checkbox_layout is None:
			return

		# remove any temporary curve
		if self.line_profile_plot_temp_line is not None:
			try:
				self.line_profile_plot_temp_line.remove()
			except Exception:
				pass

			self.line_profile_plot_temp_line = None

		# remove the existing plotted curves
		for plotLine in list(self.line_profile_plot_lines.values()):
			try:
				plotLine.remove()
			except Exception:
				pass

		self.line_profile_plot_lines = {}

		for plotLine in list(self.line_profile_plot_experimental_lines.values()):
			try:
				plotLine.remove()
			except Exception:
				pass

		self.line_profile_plot_experimental_lines = {}

		# remove the existing profile checkboxes
		for checkbox in list(self.line_profile_plot_checkboxes.values()):
			self.line_profile_plot_checkbox_layout.removeWidget(checkbox)
			checkbox.deleteLater()

		self.line_profile_plot_checkboxes = {}

		for checkbox in list(
			self.line_profile_plot_experimental_checkboxes.values()
		):
			self.line_profile_plot_checkbox_layout.removeWidget(checkbox)
			checkbox.deleteLater()

		self.line_profile_plot_experimental_checkboxes = {}

		# re-add the currently stored profiles to the SAME popup.
		for profile in self.line_profiles:
			self.addProfileToOpenLineProfilePlot(profile)

		self.updateOpenLineProfileLegend()

		self.line_profile_plot_axis.relim()
		self.line_profile_plot_axis.autoscale_view()

		if self.line_profile_plot_canvas is not None:
			self.line_profile_plot_canvas.draw_idle()

	def updateOpenLineProfileInfo(self):
		if self.line_profile_plot_info_label is None:
			return

		if self.line_profile_dialog is None or not self.line_profile_dialog.isVisible():
			return

		if self.active_line_profile_index is None:
			return

		if self.active_line_profile_index < 0 or self.active_line_profile_index >= len(self.line_profiles):
			return

		profile = self.line_profiles[self.active_line_profile_index]

		x1, y1 = self.line_profile_start
		x2, y2 = self.line_profile_end

		length = np.hypot(x2 - x1, y2 - y1)

		self.line_profile_plot_info_label.setText(
			"Selected profile %d    "
			"Start: (%.3f, %.3f) nm    "
			"End: (%.3f, %.3f) nm    "
			"Length: %.3f nm    "
			"Width: %d px"
			% (
				profile["number"],
				x1,
				y1,
				x2,
				y2,
				length,
				self.line_profile_width_pixels
			)
		)

	def updateOpenLineProfilePlot(self):
		if self.line_profile_dialog is None:
			return

		if not self.line_profile_dialog.isVisible():
			return

		if self.active_line_profile_index is None:
			return

		if self.line_profile_distance is None or self.line_profile_values is None:
			return

		if self.line_profile_plot_axis is None or self.line_profile_plot_canvas is None:
			return

		if self.active_line_profile_index < 0 or self.active_line_profile_index >= len(self.line_profiles):
			return

		profile = self.line_profiles[self.active_line_profile_index]
		profileNumber = profile["number"]

		plotLine = self.line_profile_plot_lines.get(profileNumber)

		if plotLine is None:
			return

		simulationValues = self.line_profile_values

		if self.comparison_mode and self.experimental_data is not None:
			simulationValues = self.normalizeLineProfileValues(simulationValues)

		plotLine.set_data(
			self.line_profile_distance,
			simulationValues
		)

		experimentalLine = self.line_profile_plot_experimental_lines.get(
			profileNumber
		)

		if (
			experimentalLine is not None
			and self.line_profile_experimental_distance is not None
			and self.line_profile_experimental_values is not None
		):
			experimentalLine.set_data(
				self.line_profile_experimental_distance,
				self.normalizeLineProfileValues(
					self.line_profile_experimental_values
				)
			)

		self.line_profile_plot_axis.relim()
		self.line_profile_plot_axis.autoscale_view()

		self.line_profile_plot_canvas.draw_idle()

	def saveLineProfile(self):
		if self.active_line_profile_index is None:
			return

		if self.active_line_profile_index < 0 or self.active_line_profile_index >= len(self.line_profiles):
			return

		profile = self.line_profiles[self.active_line_profile_index]

		simulationDistance = profile.get("distance")
		simulationValues = profile.get("values")

		if simulationDistance is None or simulationValues is None:
			return

		fileName, _ = QFileDialog.getSaveFileName(
			self,
			"Save line profile",
			os.getcwd(),
			"CSV files (*.csv)"
		)

		if fileName == "":
			return

		if not fileName.lower().endswith(".csv"):
			fileName += ".csv"

		simulationDistance = np.asarray(simulationDistance, dtype=float)
		simulationValues = np.asarray(simulationValues, dtype=float)

		x1, y1 = profile["start"]
		x2, y2 = profile["end"]

		if self.comparison_mode and self.experimental_data is not None:
			experimentalDistance = profile.get("experimental_distance")
			experimentalValues = profile.get("experimental_values")

			if experimentalDistance is not None and experimentalValues is not None:
				experimentalDistance = np.asarray(experimentalDistance, dtype=float)
				experimentalValues = np.asarray(experimentalValues, dtype=float)

				maxLength = max(len(simulationDistance), len(experimentalDistance))

				simulationDistancePadded = np.full(maxLength, np.nan)
				simulationValuesPadded = np.full(maxLength, np.nan)
				experimentalDistancePadded = np.full(maxLength, np.nan)
				experimentalValuesPadded = np.full(maxLength, np.nan)

				simulationDistancePadded[:len(simulationDistance)] = simulationDistance
				simulationValuesPadded[:len(simulationValues)] = simulationValues
				experimentalDistancePadded[:len(experimentalDistance)] = experimentalDistance
				experimentalValuesPadded[:len(experimentalValues)] = experimentalValues

				data = np.column_stack((simulationDistancePadded, simulationValuesPadded, experimentalDistancePadded, experimentalValuesPadded))

				header = (
					"PyAtoms line profile\n"
					"profile_number=%d\n"
					"start_x_nm=%.8g, start_y_nm=%.8g\n"
					"end_x_nm=%.8g, end_y_nm=%.8g\n"
					"simulation_width_pixels=%d\n"
					"experimental_width_pixels=%s\n"
					"simulation_display=%s\n"
					"experimental_source=%s\n"
					"simulation_distance_nm,simulation_signal_arb_units,"
					"experimental_distance_nm,experimental_signal_arb_units"
					% (
						profile["number"],
						x1,
						y1,
						x2,
						y2,
						profile["width_pixels"],
						str(profile.get("experimental_width_pixels")),
						str(profile.get("source")),
						str(profile.get("experimental_source"))
					)
				)

			else:
				data = np.column_stack((simulationDistance, simulationValues))

				header = (
					"PyAtoms line profile\n"
					"profile_number=%d\n"
					"start_x_nm=%.8g, start_y_nm=%.8g\n"
					"end_x_nm=%.8g, end_y_nm=%.8g\n"
					"width_pixels=%d\n"
					"display=%s\n"
					"distance_nm,signal_arb_units"
					% (
						profile["number"],
						x1,
						y1,
						x2,
						y2,
						profile["width_pixels"],
						str(profile.get("source"))
					)
				)

		else:
			data = np.column_stack((simulationDistance, simulationValues))

			header = (
				"PyAtoms line profile\n"
				"profile_number=%d\n"
				"start_x_nm=%.8g, start_y_nm=%.8g\n"
				"end_x_nm=%.8g, end_y_nm=%.8g\n"
				"width_pixels=%d\n"
				"display=%s\n"
				"distance_nm,signal_arb_units"
				% (
					profile["number"],
					x1,
					y1,
					x2,
					y2,
					profile["width_pixels"],
					str(profile.get("source"))
				)
			)

		np.savetxt(
			fileName,
			data,
			delimiter=",",
			header=header,
			comments="# "
		)

	def saveAllLineProfiles(self):
		if len(self.line_profiles) == 0:
			return

		fileName, _ = QFileDialog.getSaveFileName(
			self,
			"Save all line profiles",
			os.getcwd(),
			"CSV files (*.csv)"
		)

		if fileName == "":
			return

		if not fileName.lower().endswith(".csv"):
			fileName += ".csv"

		comparisonActive = self.comparison_mode and self.experimental_data is not None

		columnArrays = []
		columnNames = []

		metadataLines = ["PyAtoms line profiles"]
		savedProfileCount = 0

		for profile in self.line_profiles:
			simulationDistance = profile.get("distance")
			simulationValues = profile.get("values")

			if simulationDistance is None or simulationValues is None:
				continue

			profileNumber = profile["number"]

			simulationDistance = np.asarray(simulationDistance, dtype=float)
			simulationValues = np.asarray(simulationValues, dtype=float)

			columnArrays.extend([simulationDistance, simulationValues])
			columnNames.extend([f"profile_{profileNumber}_simulation_distance_nm", f"profile_{profileNumber}_simulation_signal_arb_units"])

			x1, y1 = profile["start"]
			x2, y2 = profile["end"]

			simulationMetadata = (
				f"profile_{profileNumber}: "
				f"start_x_nm={x1:.8g}, start_y_nm={y1:.8g}, "
				f"end_x_nm={x2:.8g}, end_y_nm={y2:.8g}, "
				f"simulation_width_pixels={profile['width_pixels']}"
			)

			metadataLines.append(simulationMetadata)

			if comparisonActive:
				experimentalDistance = profile.get("experimental_distance")
				experimentalValues = profile.get("experimental_values")

				if experimentalDistance is None:
					experimentalDistance = np.asarray([], dtype=float)
				else:
					experimentalDistance = np.asarray(experimentalDistance, dtype=float)

				if experimentalValues is None:
					experimentalValues = np.asarray([], dtype=float)
				else:
					experimentalValues = np.asarray(experimentalValues, dtype=float)

				columnArrays.extend([experimentalDistance, experimentalValues])
				columnNames.extend([f"profile_{profileNumber}_experimental_distance_nm", f"profile_{profileNumber}_experimental_signal_arb_units"])

				experimentalMetadata = (
					f"profile_{profileNumber}_experimental: "
					f"width_pixels={profile.get('experimental_width_pixels')}, "
					f"source={profile.get('experimental_source')}"
				)

				metadataLines.append(experimentalMetadata)

			savedProfileCount += 1

		if savedProfileCount == 0:
			return

		metadataLines.insert(1, f"profile_count={savedProfileCount}")

		maxLength = max(len(column) for column in columnArrays)

		data = np.full((maxLength, len(columnArrays)), np.nan)

		for columnIndex, column in enumerate(columnArrays):
			data[:len(column), columnIndex] = column

		metadataLines.append(",".join(columnNames))
		header = "\n".join(metadataLines)

		np.savetxt(
			fileName,
			data,
			delimiter=",",
			header=header,
			comments="# "
		)

	def deleteSelectedLineProfile(self):
		if self.active_line_profile_index is None:
			return

		if len(self.line_profiles) == 0:
			return

		index = self.active_line_profile_index

		if index < 0 or index >= len(self.line_profiles):
			return

		profile = self.line_profiles[index]

		# preserve visibility for the profiles that will remain
		remainingVisibility = {}
		remainingExperimentalVisibility = {}

		newNumber = 1

		for oldIndex, remainingProfile in enumerate(self.line_profiles):
			if oldIndex == index:
				continue

			oldNumber = remainingProfile["number"]

			remainingVisibility[newNumber] = self.line_profile_plot_visibility.get(
				oldNumber,
				True
			)

			remainingExperimentalVisibility[
				newNumber
			] = self.line_profile_plot_experimental_visibility.get(
				oldNumber,
				True
			)

			newNumber += 1

		# remvoe the selected profile's artists
		for artistName in (
			"line_artist",
			"start_artist",
			"end_artist",
			"label_artist"
		):
			artist = profile.get(artistName)

			if artist is not None:
				try:
					artist.remove()
				except Exception:
					pass

		# remove the profile from storage
		self.line_profiles.pop(index)

		# renumber the remaining profiles
		for number, remainingProfile in enumerate(self.line_profiles, start=1):
			remainingProfile["number"] = number

			labelArtist = remainingProfile.get("label_artist")

			if labelArtist is not None:
				labelArtist.set_text(str(number))

		self.line_profile_next_number = len(self.line_profiles) + 1
		self.line_profile_plot_visibility = remainingVisibility
		self.line_profile_plot_experimental_visibility = remainingExperimentalVisibility

		self.refreshLineProfileTable()

		# nothing remains
		self.active_line_profile_index = None

		self.line_profile_start = None
		self.line_profile_end = None

		self.line_profile_distance = None
		self.line_profile_values = None
		self.line_profile_source = None
		self.line_profile_color = None

		self.line_profile_artist = None
		self.line_profile_start_artist = None
		self.line_profile_end_artist = None


		if len(self.line_profiles) == 0:
			self.line_profile_show_btn.setEnabled(False)
			self.line_profile_delete_btn.setEnabled(False)

			self.line_profile_status_label.setText("No line selected.")

			if self.line_profile_dialog is not None:
				try:
					self.line_profile_dialog.close()
				except Exception:
					pass

				self.line_profile_dialog = None

			self.redrawExperimentalLineProfiles()

			self.canvas.draw_idle()

			return

		# select the closest remaining profile
		newIndex = min(index, len(self.line_profiles) - 1)

		self.activateLineProfile(newIndex)
		self.refreshOpenLineProfilePlot()
		self.redrawExperimentalLineProfiles()

		self.canvas.draw_idle()


	def clearLineProfile(self):

		# remove every stored line profile
		for profile in self.line_profiles:
			for artistName in (
				"line_artist",
				"start_artist",
				"end_artist",
				"label_artist"
			):
				artist = profile.get(artistName)

				if artist is not None:
					try:
						artist.remove()
					except Exception:
						pass

		# also remove anything currently referenced by the active single profile state
		self.removeLineProfileArtists()

		# stop listening for endpoint-dragging events
		self.disconnectLineProfileEditConnections()

		# clear dragging state
		self.line_profile_dragging_endpoint = None
		self.line_profile_drag_start_mouse = None
		self.line_profile_drag_start_start = None
		self.line_profile_drag_start_end = None

		self.line_profile_preview = None

		# clear stored line coordinates
		self.line_profile_start = None
		self.line_profile_end = None

		self.line_profiles = []
		self.active_line_profile_index = None
		self.line_profile_next_number = 1

		self.line_profile_plot_visibility = {}
		self.line_profile_plot_experimental_visibility = {}

		self.refreshLineProfileTable()

		# clear stored profile data
		self.line_profile_distance = None
		self.line_profile_values = None
		self.line_profile_source = None
		self.line_profile_color = None
		# disable Show profile because there is no line anymore
		self.line_profile_show_btn.setEnabled(False)
		self.line_profile_delete_btn.setEnabled(False)

		self.line_profile_status_label.setText("No line selected.")

		# close the profile popup if it is open
		if self.line_profile_dialog is not None:
			try:
				self.line_profile_dialog.close()
			except Exception:
				pass

			self.line_profile_dialog = None

		self.clearExperimentalLineProfileArtists()

		if hasattr(self, "experimental_canvas"):
			self.experimental_canvas.draw_idle()

		self.canvas.draw_idle()

	def updateMoireCalcTabHeight(self):
		return

	def updateInverseMoirePair(self):
		"""
		Update the inverse calculator for the selected layer pair.
		"""

		selected_pair = self.inverse_pair_selector.currentText()

		# clear the old calculated result
		self.moire_result_name = None
		self.moire_result_value = None
		self.inverse_apply_button.setEnabled(False)

		if selected_pair == "Layers 1–2":
			first_layer = 1
			second_layer = 2

			first_lattice = self.a
			second_lattice = self.b
			twist_angle = self.theta_tw

		elif selected_pair == "Layers 2–3":
			first_layer = 2
			second_layer = 3

			first_lattice = self.b
			second_lattice = self.c
			twist_angle = self.theta_tw2

		elif selected_pair == "Layers 1–3":
			first_layer = 1
			second_layer = 3

			first_lattice = self.a
			second_lattice = self.c
			twist_angle = self.theta_tw + self.theta_tw2

		else:
			return

		# update the labels based on the selected pair
		self.inverse_lattice1_label.setText(
			f"Layer {first_layer} lattice constant:"
		)

		self.inverse_lattice2_label.setText(
			f"Layer {second_layer} lattice constant:"
		)

		self.inverse_twist12_label.setText(
			f"Relative twist angle θ<sub>{first_layer}{second_layer}<sub>:"
		)

		self.inverse_moire12_label.setText(
			f"Moiré wavelength λ<sub>{first_layer}{second_layer}<sub>:"
		)

		# grab the current values from the main lattice settings
		self.inverse_lattice1_input.setText(
			f"{first_lattice:.3f}"
		)

		self.inverse_lattice2_input.setText(
			f"{second_lattice:.3f}"
		)

		self.inverse_twist12_input.setText(
			f"{twist_angle:.3f}"
		)

		# calculate and display the current moire wavelength
		wavelength = calculateMoireWavelength(
			first_lattice,
			second_lattice,
			twist_angle
		)

		if np.isinf(wavelength):
			self.inverse_moire12_input.setText("∞")
		else:
			self.inverse_moire12_input.setText(
				f"{wavelength:.3f}"
			)

		self.inverse_status_label.setText(
			"Leave one field blank to solve for it."
		)

	def updateMoireCalcDisplays(self):
		"""
		Update the forward moire calculator using the current
		lattice constants, lattice types, and relative angles.
		"""

		# dont try to update the calculator if it hasnt been created yet
		if not hasattr(self, "moire_lattice1_display"):
			return

		# update the displayed lattice values
		self.moire_lattice1_display.setText(str(self.a))
		self.moire_lattice2_display.setText(str(self.b))
		self.moire_twist12_display.setText(str(self.theta_tw))

		self.moire_lattice3_display.setText(str(self.c))
		self.moire_twist23_display.setText(str(self.theta_tw2))

		# check which pairs have different lattice symmetries
		pair12_mixed = self.lattice1 != self.lattice2
		pair23_mixed = self.lattice2 != self.lattice3
		pair13_mixed = self.lattice1 != self.lattice3

		trilayer_visible = self.trilayer.isChecked()

		# calculate the scalar moire wavelength for layers 1 and 2
		wavelength12 = calculateMoireWavelength(self.a, self.b, self.theta_tw)

		# hide the usual scalar wavelength if the lattices have different symmetries
		self.moire12_label.setVisible(not pair12_mixed)
		self.moire_wavelength12_display.setVisible(not pair12_mixed)
		self.moire12_unit.setVisible(not pair12_mixed)

		if not pair12_mixed:
			if np.isinf(wavelength12):
				self.moire_wavelength12_display.setText("∞")
			else:
				self.moire_wavelength12_display.setText(f"{wavelength12:.3f}")

		# calculate the scalar moire wavelength for layers 2 and 3
		wavelength23 = calculateMoireWavelength(self.b, self.c, self.theta_tw2)

		# only show these rows if we're in trilayer mode and the pair has the same symmetry
		show_wavelength23 = trilayer_visible and not pair23_mixed

		self.moire23_label.setVisible(show_wavelength23)
		self.moire_wavelength23_display.setVisible(show_wavelength23)
		self.moire23_unit.setVisible(show_wavelength23)

		if not pair23_mixed:
			if np.isinf(wavelength23):
				self.moire_wavelength23_display.setText("∞")
			else:
				self.moire_wavelength23_display.setText(f"{wavelength23:.3f}")

		# the relative angle between layers 1 and 3 is the sum of the two twist angles
		theta13 = self.theta_tw + self.theta_tw2
		self.moire_twist13_display.setText(f"{theta13:.3f}")

		# calculate the scalar moire wavelength for layers 1 and 3
		wavelength13 = calculateMoireWavelength(self.a, self.c, theta13)

		# only show these rows if we're in trilayer mode and the pair has the same symmetry
		show_wavelength13 = trilayer_visible and not pair13_mixed

		self.moire13_label.setVisible(show_wavelength13)
		self.moire_wavelength13_display.setVisible(show_wavelength13)
		self.moire13_unit.setVisible(show_wavelength13)

		if not pair13_mixed:
			if np.isinf(wavelength13):
				self.moire_wavelength13_display.setText("∞")
			else:
				self.moire_wavelength13_display.setText(f"{wavelength13:.3f}")

		# collect the results for mixed lattices separately -->
		# we cant fully describe the moire of a mixed pair with just one wavelength
		mixed_results = []

		def addMixedPairResults(pair_name, lattice_type1, lattice_type2, lattice_constant1, lattice_constant2, twist_angle):
			"""
			Add the longest first-shell components when the pair
			contains different lattice types.
			"""

			if lattice_type1 == lattice_type2:
				return

			supported_types = ("Hexagonal", "Square", "Stripes")

			if lattice_type1 not in supported_types or lattice_type2 not in supported_types:
				return

			components = calculateMixedMoireComponents(lattice_type1, lattice_type2, lattice_constant1, lattice_constant2, twist_angle, number_of_components=3)

			component_lines = []

			for index, component in enumerate(components, start=1):
				display_fringe_angle = round(component["fringe_angle"], 1) % 180
				component_lines.append(f"  {index}. λ = {component['wavelength']:.3f} nm, fringe direction = {display_fringe_angle:.1f}°")

			mixed_results.append(f"Layers {pair_name} ({lattice_type1}–{lattice_type2}):\n" + "\n".join(component_lines))

		# always check layers 1 and 2 when we're in bilayer or trilayer mode
		if self.moireBtn in ("Bilayer", "Trilayer"):
			addMixedPairResults("1–2", self.lattice1, self.lattice2, self.a, self.b, self.theta_tw)

		# only need to check the other two pairs in trilayer mode
		if self.moireBtn == "Trilayer":
			addMixedPairResults("2–3", self.lattice2, self.lattice3, self.b, self.c, self.theta_tw2)
			addMixedPairResults("1–3", self.lattice1, self.lattice3, self.a, self.c, theta13)

		# only show the mixed component section if its needed
		if mixed_results:
			self.mixed_moire_components_label.setText("Longest mixed-lattice components\n\n" + "\n\n".join(mixed_results))
			self.mixed_moire_components_label.show()

		else:
			self.mixed_moire_components_label.clear()
			self.mixed_moire_components_label.hide()

	def updateMoireCalcLayerVisibility(self):
		"""
		Show layer 3 calculations only in trilayer mode and prevent
		mixed pairs from displaying the misleading scalar wavelength.
		"""

		trilayer_visible = self.trilayer.isChecked()

		# only allow them to select a pair when all three layers are active
		if trilayer_visible:
			self.inverse_pair_selector.setEnabled(True)
		else:
			self.inverse_pair_selector.setCurrentText("Layers 1–2")
			self.inverse_pair_selector.setEnabled(False)

		# check whether the two lattices in each pair have different symmetries
		pair12_mixed = self.lattice1 != self.lattice2
		pair23_mixed = self.lattice2 != self.lattice3
		pair13_mixed = self.lattice1 != self.lattice3

		# hide the scalar wavelength for layers 1 and 2 if its a mixed pair
		self.moire12_label.setVisible(not pair12_mixed)
		self.moire_wavelength12_display.setVisible(not pair12_mixed)
		self.moire12_unit.setVisible(not pair12_mixed)

		# show layer 3 and its angle if trilayer is selected
		self.moire_lattice3_label.setVisible(trilayer_visible)
		self.moire_lattice3_display.setVisible(trilayer_visible)
		self.moire_lattice3_unit.setVisible(trilayer_visible)

		self.moire_twist23_label.setVisible(trilayer_visible)
		self.moire_twist23_display.setVisible(trilayer_visible)
		self.moire_twist23_unit.setVisible(trilayer_visible)

		# hide the 2-3 wavelength if the lattices have different symmetries
		self.moire23_label.setVisible(trilayer_visible and not pair23_mixed)
		self.moire_wavelength23_display.setVisible(trilayer_visible and not pair23_mixed)
		self.moire23_unit.setVisible(trilayer_visible and not pair23_mixed)

		self.moire_twist13_label.setVisible(trilayer_visible)
		self.moire_twist13_display.setVisible(trilayer_visible)
		self.moire_twist13_unit.setVisible(trilayer_visible)

		# same thing for the 1-3 wavelength
		self.moire13_label.setVisible(trilayer_visible and not pair13_mixed)
		self.moire_wavelength13_display.setVisible(trilayer_visible and not pair13_mixed)
		self.moire13_unit.setVisible(trilayer_visible and not pair13_mixed)

		for row in range(6):
			self.moire_forward_layout.setRowStretch(row, 0)

		visible_rows = [
			0, # layer 1 lattice constant
			1, # layer 2 lattice constant
			2 # twist 12
		]

		# row 3 contains lambda12 unless that pair is mixed
		if not pair12_mixed:
			visible_rows.append(3)

		if trilayer_visible:
			if 3 not in visible_rows:
				visible_rows.append(3)

			# row 4 contains lambda13 when that sclar result is valid
			if not pair13_mixed:
				visible_rows.append(4)

		for row in visible_rows:
			self.moire_forward_layout.setRowStretch(row, 1)

		# update the results when switching modes
		self.updateMoireCalcDisplays()

		QTimer.singleShot(0, self.updateMoireCalcTabHeight)

	def findMissingMoireValue(self):
		"""
		Calculate the single missing inverse-calculator value.

		Mathematical expressions such as "0.4 + 1" are accepted.
		The result can only be applied to the main lattice settings
		when it is unambiguous.
		"""

		# clear the result from the last calculation
		self.moire_result_name = None
		self.moire_result_value = None
		self.inverse_apply_button.setEnabled(False)

		inputs = {
			"Layer 1 lattice constant": self.inverse_lattice1_input.text().strip(),
			"Layer 2 lattice constant": self.inverse_lattice2_input.text().strip(),
			"Relative twist angle": self.inverse_twist12_input.text().strip(),
			"Moiré wavelength": self.inverse_moire12_input.text().strip()
		}

		# figure out which field(s) the user left empty
		missing_values = [
			name for name, value in inputs.items()
			if value == ""
		]

		# we need exactly ONE empty field to solve for
		if len(missing_values) == 0:
			self.inverse_status_label.setText("Leave one field blank.")
			return

		if len(missing_values) > 1:
			self.inverse_status_label.setText("Enter three values.")
			return

		# evaluate the other fields instead of just converting to float so things like
		# "0.4 + 1" can still be typed in
		values = {}

		for name, text in inputs.items():
			if text == "":
				values[name] = None
				continue

			try:
				value = eval(
					text,
					{"__builtins__": {}},
					{}
				)
			except (
				SyntaxError,
				NameError,
				TypeError,
				ZeroDivisionError
			):
				self.inverse_status_label.setText(
					f"{name} must be a valid number or expression."
				)
				return

			# dont accept strings, lists, complex numbers, booleans, etc
			if type(value) not in (int, float):
				self.inverse_status_label.setText(
					f"{name} must produce a real number."
				)
				return

			values[name] = value

		missing_value = missing_values[0]

		# calculate the moire wavelength
		if missing_value == "Moiré wavelength":
			wavelength = calculateMoireWavelength(
				values["Layer 1 lattice constant"],
				values["Layer 2 lattice constant"],
				values["Relative twist angle"]
			)

			if np.isinf(wavelength):
				self.inverse_moire12_input.setText("∞")
				self.inverse_status_label.setText("Infinite wavelength cannot be applied.")
				return

			self.inverse_moire12_input.setText(f"{wavelength:.3f}")

			# store the completed calculation so all pair values can be applied
			self.moire_result_name = "Moiré wavelength"
			self.moire_result_value = wavelength
			self.inverse_apply_button.setEnabled(True)

			# the moire wavelength isnt a direct input for generating the image
			self.inverse_status_label.setText(
				"Calculated moiré wavelength."
			)
			return

		# calculate the relative twist angle
		if missing_value == "Relative twist angle":
			try:
				twist_angle = calculateMoireTwistAngle(
					values["Layer 1 lattice constant"],
					values["Layer 2 lattice constant"],
					values["Moiré wavelength"]
				)
			except ValueError as error:
				self.inverse_status_label.setText(str(error))
				return

			self.inverse_twist12_input.setText(
				f"{twist_angle:.3f}"
			)

			self.moire_result_name = "Relative twist angle"
			self.moire_result_value = twist_angle
			self.inverse_apply_button.setEnabled(True)

			self.inverse_status_label.setText(
				"Calculated twist-angle magnitude."
			)
			return

		# solve for the lattice constant of layer 1
		if missing_value == "Layer 1 lattice constant":
			try:
				solutions = calculateMoireLatticeConstant(
					values["Layer 2 lattice constant"],
					values["Relative twist angle"],
					values["Moiré wavelength"]
				)
			except ValueError as error:
				self.inverse_status_label.setText(str(error))
				return

			# if the solutions round to the same displayed value then we only need to show one
			display_solutions = []

			for solution in solutions:
				rounded_solution = round(solution, 3)

				if rounded_solution not in display_solutions:
					display_solutions.append(rounded_solution)

			# fill the blank field with the single displayed solution
			if len(display_solutions) == 1:
				result = display_solutions[0]

				self.inverse_lattice1_input.setText(
					f"{result:.3f}"
				)

				self.moire_result_name = "Layer 1 lattice constant"
				self.moire_result_value = result
				self.inverse_apply_button.setEnabled(True)

				self.inverse_status_label.setText(
					"Calculated layer 1 lattice constant."
				)

			# if there are two different displayed solutions we dont want pyatoms picking one for the user
			else:
				formatted_solutions = " or ".join(
					f"{solution:.3f} nm"
					for solution in display_solutions
				)

				self.inverse_status_label.setText(
					f"Possible layer 1 values: {formatted_solutions}"
				)

			return

		# solve for the lattice constant of layer 2
		if missing_value == "Layer 2 lattice constant":
			try:
				solutions = calculateMoireLatticeConstant(
					values["Layer 1 lattice constant"],
					values["Relative twist angle"],
					values["Moiré wavelength"]
				)
			except ValueError as error:
				self.inverse_status_label.setText(str(error))
				return

			# if the solutions round to the same displayed value then we only need to show one
			display_solutions = []

			for solution in solutions:
				rounded_solution = round(solution, 3)

				if rounded_solution not in display_solutions:
					display_solutions.append(rounded_solution)

			# fill the blank field with the single displayed solution
			if len(display_solutions) == 1:
				result = display_solutions[0]

				self.inverse_lattice2_input.setText(
					f"{result:.3f}"
				)

				self.moire_result_name = "Layer 2 lattice constant"
				self.moire_result_value = result
				self.inverse_apply_button.setEnabled(True)

				self.inverse_status_label.setText(
					"Calculated layer 2 lattice constant."
				)

			# same as above --> dont pick a solution for the user if two different values are possible
			else:
				formatted_solutions = " or ".join(
					f"{solution:.3f} nm"
					for solution in display_solutions
				)

				self.inverse_status_label.setText(
					f"Possible layer 2 values: {formatted_solutions}"
				)

			return


	def applyMoireResult(self):
		"""
		Apply the completed inverse-calculator values to the
		selected pair of main lattice settings.
		"""

		try:
			first_lattice = float(
				self.inverse_lattice1_input.text()
			)

			second_lattice = float(
				self.inverse_lattice2_input.text()
			)

			twist_angle = float(
				self.inverse_twist12_input.text()
			)

		except ValueError:
			self.inverse_status_label.setText(
				"All applicable fields must contain one numeric value."
			)
			return

		selected_pair = self.inverse_pair_selector.currentText()

		# apply the values to layers 1 and 2
		if selected_pair == "Layers 1–2":
			self.a_input.setText(f"{first_lattice:.3f}")
			self.b_input.setText(f"{second_lattice:.3f}")
			self.thetatw_input.setText(f"{twist_angle:.3f}")

			self.update_a()
			self.update_b()
			self.updateThetaTw()

		# apply the values to layers 2 and 3
		elif selected_pair == "Layers 2–3":
			self.b_input.setText(f"{first_lattice:.3f}")
			self.c_input.setText(f"{second_lattice:.3f}")
			self.thetatw2_input.setText(f"{twist_angle:.3f}")

			self.update_b()
			self.update_c()
			self.updateThetaTw2()

		# apply the values to layers 1 and 3
		elif selected_pair == "Layers 1–3":
			# keep theta12 the same and calculate what theta23 needs to be
			# to give us the desired theta13
			twist23 = twist_angle - self.theta_tw

			self.a_input.setText(f"{first_lattice:.3f}")
			self.c_input.setText(f"{second_lattice:.3f}")
			self.thetatw2_input.setText(f"{twist23:.3f}")

			self.update_a()
			self.update_c()
			self.updateThetaTw2()

		else:
			self.inverse_status_label.setText(
				"Select a valid layer pair."
			)
			return

		# keep the beginning of the text visible in the narrower fields
		self.a_input.setCursorPosition(0)
		self.b_input.setCursorPosition(0)
		self.c_input.setCursorPosition(0)
		self.thetatw_input.setCursorPosition(0)
		self.thetatw2_input.setCursorPosition(0)

		self.inverse_status_label.setText(
			f"Applied values to {selected_pair.lower()}."
		)

		self.inverse_apply_button.setEnabled(False)

	def update_map_calc(self):
		if (self.calc_map_btn).isChecked():
			# Calculate the estimated time it will take to take a spectroscopy map
			self.time_map_tot = (self.tps*self.pix*self.pix) + self.time_tot # This is the total time in seconds

			# Convert time in seconds to days, hours, mins:
			self.days_map = int(self.time_map_tot // (60*60*24)) # Calculate how many full days in the total time: mod by 60*60*24 bc 60 seconds in a minute, 60 mins in an hour, 24 hours in a day
			self.remain_map = self.time_map_tot - (self.days_map*86400) # Calculate time remaining after subtracting the hours we already accounted for
			self.hrs_map = int(self.remain_map // (60*60)) # Calculate the hours by modding by 60*60, bc 60 secs in a min, 60 min in an hour
			self.mins_map = int(self.time_map_tot - (self.days_map*60*60*24) - (60*60*self.hrs_map)) // 60 # Calculate the number of minutes after subtracting for the days/hours we already accounted for. mod by 60  bc 60 secs in a minute,
			## These calculations are correct, verified I got the right seconds --> days/hrs/mins from this website converter https://www.satsig.net/training/seconds-days-hours-minutes-calculator.htm

			self.map_eta_label.setText("Est. time: " + str(self.days_map) + 'd' + str(self.hrs_map) + 'h' + str(self.mins_map) + 'm')

		else:
			pass

	def update_tps(self):


		if self.calc_map_btn.isChecked():
			try: 	# I used eval() instead of float() in case an input is a mathematical expression like '3.2-1.9'
					# https://stackoverflow.com/questions/9383740/what-does-pythons-eval-do
				self.tps = eval(self.tps_input.text()) #float(self.a_input.text())
				self.tps_input.setPlaceholderText(str(self.tps))

				self.update_map_calc()
				self.harry_counter += 1
				self.updateHarryCounter()


			except:
				# try/except to handle errors in case the input is a string, so it doesnt just crash, instead it pops up an error window
				# https://www.w3schools.com/python/python_try_except.asp
				# Pop up button syntax: https://pythonprogramminglanguage.com/pyqt5-message-box/
				self.tps_error = QMessageBox()
				self.tps_error.setWindowTitle("Error")
				self.tps_error.setText("Type in a number or numerical expression.")
				self.tps_error.setInformativeText("Your input for time per spectra is: " +  str(self.tps_input.text()))
				self.tps_error.setIcon(QMessageBox.Warning)
				self.tps_error.setStandardButtons(QMessageBox.Retry)
				x = self.tps_error.exec()
		else:
			pass

	def initLattice1Parameters(self):

		lat1groupBox = QGroupBox("Lattice 1")


		# Add tabs to save space. 1 tab for lattice parameters (symmetry, periodicity, honeycomb/dots), the other for strain
		# https://pythonspot.com/pyqt5-tabs/
		self.lat1tabs = QTabWidget(self)

		self.tab1a = QWidget(self)
		self.tab2a = QWidget(self)
		self.tab3a = QWidget(self)
		self.lat1tabs.addTab(self.tab1a, "Parameters")
		self.lat1tabs.addTab(self.tab3a, "Sublattices")
		self.lat1tabs.addTab(self.tab2a, "Strain")

		self.tab3a.setToolTip("Only works for hexagonal lattices")




		# # # # # # # # # # # # # # # # # # # #
		### Pick lattice 1 symmetry ###
		self.symm_label = QLabel("Symmetry:", self)
		self.symm_label.setToolTip("Choose symmetry of first lattice")
		self.hex1btn = QRadioButton("Triangular/Hexagonal")
		self.sq1btn = QRadioButton("Square")
		self.stripe1btn = QRadioButton("Stripes")

		self.hex1btn.setChecked(True)

		self.hex1btn.setToolTip("Create triangular/hexagonal lattice")
		self.sq1btn.setToolTip("Create square lattice")
		self.stripe1btn.setToolTip("Create a one-dimensional periodic stripe modulation")

		# Connect btn to update functions when clicked https://www.tutorialspoint.com/pyqt/pyqt_qpushbutton_widget.htm
		self.hex1btn.toggled.connect(self.updateLattice1)
		self.sq1btn.toggled.connect(self.updateLattice1)
		self.stripe1btn.toggled.connect(self.updateLattice1)

		# Create QButtonGroup to be mutually exclusive w the honeycomb buttons, from https://www.programcreek.com/python/example/108083/PyQt5.QtWidgets.QButtonGroup
		self.symm_btn_group = QButtonGroup(self)
		self.symm_btn_group.addButton(self.hex1btn)
		self.symm_btn_group.addButton(self.sq1btn)
		self.symm_btn_group.addButton(self.stripe1btn)

		h1box = QHBoxLayout(self)
		h1box.addWidget(self.hex1btn)
		h1box.addWidget(self.sq1btn)
		h1box.addWidget(self.stripe1btn)

		# Add symmetry button widgets
		self.tab1a.layout = QVBoxLayout(self)
		self.tab1a.layout.addWidget(self.symm_label)
		self.tab1a.layout.addLayout(h1box)


		# # # # # # # # # # # # # # # # # # # #
		### Pick lattice 1 periodicity a ###
		self.a_param_label = QLabel("Lattice constant (nm)", self)
		self.a_param_label.setToolTip("Periodicity of 1st lattice (spacing between atoms) or stripe modulation in nm")
		self.a_label = QLabel("a:", self)
		self.a_label.setToolTip("Periodicity of 1st lattice (spacing between atoms) or stripe modulation in nm")
		self.a_input = QLineEdit(self)
		self.a_input.returnPressed.connect(self.update_a) # Connect this intput dialog whenever the enter/return/tab button is pressed or you click away from the widget box
		self.a_input.setPlaceholderText(str(self.a))
		self.a_input.setToolTip("Periodicity of 1st lattice (spacing between atoms) or stripe modulation in nm")
		self.a_input.setMinimumWidth(85)

		# Define label to display the value of the slider next to the slider
		self.a_nm_Label = QLabel(" nm", self) # Display the corrected value. only up to 2 decimal pts
		# self.a_nm_Label.setAlignment(Qt.AlignCenter | Qt.AlignVCenter)
		self.a_nm_Label.setMinimumWidth(30)

		self.a_btn = QPushButton("Go", self) # Create a QPushButton so users can press enter and/or click this button to update! connect to the same update function!
		self.a_btn.clicked.connect(self.update_a)
		self.a_btn.setAutoDefault(False)


		h2box = QHBoxLayout(self)
		h2box.addWidget(self.a_label)
		h2box.addWidget(self.a_input)
		h2box.addWidget(self.a_nm_Label)
		h2box.addWidget(self.a_btn)


		# Add lattice constant a widgets to the tab 1
		self.tab1a.layout.addWidget(self.a_param_label)
		self.tab1a.layout.addLayout(h2box)






		# # # # # # # # # # # # # # # # # # # #
		### Pick strain on lattice 1 ###

		self.strain1_frame_label = QLabel("Reference framce:")
		self.strain1_frame_dropdown = QComboBox(self)
		self.strain1_frame_dropdown.addItems(["Local lattice axes", "Global image axes"])
		self.strain1_frame_dropdown.setToolTip("Local: strain axes rotate with the lattice. Global: strain axes stay fixed to the image x/y axes.")
		self.strain1_frame_dropdown.currentTextChanged.connect(self.update_strain1_frame)

		strain1_frame_box = QHBoxLayout(self)
		strain1_frame_box.addWidget(self.strain1_frame_label)
		strain1_frame_box.addWidget(self.strain1_frame_dropdown)

		self.strain1_label = QLabel("Strain (in percent, i.e. 3%)")

		# e11 input
		self.e11_input = QLineEdit(self)
		self.e11_input.setPlaceholderText(str(self.e11))
		self.e11_input.setFixedWidth(60)
		self.e11_label = QLabel("e<sub>11</sub>", self)
		self.e11_SliderLabel = QLabel(str("%"), self)
		self.e11_input.returnPressed.connect(self.update_e11)
		self.e11_btn = QPushButton("Go", self) # Create a QPushButton so users can press enter and/or click this button to update! connect to the same update function!
		self.e11_btn.clicked.connect(self.update_e11)
		self.e11_btn.setAutoDefault(False)
		self.e11_label.setToolTip("Strain tensor elements")
		self.e11_input.setToolTip("Strain tensor elements")

		# e12 input
		self.e12_input = QLineEdit(self)
		self.e12_input.setPlaceholderText(str(self.e12))
		self.e12_input.setFixedWidth(60)
		self.e12_label = QLabel("e<sub>12</sub>", self)
		self.e12_SliderLabel = QLabel(str("%"), self)
		self.e12_input.returnPressed.connect(self.update_e12)
		self.e12_btn = QPushButton("Go", self) # Create a QPushButton so users can press enter and/or click this button to update! connect to the same update function!
		self.e12_btn.clicked.connect(self.update_e12)
		self.e12_btn.setAutoDefault(False)
		self.e12_label.setToolTip("Strain tensor elements")
		self.e12_input.setToolTip("Strain tensor elements")

		# e22 input
		self.e22_input = QLineEdit(self)
		self.e22_input.setPlaceholderText(str(self.e22))
		self.e22_input.setFixedWidth(60)
		self.e22_label = QLabel("e<sub>22</sub>", self)
		self.e22_SliderLabel = QLabel(str("%"), self)
		self.e22_input.returnPressed.connect(self.update_e22)
		self.e22_btn = QPushButton("Go", self) # Create a QPushButton so users can press enter and/or click this button to update! connect to the same update function!
		self.e22_btn.clicked.connect(self.update_e22)
		self.e22_btn.setAutoDefault(False)
		self.e22_label.setToolTip("Strain tensor elements")
		self.e22_input.setToolTip("Strain tensor elements")


		h3box = QHBoxLayout(self)
		h3box.addWidget(self.e11_label)
		h3box.addWidget(self.e11_input)
		h3box.addWidget(self.e11_SliderLabel)
		h3box.addWidget(self.e11_btn)


		h4box = QHBoxLayout(self)
		h4box.addWidget(self.e12_label)
		h4box.addWidget(self.e12_input)
		h4box.addWidget(self.e12_SliderLabel)
		h4box.addWidget(self.e12_btn)


		h5box = QHBoxLayout(self)
		h5box.addWidget(self.e22_label)
		h5box.addWidget(self.e22_input)
		h5box.addWidget(self.e22_SliderLabel)
		h5box.addWidget(self.e22_btn)


		# Put all the strain widgets into tab2
		self.tab2a.layout = QVBoxLayout(self)
		self.tab2a.layout.addLayout(strain1_frame_box)
		self.tab2a.layout.addWidget(self.strain1_label)
		self.tab2a.layout.addLayout(h3box)
		self.tab2a.layout.addLayout(h4box)
		self.tab2a.layout.addLayout(h5box)





		# # # # # # # # # # # # # # # # # # # # #
		# ### Pick origin site for lattice 1 ###
		self.origin1label = QLabel("Lattice site at origin")

		# Create radiobuttons
		self.hollowsite1 = QRadioButton("Hollow")
		self.Asite1 = QRadioButton("A-site")
		self.Bsite1 = QRadioButton("B-site")

		self.hollowsite1.setChecked(True)

		# Set hover tool tips
		self.origin1label.setToolTip("Only works for hexagonal lattices.")
		self.hollowsite1.setToolTip("No atom at the origin")
		self.Asite1.setToolTip("A-atom at the origin")
		self.Bsite1.setToolTip("B-atom at the origin")

		# # Create QButtonGroup to be mutually exclusive  buttons. This is all u have to do for them to work correctly!
		self.origin1_group = QButtonGroup(self)
		self.origin1_group.addButton(self.hollowsite1)
		self.origin1_group.addButton(self.Asite1)
		self.origin1_group.addButton(self.Bsite1)

		# ### IMPORTANTTTT: have to connect all buttons to the same update__button function so theyll be like mutually exclusive. so if you click one, it means the others are set to false, etc. this is defined in the updating function
		self.hollowsite1.toggled.connect(self.updateOrigin1)
		self.Asite1.toggled.connect(self.updateOrigin1)
		self.Bsite1.toggled.connect(self.updateOrigin1)

		h6box = QHBoxLayout(self)
		h6box.addWidget(self.hollowsite1)
		h6box.addWidget(self.Asite1)
		h6box.addWidget(self.Bsite1)






		self.sublattices_label1 = QLabel("Pick strength of sublattices Z = A + B")
		self.sublattices_label2 = QLabel("Honeycomb lattice: alpha = beta \nTriangular lattice: \u03b1 = 1, \u03b2 = 0")


		self.sublattices_label = QLabel("\nWeight of sublattices")
		self.sublattices_label.setToolTip("Only works if hexagonal symmetry is selected.\nHoneycomb lattice: \u03b1 = \u03b2 \nTriangular lattice: \u03b1 = 1, \u03b2 = 0")



		# # # # # # # # # # # # # # # # # # # #
		### Pick alpha1 weight of sublattice a ###
		# self.alpha1_param_label = QLabel("Lattice constant (nm)", self)
		# self.alpha1_param_label.setToolTip("Weight of sublattice a")
		self.alpha1_label = QLabel("\u03b1<sub>1</sub>:", self)
		self.alpha1_label.setToolTip("Weight of sublattice A")
		self.alpha1_input = QLineEdit(self)
		self.alpha1_input.returnPressed.connect(self.update_alpha1) # Connect this intput dialog whenever the enter/return/tab button is pressed or you click away from the widget box
		self.alpha1_input.setPlaceholderText(str(self.alpha1))
		self.alpha1_input.setToolTip("Weight of sublattice A")
		self.alpha1_input.setFixedWidth(60)


		self.alpha1_btn = QPushButton("Go", self) # Create a QPushButton so users can press enter and/or click this button to update! connect to the same update function!
		self.alpha1_btn.clicked.connect(self.update_alpha1)
		self.alpha1_btn.setAutoDefault(False)
		self.alpha1_btn.setToolTip("Weight of sublattice A")


		h7box = QHBoxLayout(self)
		h7box.addWidget(self.alpha1_label)
		h7box.addWidget(self.alpha1_input)
		h7box.addWidget(self.alpha1_btn)



		# # # # # # # # # # # # # # # # # # # #
		### Pick beta1 weight of sublattice b ###
		# self.beta1_param_label = QLabel("Lattice constant (nm)", self)
		# self.beta1_param_label.setToolTip("Weight of sublattice B")
		self.beta1_label = QLabel("\u03b2<sub>1</sub>:", self)
		self.beta1_label.setToolTip("Weight of sublattice B")
		self.beta1_input = QLineEdit(self)
		self.beta1_input.returnPressed.connect(self.update_beta1) # Connect this intput dialog whenever the enter/return/tab button is pressed or you click away from the widget box
		self.beta1_input.setPlaceholderText(str(self.beta1))
		self.beta1_input.setToolTip("Weight of sublattice B")
		self.beta1_input.setFixedWidth(60)


		self.beta1_btn = QPushButton("Go", self) # Create a QPushButton so users can press enter and/or click this button to update! connect to the same update function!
		self.beta1_btn.clicked.connect(self.update_beta1)
		self.beta1_btn.setAutoDefault(False)
		self.beta1_btn.setToolTip("Weight of sublattice B")


		h8box = QHBoxLayout(self)
		h8box.addWidget(self.beta1_label)
		h8box.addWidget(self.beta1_input)
		h8box.addWidget(self.beta1_btn)








		# Add honeycomb/dots button widgets to the tab 3
		self.tab3a.layout = QVBoxLayout(self)
		self.tab3a.layout.addWidget(self.origin1label)
		self.tab3a.layout.addLayout(h6box)

		self.tab3a.layout.addWidget(self.sublattices_label)
		self.tab3a.layout.addLayout(h7box)
		self.tab3a.layout.addLayout(h8box)





		# Set the layouts for each tab...
		self.tab1a.setLayout(self.tab1a.layout)
		self.tab1a.layout.setSpacing(1)
		self.tab2a.setLayout(self.tab2a.layout)
		self.tab2a.layout.setSpacing(1)
		self.tab3a.setLayout(self.tab3a.layout)
		self.tab3a.layout.setSpacing(1)


		vlayout = QVBoxLayout(self)
		vlayout.addWidget(self.lat1tabs)
		lat1groupBox.setLayout(vlayout)
		vlayout.setSpacing(1)


		return lat1groupBox

	def initLattice2Parameters(self):
		lat2groupBox = QGroupBox("Lattice 2")
		# lat2groupbox.setToolTip("Parameters for 2nd lattice when simulating a Moire lattice.\nChanging these values will not affect the image unless the 'Yes' button in Moire lattice is selected.")

		# Add tabs to save space. 1 tab for lattice parameters (symmetry, periodicity, honeycomb/dots), the other for strain
		# https://pythonspot.com/pyqt5-tabs/
		self.lat2tabs = QTabWidget(self)

		self.tab1b = QWidget(self)
		self.tab2b = QWidget(self)
		self.tab3b = QWidget(self)
		self.lat2tabs.addTab(self.tab1b, "Parameters")
		self.lat2tabs.addTab(self.tab3b, "Sublattices")
		self.lat2tabs.addTab(self.tab2b, "Strain")


		# # # # # # # # # # # # # # # # # # # #
		### Pick lattice 2 symmetry ###
		self.symm_label = QLabel("Symmetry:", self)
		self.symm_label.setToolTip("Choose symmetry of second lattice")
		self.hex2btn = QRadioButton("Triangular/Hexagonal")
		self.sq2btn = QRadioButton("Square")
		self.stripe2btn = QRadioButton("Stripes")

		self.hex2btn.setChecked(True)

		self.hex2btn.setToolTip("Create triangular/hexagonal lattice")
		self.sq2btn.setToolTip("Create square lattice")
		self.stripe2btn.setToolTip("Create a one-dimensional periodic stripe modulation")

		# Connect btn to update functions when clicked https://www.tutorialspoint.com/pyqt/pyqt_qpushbutton_widget.htm
		self.hex2btn.toggled.connect(self.updateLattice2)
		self.sq2btn.toggled.connect(self.updateLattice2)
		self.stripe2btn.toggled.connect(self.updateLattice2)

		# Create QButtonGroup to be mutually exclusive w the honeycomb buttons, from https://www.programcreek.com/python/example/108083/PyQt5.QtWidgets.QButtonGroup
		self.symm2_btn_group = QButtonGroup(self)
		self.symm2_btn_group.addButton(self.hex2btn)
		self.symm2_btn_group.addButton(self.sq2btn)
		self.symm2_btn_group.addButton(self.stripe2btn)

		h1box = QHBoxLayout(self)
		h1box.addWidget(self.hex2btn)
		h1box.addWidget(self.sq2btn)
		h1box.addWidget(self.stripe2btn)

		# Add symmetry button widgets to tab
		self.tab1b.layout = QVBoxLayout(self)
		self.tab1b.layout.addWidget(self.symm_label)
		self.tab1b.layout.addLayout(h1box)


		# # # # # # # # # # # # # # # # # # # #
		### Pick lattice 2 periodicity b ###
		self.b_param_label = QLabel("\nLattice constant (nm)", self)
		self.b_label = QLabel("b:", self)

		self.b_input = QLineEdit(self)
		self.b_input.returnPressed.connect(self.update_b) # Connect this intput dialog whenever the enter/return button is pressed
		self.b_input.setPlaceholderText(str(self.b))
		self.b_param_label.setToolTip("Periodicity of 2nd lattice (spacing between atoms) or stripe modulation in nm")
		self.b_label.setToolTip("Periodicity of 2nd lattice (spacing between atoms) or stripe modulation in nm")
		self.b_input.setToolTip("Periodicity of 2nd lattice (spacing between atoms) or stripe modulation in nm")

		self.b_input.setMinimumWidth(85)

		self.b_label.setMinimumHeight(15)
		self.b_input.setMinimumHeight(15)
		self.b_param_label.setMinimumHeight(15)

		# Define label to display the value of the slider next to the slider
		self.b_nm_Label = QLabel(" nm", self) # Display the corrected value. only up to 2 decimal pts

		self.b_nm_Label.setMinimumWidth(30)
		self.b_nm_Label.setMinimumHeight(15)

		self.b_btn = QPushButton("Go", self) # Create a QPushButton so users can press enter and/or click this button to update! connect to the same update function!
		self.b_btn.clicked.connect(self.update_b)
		self.b_btn.setAutoDefault(False)
		self.b_btn.setFixedWidth(60)
		self.b_btn.setMinimumHeight(15)

		h2box = QHBoxLayout(self)
		h2box.addWidget(self.b_label)
		h2box.addWidget(self.b_input)
		h2box.addWidget(self.b_nm_Label)
		h2box.addWidget(self.b_btn)

		# Add lattice constant a widgets to the tab 1
		self.tab1b.layout.addWidget(self.b_param_label)
		self.tab1b.layout.addLayout(h2box)



		# # # # # # # # # # # # # # # # # # # #
		### Twist angle ###
		self.thetatw_title = QLabel('Twist angle \u03b8<sub>12</sub>', self)
		self.thetatw_input = QLineEdit(self)
		self.thetatw_input.returnPressed.connect(self.updateThetaTw) # Connect this intput dialog whenever the enter/return button is pressed
		self.thetatw_input.setPlaceholderText(str(self.theta_tw))
		self.thetatw_input.setToolTip("Relative twist angle between 1st & 2nd lattice")
		self.thetatw_input.setFixedWidth(60)
		self.thetatw_input.setMinimumHeight(15)

		# Define label to display the value of the slider next to the slider
		self.thetatwLabel = QLabel(' deg', self)
		self.thetatwLabel.setAlignment(Qt.AlignCenter | Qt.AlignVCenter)

		self.thetatwLabel.setFixedWidth(30)
		self.thetatwLabel.setMinimumHeight(15)

		self.theta_tw_btn = QPushButton("Twist", self) # Create a QPushButton so users can press enter and/or click this button to update! connect to the same update function!
		self.theta_tw_btn.clicked.connect(self.updateThetaTw)
		self.theta_tw_btn.setAutoDefault(False)
		self.theta_tw_btn.setMinimumHeight(15)

		h7box = QHBoxLayout(self)
		h7box.addWidget(self.thetatw_input)
		h7box.addWidget(self.thetatwLabel)
		h7box.addWidget(self.theta_tw_btn)


		# Add twist angle widgets to the tab 1
		self.tab1b.layout.addWidget(self.thetatw_title)
		self.tab1b.layout.addLayout(h7box)



		# # # # # # # # # # # # # # # # # # # #
		### Pick strain on lattice 2 ###
		self.strain2_frame_label = QLabel("Reference framce:")
		self.strain2_frame_dropdown = QComboBox(self)
		self.strain2_frame_dropdown.addItems(["Local lattice axes", "Global image axes"])
		self.strain2_frame_dropdown.setToolTip("Local: strain axes rotate with the lattice. Global: strain axes stay fixed to the image x/y axes.")
		self.strain2_frame_dropdown.currentTextChanged.connect(self.update_strain2_frame)

		strain2_frame_box = QHBoxLayout(self)
		strain2_frame_box.addWidget(self.strain2_frame_label)
		strain2_frame_box.addWidget(self.strain2_frame_dropdown)

		self.strain2_label = QLabel("Strain (in percent, i.e. 3%)")

		# d11 input
		self.d11_input = QLineEdit(self)
		self.d11_input.setPlaceholderText(str(self.d11))
		self.d11_input.setFixedWidth(60) # Shorten the width of the text box
		self.d11_label = QLabel("d<sub>11</sub>", self)

		self.d11_SliderLabel = QLabel(str("%"), self)

		self.d11_input.returnPressed.connect(self.update_d11)
		self.d11_btn = QPushButton("Go", self) # Create a QPushButton so users can press enter and/or click this button to update! connect to the same update function!
		self.d11_btn.clicked.connect(self.update_d11)
		self.d11_btn.setAutoDefault(False)
		self.d11_label.setToolTip("Strain tensor elements")
		self.d11_input.setToolTip("Strain tensor elements")

		# d12 input
		self.d12_input = QLineEdit(self)
		self.d12_input.setPlaceholderText(str(self.d12))
		self.d12_input.setFixedWidth(60)
		self.d12_label = QLabel("d<sub>12</sub>", self)

		self.d12_SliderLabel = QLabel(str("%"), self)

		self.d12_input.returnPressed.connect(self.update_d12)
		self.d12_btn = QPushButton("Go", self) # Create a QPushButton so users can press enter and/or click this button to update! connect to the same update function!
		self.d12_btn.clicked.connect(self.update_d12)
		self.d12_btn.setAutoDefault(False)
		self.d12_label.setToolTip("Strain tensor elements")
		self.d12_input.setToolTip("Strain tensor elements")

		# d22 input
		self.d22_input = QLineEdit(self)
		self.d22_input.setPlaceholderText(str(self.d22))
		self.d22_input.setFixedWidth(60)
		self.d22_label = QLabel("d<sub>22</sub>", self)

		self.d22_SliderLabel = QLabel(str("%"), self)

		self.d22_input.returnPressed.connect(self.update_d22)
		self.d22_btn = QPushButton("Go", self) # Create a QPushButton so users can press enter and/or click this button to update! connect to the same update function!
		self.d22_btn.clicked.connect(self.update_d22)
		self.d22_btn.setAutoDefault(False)
		self.d22_label.setToolTip("Strain tensor elements")
		self.d22_input.setToolTip("Strain tensor elements")


		h3box = QHBoxLayout(self)
		h3box.addWidget(self.d11_label)
		h3box.addWidget(self.d11_input)
		h3box.addWidget(self.d11_SliderLabel)
		h3box.addWidget(self.d11_btn)


		h4box = QHBoxLayout(self)
		h4box.addWidget(self.d12_label)
		h4box.addWidget(self.d12_input)
		h4box.addWidget(self.d12_SliderLabel)
		h4box.addWidget(self.d12_btn)


		h5box = QHBoxLayout(self)
		h5box.addWidget(self.d22_label)
		h5box.addWidget(self.d22_input)
		h5box.addWidget(self.d22_SliderLabel)
		h5box.addWidget(self.d22_btn)



		# Put all the strain widgets into tab2b
		self.tab2b.layout = QVBoxLayout(self)
		self.tab2b.layout.addLayout(strain2_frame_box)
		self.tab2b.layout.addWidget(self.strain2_label)
		self.tab2b.layout.addLayout(h3box)
		self.tab2b.layout.addLayout(h4box)
		self.tab2b.layout.addLayout(h5box)




		# # # # # # # # # # # # # # # # # # # # #
		# ### Pick origin site for lattice 2 ###
		self.origin2label = QLabel("Lattice site at origin")
		# Create radiobuttons
		self.hollowsite2 = QRadioButton("Hollow")
		self.Asite2 = QRadioButton("A-site")
		self.Bsite2 = QRadioButton("B-site")

		self.hollowsite2.setChecked(True)

		# Set hover tool tips
		self.origin2label.setToolTip("Only works for hexagonal lattices.")
		self.hollowsite2.setToolTip("No atom at the origin")
		self.Asite2.setToolTip("A-atom at the origin")
		self.Bsite2.setToolTip("B-atom at the origin")


		# # Create QButtonGroup to be mutually exclusive  buttons. This is all u have to do for them to work correctly!
		self.origin2_group = QButtonGroup(self)
		self.origin2_group.addButton(self.hollowsite2)
		self.origin2_group.addButton(self.Asite2)
		self.origin2_group.addButton(self.Bsite2)

		# ### IMPORTANTTTT: have to connect all buttons to the same update__button function so theyll be like mutually exclusive. so if you click one, it means the others are set to false, etc. this is defined in the updating function
		self.hollowsite2.toggled.connect(self.updateOrigin2)
		self.Asite2.toggled.connect(self.updateOrigin2)
		self.Bsite2.toggled.connect(self.updateOrigin2)

		h6box = QHBoxLayout(self)
		h6box.addWidget(self.hollowsite2)
		h6box.addWidget(self.Asite2)
		h6box.addWidget(self.Bsite2)


		self.sublattices_label = QLabel("\n\nWeight of sublattices")
		self.sublattices_label.setToolTip("Only works if hexagonal symmetry is selected.\nHoneycomb lattice: \u03b1 = \u03b2 \nTriangular lattice: \u03b1 = 1, \u03b2 = 0")


		# # # # # # # # # # # # # # # # # # # #
		### Pick alpha2 weight of sublattice a ###
		# self.alpha1_param_label = QLabel("Lattice constant (nm)", self)
		# self.alpha1_param_label.setToolTip("Weight of sublattice a")
		self.alpha2_label = QLabel("\u03b1<sub>2</sub>:", self)
		self.alpha2_label.setToolTip("Weight of sublattice A")
		self.alpha2_input = QLineEdit(self)
		self.alpha2_input.returnPressed.connect(self.update_alpha2) # Connect this intput dialog whenever the enter/return/tab button is pressed or you click away from the widget box
		self.alpha2_input.setPlaceholderText(str(self.alpha2))
		self.alpha2_input.setToolTip("Weight of sublattice A")
		self.alpha2_input.setFixedWidth(60)


		self.alpha2_btn = QPushButton("Go", self) # Create a QPushButton so users can press enter and/or click this button to update! connect to the same update function!
		self.alpha2_btn.clicked.connect(self.update_alpha2)
		self.alpha2_btn.setAutoDefault(False)
		self.alpha2_btn.setToolTip("Weight of sublattice A")


		h7box = QHBoxLayout(self)
		h7box.addWidget(self.alpha2_label)
		h7box.addWidget(self.alpha2_input)
		h7box.addWidget(self.alpha2_btn)



		# # # # # # # # # # # # # # # # # # # #
		### Pick beta2 weight of sublattice b ###
		# self.beta1_param_label = QLabel("Lattice constant (nm)", self)
		# self.beta1_param_label.setToolTip("Weight of sublattice B")
		self.beta2_label = QLabel("\u03b2<sub>2</sub>:", self)
		self.beta2_label.setToolTip("Weight of sublattice B")
		self.beta2_input = QLineEdit(self)
		self.beta2_input.returnPressed.connect(self.update_beta2) # Connect this intput dialog whenever the enter/return/tab button is pressed or you click away from the widget box
		self.beta2_input.setPlaceholderText(str(self.beta2))
		self.beta2_input.setToolTip("Weight of sublattice B")
		self.beta2_input.setFixedWidth(60)


		self.beta2_btn = QPushButton("Go", self) # Create a QPushButton so users can press enter and/or click this button to update! connect to the same update function!
		self.beta2_btn.clicked.connect(self.update_beta2)
		self.beta2_btn.setAutoDefault(False)
		self.beta2_btn.setToolTip("Weight of sublattice B")


		h8box = QHBoxLayout(self)
		h8box.addWidget(self.beta2_label)
		h8box.addWidget(self.beta2_input)
		h8box.addWidget(self.beta2_btn)



		# Add honeycomb/dots button widgets to the tab 3
		self.tab3b.layout = QVBoxLayout(self)
		self.tab3b.layout.addWidget(self.origin2label)
		self.tab3b.layout.addLayout(h6box)
		self.tab3b.layout.addWidget(self.sublattices_label)
		self.tab3b.layout.addLayout(h7box)
		self.tab3b.layout.addLayout(h8box)

		self.tab3b.setToolTip("Only works for hexagonal lattices")


		# Set the layouts for each tab...
		self.tab1b.setLayout(self.tab1b.layout)
		self.tab1b.layout.setSpacing(1)
		self.tab2b.setLayout(self.tab2b.layout)
		self.tab2b.layout.setSpacing(1)
		self.tab3b.setLayout(self.tab3b.layout)
		self.tab3b.layout.setSpacing(1)


		vlayout = QVBoxLayout(self)
		vlayout.addWidget(self.lat2tabs)
		vlayout.setSpacing(2)

		lat2groupBox.setLayout(vlayout)
		# lat2groupBox.setContentsMargins(0,15,0,0) # Sets the left , top , right , and bottom margins to use around the layout.

		return lat2groupBox

	def initLattice3Parameters(self):
		lat3groupBox = QGroupBox("Lattice 3")


		# Add tabs to save space. 1 tab for lattice parameters (symmetry, periodicity, honeycomb/dots), the other for strain
		# https://pythonspot.com/pyqt5-tabs/
		self.lat3tabs = QTabWidget(self)

		self.tab1c = QWidget(self)
		self.tab2c = QWidget(self)
		self.tab3c = QWidget(self)
		self.lat3tabs.addTab(self.tab1c, "Parameters")
		self.lat3tabs.addTab(self.tab3c, "Sublattices")
		self.lat3tabs.addTab(self.tab2c, "Strain")


		# # # # # # # # # # # # # # # # # # # #
		### Pick lattice 3 symmetry ###
		self.symm_label = QLabel("Symmetry:", self)
		self.symm_label.setToolTip("Choose symmetry of third lattice")
		self.hex3btn = QRadioButton("Triangular/Hexagonal")
		self.sq3btn = QRadioButton("Square")
		self.stripe3btn = QRadioButton("Stripes")

		self.hex3btn.setChecked(True)

		self.hex3btn.setToolTip("Create triangular/hexagonal lattice")
		self.sq3btn.setToolTip("Create square lattice")
		self.stripe3btn.setToolTip("Create a one-dimensional periodic stripe modulation")

		# Connect btn to update functions when clicked https://www.tutorialspoint.com/pyqt/pyqt_qpushbutton_widget.htm
		self.hex3btn.toggled.connect(self.updateLattice3)
		self.sq3btn.toggled.connect(self.updateLattice3)
		self.stripe3btn.toggled.connect(self.updateLattice3)

		# Create QButtonGroup to be mutually exclusive w the honeycomb buttons, from https://www.programcreek.com/python/example/108083/PyQt5.QtWidgets.QButtonGroup
		self.symm3_btn_group = QButtonGroup(self)
		self.symm3_btn_group.addButton(self.hex3btn)
		self.symm3_btn_group.addButton(self.sq3btn)
		self.symm3_btn_group.addButton(self.stripe3btn)

		h1box = QHBoxLayout(self)
		h1box.addWidget(self.hex3btn)
		h1box.addWidget(self.sq3btn)
		h1box.addWidget(self.stripe3btn)

		# Add symmetry button widgets to tab
		self.tab1c.layout = QVBoxLayout(self)
		self.tab1c.layout.addWidget(self.symm_label)
		self.tab1c.layout.addLayout(h1box)


		# # # # # # # # # # # # # # # # # # # #
		### Pick lattice 3 periodicity a3 ###
		self.c_param_label = QLabel("\nLattice constant (nm)", self)
		self.c_label = QLabel("c:", self)

		self.c_input = QLineEdit(self)
		self.c_input.returnPressed.connect(self.update_c) # Connect this intput dialog whenever the enter/return button is pressed
		self.c_input.setPlaceholderText(str(self.c))
		self.c_input.setMinimumWidth(85)
		self.c_param_label.setToolTip("Periodicity of 3rd lattice (spacing between atoms) or stripe modulation in nm")
		self.c_label.setToolTip("Periodicity of 3rd lattice (spacing between atoms) or stripe modulation in nm")
		self.c_input.setToolTip("Periodicity of 3rd lattice (spacing between atoms) or stripe modulation in nm")

		# Define label to display the value of the slider next to the slider
		self.c_nm_Label = QLabel(" nm", self) # Display the corrected value. only up to 2 decimal pts

		self.c_nm_Label.setMinimumWidth(30)
		self.c_nm_Label.setMinimumHeight(15)

		self.c_btn = QPushButton("Go", self) # Create a QPushButton so users can press enter and/or click this button to update! connect to the same update function!
		self.c_btn.clicked.connect(self.update_c)
		self.c_btn.setAutoDefault(False)
		self.c_btn.setFixedWidth(60)


		self.c_label.setMinimumHeight(15)
		self.c_input.setMinimumHeight(15)
		self.c_param_label.setMinimumHeight(15)
		self.c_btn.setMinimumHeight(15)


		h2box = QHBoxLayout(self)
		h2box.addWidget(self.c_label)
		h2box.addWidget(self.c_input)
		h2box.addWidget(self.c_nm_Label)
		h2box.addWidget(self.c_btn)

		# Add lattice constant a widgets to the tab 1
		self.tab1c.layout.addWidget(self.c_param_label)
		self.tab1c.layout.addLayout(h2box)






		# # # # # # # # # # # # # # # # # # # #
		### Twist angle ###
		self.thetatw2_title = QLabel('Twist angle \u03b8<sub>23</sub>', self)
		self.thetatw2_input = QLineEdit(self)
		self.thetatw2_input.returnPressed.connect(self.updateThetaTw2) # Connect this intput dialog whenever the enter/return button is pressed
		self.thetatw2_input.setPlaceholderText(str(self.theta_tw2))
		self.thetatw2_input.setToolTip("Relative twist angle between 2nd & 3rd lattice")
		self.thetatw2_input.setFixedWidth(60)

		# Define label to display the value of the slider next to the slider
		self.thetatwLabel = QLabel(' deg', self)
		self.thetatwLabel.setAlignment(Qt.AlignCenter | Qt.AlignVCenter)

		self.thetatwLabel.setFixedWidth(30)

		self.theta_tw2_btn = QPushButton("Twist", self) # Create a QPushButton so users can press enter and/or click this button to update! connect to the same update function!
		self.theta_tw2_btn.clicked.connect(self.updateThetaTw2)
		self.theta_tw2_btn.setAutoDefault(False)

		self.thetatw2_input.setMinimumHeight(15)
		self.thetatwLabel.setMinimumHeight(15)
		self.theta_tw2_btn.setMinimumHeight(15)

		h7box = QHBoxLayout(self)
		h7box.addWidget(self.thetatw2_input)
		h7box.addWidget(self.thetatwLabel)
		h7box.addWidget(self.theta_tw2_btn)


		# Add twist angle widgets to the tab 1
		self.tab1c.layout.addWidget(self.thetatw2_title)
		self.tab1c.layout.addLayout(h7box)




		# # # # # # # # # # # # # # # # # # # # #
		### Pick strain on lattice 3 ###
		self.strain3_frame_label = QLabel("Reference framce:")
		self.strain3_frame_dropdown = QComboBox(self)
		self.strain3_frame_dropdown.addItems(["Local lattice axes", "Global image axes"])
		self.strain3_frame_dropdown.setToolTip("Local: strain axes rotate with the lattice. Global: strain axes stay fixed to the image x/y axes.")
		self.strain3_frame_dropdown.currentTextChanged.connect(self.update_strain3_frame)

		strain3_frame_box = QHBoxLayout(self)
		strain3_frame_box.addWidget(self.strain3_frame_label)
		strain3_frame_box.addWidget(self.strain3_frame_dropdown)


		self.strain3_label = QLabel("Strain (in percent, i.e. 3%)")

		# f11 input
		self.f11_input = QLineEdit(self)
		self.f11_input.setPlaceholderText(str(self.f11))
		self.f11_input.setFixedWidth(60) # Shorten the width of the text box
		self.f11_label = QLabel("f<sub>11</sub>", self)

		self.f11_SliderLabel = QLabel(str("%"), self)

		self.f11_input.returnPressed.connect(self.update_f11)
		self.f11_btn = QPushButton("Go", self) # Create a QPushButton so users can press enter and/or click this button to update! connect to the same update function!
		self.f11_btn.clicked.connect(self.update_f11)
		self.f11_btn.setAutoDefault(False)
		self.f11_label.setToolTip("Strain tensor elements")
		self.f11_input.setToolTip("Strain tensor elements")

		# f12 input
		self.f12_input = QLineEdit(self)
		self.f12_input.setPlaceholderText(str(self.f12))
		self.f12_input.setFixedWidth(60)
		self.f12_label = QLabel("f<sub>12</sub>", self)

		self.f12_SliderLabel = QLabel(str("%"), self)

		self.f12_input.returnPressed.connect(self.update_f12)
		self.f12_btn = QPushButton("Go", self) # Create a QPushButton so users can press enter and/or click this button to update! connect to the same update function!
		self.f12_btn.clicked.connect(self.update_f12)
		self.f12_btn.setAutoDefault(False)
		self.f12_label.setToolTip("Strain tensor elements")
		self.f12_input.setToolTip("Strain tensor elements")

		# f22 input
		self.f22_input = QLineEdit(self)
		self.f22_input.setPlaceholderText(str(self.f22))
		self.f22_input.setFixedWidth(60)
		self.f22_label = QLabel("f<sub>22</sub>", self)
		self.f22_SliderLabel = QLabel(str("%"), self)
		self.f22_input.returnPressed.connect(self.update_f22)
		self.f22_btn = QPushButton("Go", self) # Create a QPushButton so users can press enter and/or click this button to update! connect to the same update function!
		self.f22_btn.clicked.connect(self.update_f22)
		self.f22_btn.setAutoDefault(False)
		self.f22_label.setToolTip("Strain tensor elements")
		self.f22_input.setToolTip("Strain tensor elements")


		h3box = QHBoxLayout(self)
		h3box.addWidget(self.f11_label)
		h3box.addWidget(self.f11_input)
		h3box.addWidget(self.f11_SliderLabel)
		h3box.addWidget(self.f11_btn)


		h4box = QHBoxLayout(self)
		h4box.addWidget(self.f12_label)
		h4box.addWidget(self.f12_input)
		h4box.addWidget(self.f12_SliderLabel)
		h4box.addWidget(self.f12_btn)


		h5box = QHBoxLayout(self)
		h5box.addWidget(self.f22_label)
		h5box.addWidget(self.f22_input)
		h5box.addWidget(self.f22_SliderLabel)
		h5box.addWidget(self.f22_btn)


		# Put all the strain widgets into tab2b
		self.tab2c.layout = QVBoxLayout(self)
		self.tab2c.layout.addLayout(strain3_frame_box)
		self.tab2c.layout.addWidget(self.strain3_label)
		self.tab2c.layout.addLayout(h3box)
		self.tab2c.layout.addLayout(h4box)
		self.tab2c.layout.addLayout(h5box)




		# # # # # # # # # # # # # # # # # # # # #
		# ### Pick origin site for lattice 3 ###
		self.origin3label = QLabel("Lattice site at origin")
		# Create radiobuttons
		self.hollowsite3 = QRadioButton("Hollow")
		self.Asite3 = QRadioButton("A-site")
		self.Bsite3 = QRadioButton("B-site")

		self.hollowsite3.setChecked(True)

		# Set hover tool tips
		self.origin3label.setToolTip("Only works for hexagonal lattices.")
		self.hollowsite3.setToolTip("No atom at the origin")
		self.Asite3.setToolTip("A-atom at the origin")
		self.Bsite3.setToolTip("B-atom at the origin")


		# # Create QButtonGroup to be mutually exclusive  buttons. This is all u have to do for them to work correctly!
		self.origin3_group = QButtonGroup(self)
		self.origin3_group.addButton(self.hollowsite3)
		self.origin3_group.addButton(self.Asite3)
		self.origin3_group.addButton(self.Bsite3)

		# ### IMPORTANTTTT: have to connect all buttons to the same update__button function so theyll be like mutually exclusive. so if you click one, it means the others are set to false, etc. this is defined in the updating function
		self.hollowsite3.toggled.connect(self.updateOrigin3)
		self.Asite3.toggled.connect(self.updateOrigin3)
		self.Bsite3.toggled.connect(self.updateOrigin3)

		h6box = QHBoxLayout(self)
		h6box.addWidget(self.hollowsite3)
		h6box.addWidget(self.Asite3)
		h6box.addWidget(self.Bsite3)


		self.sublattices_label = QLabel("\n\nWeight of sublattices")
		self.sublattices_label.setToolTip("Only works if hexagonal symmetry is selected.\nHoneycomb lattice: \u03b1 = \u03b2 \nTriangular lattice: \u03b1 = 1, \u03b2 = 0")



		self.sublattices_label1 = QLabel("Pick strength of sublattices (Z = A + B)")
		self.sublattices_label2 = QLabel("Honeycomb lattice: \u03b1 = \u03b2 \nTriangular lattice: \u03b1 = 1, \u03b2 = 0")
		# # # # # # # # # # # # # # # # # # # #
		### Pick alpha3 weight of sublattice a ###
		# self.alpha1_param_label = QLabel("Lattice constant (nm)", self)
		# self.alpha1_param_label.setToolTip("Weight of sublattice a")
		self.alpha3_label = QLabel("\u03b1<sub>3</sub>:", self)
		self.alpha3_label.setToolTip("Weight of sublattice A")
		self.alpha3_input = QLineEdit(self)
		self.alpha3_input.returnPressed.connect(self.update_alpha3) # Connect this intput dialog whenever the enter/return/tab button is pressed or you click away from the widget box
		self.alpha3_input.setPlaceholderText(str(self.alpha3))
		self.alpha3_input.setToolTip("Weight of sublattice A")
		self.alpha3_input.setFixedWidth(60)


		self.alpha3_btn = QPushButton("Go", self) # Create a QPushButton so users can press enter and/or click this button to update! connect to the same update function!
		self.alpha3_btn.clicked.connect(self.update_alpha3)
		self.alpha3_btn.setAutoDefault(False)
		self.alpha3_btn.setToolTip("Weight of sublattice A")


		h7box = QHBoxLayout(self)
		h7box.addWidget(self.alpha3_label)
		h7box.addWidget(self.alpha3_input)
		h7box.addWidget(self.alpha3_btn)



		# # # # # # # # # # # # # # # # # # # #
		### Pick beta1 weight of sublattice b ###
		# self.beta1_param_label = QLabel("Lattice constant (nm)", self)
		# self.beta1_param_label.setToolTip("Weight of sublattice B")
		self.beta3_label = QLabel("\u03b2<sub>3</sub>:", self)
		self.beta3_label.setToolTip("Weight of sublattice B")
		self.beta3_input = QLineEdit(self)
		self.beta3_input.returnPressed.connect(self.update_beta3) # Connect this intput dialog whenever the enter/return/tab button is pressed or you click away from the widget box
		self.beta3_input.setPlaceholderText(str(self.beta3))
		self.beta3_input.setToolTip("Weight of sublattice B")
		self.beta3_input.setFixedWidth(60)


		self.beta3_btn = QPushButton("Go", self) # Create a QPushButton so users can press enter and/or click this button to update! connect to the same update function!
		self.beta3_btn.clicked.connect(self.update_beta3)
		self.beta3_btn.setAutoDefault(False)
		self.beta3_btn.setToolTip("Weight of sublattice B")


		h8box = QHBoxLayout(self)
		h8box.addWidget(self.beta3_label)
		h8box.addWidget(self.beta3_input)
		h8box.addWidget(self.beta3_btn)








		# Add honeycomb/dots button widgets to the tab 3
		self.tab3c.layout = QVBoxLayout(self)
		self.tab3c.layout.addWidget(self.origin3label)
		self.tab3c.layout.addLayout(h6box)
		self.tab3c.layout.addWidget(self.sublattices_label)
		self.tab3c.layout.addLayout(h7box)
		self.tab3c.layout.addLayout(h8box)

		self.tab3c.setToolTip("Only works for hexagonal lattices")




		# Set the layouts for each tab...
		self.tab1c.setLayout(self.tab1c.layout)
		self.tab1c.layout.setSpacing(1)
		self.tab2c.setLayout(self.tab2c.layout)
		self.tab2c.layout.setSpacing(1)
		self.tab3c.setLayout(self.tab3c.layout)
		self.tab3c.layout.setSpacing(1)


		# Add tabs to a QVBoxLayout to be able to set the whole groupbox layout to the tabs
		vlayout = QVBoxLayout(self)
		vlayout.addWidget(self.lat3tabs)
		vlayout.setSpacing(2)

		lat3groupBox.setLayout(vlayout)
		# lat3groupBox.setContentsMargins(0,15,0,0) # Sets the left , top , right , and bottom margins to use around the layout.

		return lat3groupBox

	def updateLattice1(self):
		radio_btn = self.sender()
		if radio_btn.isChecked():
			if radio_btn.text() == "Triangular/Hexagonal":
				self.lattice1 = "Hexagonal"
			elif radio_btn.text() == "Square":
				self.lattice1 = "Square"
			elif radio_btn.text() == "Stripes":
				self.lattice1 = "Stripes"
		 # Will update lattice1 depending on which is clicked
		self.updateMoireCalcDisplays()
		self.plotAtoms()
		self.harry_counter += 0.5 # because for radio buttons, it runs the code twice for some reason. so add a TOTAL of 1 each time the user changes the radio btn
		self.updateHarryCounter()


	def updateLattice2(self):
		radio_btn = self.sender()
		if radio_btn.isChecked():
			if radio_btn.text() == "Triangular/Hexagonal":
				self.lattice2 = "Hexagonal"
			elif radio_btn.text() == "Square":
				self.lattice2 = "Square"
			elif radio_btn.text() == "Stripes":
				self.lattice2 = "Stripes"
		 # Will update lattice2 depending on which is clicked
		self.updateMoireCalcDisplays()
		self.plotAtoms()
		self.harry_counter += 0.5 # because for radio buttons, it runs the code twice for some reason. so add a TOTAL of 1 each time the user changes the radio btn
		self.updateHarryCounter()

	def updateLattice3(self):
		radio_btn = self.sender()
		if radio_btn.isChecked():
			if radio_btn.text() == "Triangular/Hexagonal":
				self.lattice3 = "Hexagonal"
			elif radio_btn.text() == "Square":
				self.lattice3 = "Square"
			elif radio_btn.text() == "Stripes":
				self.lattice3 = "Stripes"
		 # Will update lattice3 depending on which is clicked
		self.updateMoireCalcDisplays()
		self.plotAtoms()
		self.harry_counter += 0.5 # because for radio buttons, it runs the code twice for some reason. so add a TOTAL of 1 each time the user changes the radio btn
		self.updateHarryCounter()

	def update_a(self):
		try: 	# I used eval() instead of float() in case an input is a mathematical expression like '3.2-1.9'
				# https://stackoverflow.com/questions/9383740/what-does-pythons-eval-do
			self.a = eval(self.a_input.text()) #float(self.a_input.text())
			self.a_nm_Label.setText('nm')
			self.a_input.setPlaceholderText(str(self.a))
			self.updateMoireCalcDisplays()
			self.plotAtoms()
			self.harry_counter += 1
			self.updateHarryCounter()
		except:
			# try/except to handle errors in case the input is a string, so it doesnt just crash, instead it pops up an error window
			# https://www.w3schools.com/python/python_try_except.asp
			# Pop up button syntax: https://pythonprogramminglanguage.com/pyqt5-message-box/
			self.a_error = QMessageBox()
			self.a_error.setWindowTitle("Error")
			self.a_error.setText("Type in a number or numerical expression")
			self.a_error.setInformativeText("Your input for a is: " +  str(self.a_input.text()))
			self.a_error.setIcon(QMessageBox.Warning)
			self.a_error.setStandardButtons(QMessageBox.Retry)
			x = self.a_error.exec()

	def update_b(self):
		try:
			self.b = eval(self.b_input.text())
			self.b_nm_Label.setText('nm')
			self.b_input.setPlaceholderText(str(self.b))
			self.updateMoireCalcDisplays()
			self.plotAtoms()
			self.harry_counter += 1
			self.updateHarryCounter()
		except:
			self.b_error = QMessageBox()
			self.b_error.setWindowTitle("Error")
			self.b_error.setText("Type in a number or numerical expression")
			self.b_error.setInformativeText("Your input for b is: " +  str(self.b_input.text()))
			self.b_error.setIcon(QMessageBox.Warning)
			self.b_error.setStandardButtons(QMessageBox.Retry)
			x = self.b_error.exec()

	def update_c(self):
		try:
			self.c = eval(self.c_input.text())
			self.c_nm_Label.setText('nm')
			self.c_input.setPlaceholderText(str(self.c))
			self.updateMoireCalcDisplays()
			self.plotAtoms()
			self.harry_counter += 1
			self.updateHarryCounter()
		except:
			self.c_error = QMessageBox()
			self.c_error.setWindowTitle("Error")
			self.c_error.setText("Type in a number or numerical expression")
			self.c_error.setInformativeText("Your input for c is: " +  str(self.c_input.text()))
			self.c_error.setIcon(QMessageBox.Warning)
			self.c_error.setStandardButtons(QMessageBox.Retry)
			x = self.c_error.exec()

	def updateThetaTw(self):
		try:
			self.theta_tw = eval(self.thetatw_input.text())
			self.thetatwLabel.adjustSize()
			self.thetatw_input.setPlaceholderText(str(self.theta_tw))
			self.updateMoireCalcDisplays()
			self.plotAtoms()
			self.harry_counter += 1
			self.updateHarryCounter()
		except:
			self.theta_tw_error = QMessageBox()
			self.theta_tw_error.setWindowTitle("Error")
			self.theta_tw_error.setText("Type in a number or numerical expression")
			self.theta_tw_error.setInformativeText("Your input for \u03b8<sub>12</sub> is: " +  str(self.thetatw_input.text()))
			self.theta_tw_error.setIcon(QMessageBox.Warning)
			self.theta_tw_error.setStandardButtons(QMessageBox.Retry)
			x = self.theta_tw_error.exec()

	def updateThetaTw2(self):
		try:
			self.theta_tw2 = eval(self.thetatw2_input.text())
			self.thetatwLabel.adjustSize()
			self.thetatw2_input.setPlaceholderText(str(self.theta_tw2))
			self.updateMoireCalcDisplays()
			self.plotAtoms()
			self.harry_counter += 1
			self.updateHarryCounter()
		except:
			self.theta_tw2_error = QMessageBox()
			self.theta_tw2_error.setWindowTitle("Error")
			self.theta_tw2_error.setText("Type in a number or numerical expression")
			self.theta_tw2_error.setInformativeText("Your input for \u03b8<sub>23</sub> is: " +  str(self.thetatw2_input.text()))
			self.theta_tw2_error.setIcon(QMessageBox.Warning)
			self.theta_tw2_error.setStandardButtons(QMessageBox.Retry)
			x = self.theta_tw2_error.exec()


	def _set_strain_label_frame(self, lattice_number, frame_text):
		use_global = frame_text == "Global image axes"

		if lattice_number == 1:
			prefix = "g" if use_global else "e"
			self.e11_label.setText(prefix + "<sub>11</sub>")
			self.e12_label.setText(prefix + "<sub>12</sub>")
			self.e22_label.setText(prefix + "<sub>22</sub>")

		elif lattice_number == 2:
			prefix = "g" if use_global else "d"
			self.d11_label.setText(prefix + "<sub>11</sub>")
			self.d12_label.setText(prefix + "<sub>12</sub>")
			self.d22_label.setText(prefix + "<sub>22</sub>")

		elif lattice_number == 3:
			prefix = "g" if use_global else "f"
			self.f11_label.setText(prefix + "<sub>11</sub>")
			self.f12_label.setText(prefix + "<sub>12</sub>")
			self.f22_label.setText(prefix + "<sub>22</sub>")

	def update_strain1_frame(self, text):
		self.strain1_frame = text
		self._set_strain_label_frame(1, text)
		self.plotAtoms()
		self.harry_counter += 1
		self.updateHarryCounter()

	def update_strain2_frame(self, text):
		self.strain2_frame = text
		self._set_strain_label_frame(2, text)
		self.plotAtoms()
		self.harry_counter += 1
		self.updateHarryCounter()

	def update_strain3_frame(self, text):
		self.strain3_frame = text
		self._set_strain_label_frame(3, text)
		self.plotAtoms()
		self.harry_counter += 1
		self.updateHarryCounter()

	def update_e11(self):
		try:
			self.e11 = eval(self.e11_input.text())
			self.e11 /= 100 # Divide by 100 to scale the strain down to percent
			self.e11_input.setPlaceholderText(str(self.e11))
			self.plotAtoms()
			self.harry_counter += 1
			self.updateHarryCounter()
		except:
			self.e11_error = QMessageBox()
			self.e11_error.setWindowTitle("Error")
			self.e11_error.setText("Type in a number or numerical expression")
			self.e11_error.setInformativeText("Your input for e<sub>11</sub> is: " +  str(self.e11_input.text()))
			self.e11_error.setIcon(QMessageBox.Warning)
			self.e11_error.setStandardButtons(QMessageBox.Retry)
			x = self.e11_error.exec()

	def update_e12(self):
		try:
			self.e12 = eval(self.e12_input.text())
			self.e12 /=100 # Divide by 100 to scale the strain down to percent
			self.e12_input.setPlaceholderText(str(self.e12))
			self.plotAtoms()
			self.harry_counter += 1
			self.updateHarryCounter()
		except:
			self.e12_error = QMessageBox()
			self.e12_error.setWindowTitle("Error")
			self.e12_error.setText("Type in a number or numerical expression")
			self.e12_error.setInformativeText("Your input for e<sub>12</sub> is: " +  str(self.e12_input.text()))
			self.e12_error.setIcon(QMessageBox.Warning)
			self.e12_error.setStandardButtons(QMessageBox.Retry)
			x = self.e12_error.exec()

	def update_e22(self):
		try:
			self.e22 = eval(self.e22_input.text())
			self.e22_input.setPlaceholderText(str(self.e22))
			self.e22 /= 100 # Divide by 100 to scale the strain down to percent
			self.plotAtoms()
			self.harry_counter += 1
			self.updateHarryCounter()
		except:
			self.e22_error = QMessageBox()
			self.e22_error.setWindowTitle("Error")
			self.e22_error.setText("Type in a number or numerical expression")
			self.e22_error.setInformativeText("Your input for e<sub>22</sub> is: " +  str(self.e22_input.text()))
			self.e22_error.setIcon(QMessageBox.Warning)
			self.e22_error.setStandardButtons(QMessageBox.Retry)
			x = self.e22_error.exec()

	def update_d11(self):
		try:
			self.d11 = eval(self.d11_input.text())
			self.d11_input.setPlaceholderText(str(self.d11))
			self.d11 /= 100 # Divide by 100 to scale the strain down to percent
			self.plotAtoms()
			self.harry_counter += 1
			self.updateHarryCounter()
		except:
			self.d11_error = QMessageBox()
			self.d11_error.setWindowTitle("Error")
			self.d11_error.setText("Type in a number or numerical expression")
			self.d11_error.setInformativeText("Your input for d<sub>11</sub> is: " +  str(self.d11_input.text()))
			self.d11_error.setIcon(QMessageBox.Warning)
			self.d11_error.setStandardButtons(QMessageBox.Retry)
			x = self.d11_error.exec()

	def update_d12(self):
		try:
			self.d12 = eval(self.d12_input.text())
			self.d12_input.setPlaceholderText(str(self.d12))
			self.d12 /= 100 # Divide by 100 to scale the strain down to percent
			self.plotAtoms()
			self.harry_counter += 1
			self.updateHarryCounter()
		except:
			self.d12_error = QMessageBox()
			self.d12_error.setWindowTitle("Error")
			self.d12_error.setText("Type in a number or numerical expression")
			self.d12_error.setInformativeText("Your input for d<sub>12</sub> is: " +  str(self.d12_input.text()))
			self.d12_error.setIcon(QMessageBox.Warning)
			self.d12_error.setStandardButtons(QMessageBox.Retry)
			x = self.d12_error.exec()

	def update_d22(self):
		try:
			self.d22 = eval(self.d22_input.text())
			self.d22_input.setPlaceholderText(str(self.d22))
			self.d22 /= 100 # Divide by 100 to scale the strain down to percent
			self.plotAtoms()
			self.harry_counter += 1
			self.updateHarryCounter()
		except:
			self.d22_error = QMessageBox()
			self.d22_error.setWindowTitle("Error")
			self.d22_error.setText("Type in a number or numerical expression")
			self.d22_error.setInformativeText("Your input for d<sub>22</sub> is: " +  str(self.d22_input.text()))
			self.d22_error.setIcon(QMessageBox.Warning)
			self.d22_error.setStandardButtons(QMessageBox.Retry)
			x = self.d22_error.exec()

	def update_f11(self):
		try:
			self.f11 = eval(self.f11_input.text())
			self.f11_input.setPlaceholderText(str(self.f11))
			self.f11 /= 100 # Divide by 100 to scale the strain down to percent
			self.plotAtoms()
			self.harry_counter += 1
			self.updateHarryCounter()
		except:
			self.f11_error = QMessageBox()
			self.f11_error.setWindowTitle("Error")
			self.f11_error.setText("Type in a number or numerical expression")
			self.f11_error.setInformativeText("Your input for d<sub>11</sub> is: " +  str(self.f11_input.text()))
			self.f11_error.setIcon(QMessageBox.Warning)
			self.f11_error.setStandardButtons(QMessageBox.Retry)
			x = self.f11_error.exec()

	def update_f12(self):
		try:
			self.f12 = eval(self.f12_input.text())
			self.f12_input.setPlaceholderText(str(self.f12))
			self.f12 /= 100 # Divide by 100 to scale the strain down to percent
			self.plotAtoms()
			self.harry_counter += 1
			self.updateHarryCounter()
		except:
			self.f12_error = QMessageBox()
			self.f12_error.setWindowTitle("Error")
			self.f12_error.setText("Type in a number or numerical expression")
			self.f12_error.setInformativeText("Your input for f<sub>12</sub> is: " +  str(self.f12_input.text()))
			self.f12_error.setIcon(QMessageBox.Warning)
			self.f12_error.setStandardButtons(QMessageBox.Retry)
			x = self.f12_error.exec()

	def update_f22(self):
		try:
			self.f22 = eval(self.f22_input.text())
			self.f22_input.setPlaceholderText(str(self.f22))
			self.f22 /= 100 # Divide by 100 to scale the strain down to percent
			self.plotAtoms()
			self.harry_counter += 1
			self.updateHarryCounter()
		except:
			self.f22_error = QMessageBox()
			self.f22_error.setWindowTitle("Error")
			self.f22_error.setText("Type in a number or numerical expression")
			self.f22_error.setInformativeText("Your input for f<sub>22</sub> is: " +  str(self.f22_input.text()))
			self.f22_error.setIcon(QMessageBox.Warning)
			self.f22_error.setStandardButtons(QMessageBox.Retry)
			x = self.f22_error.exec()

	def updateOrigin1(self):
		radio_btn = self.sender()
		if radio_btn.isChecked():
			if radio_btn.text() == 'Hollow':
				self.origin1 = "Hollow"
			elif radio_btn.text() == 'A-site':
				self.origin1 = 'A-site'
			elif radio_btn.text() == "B-site":
				self.origin1 = "B-site"
		self.plotAtoms()
		self.harry_counter += 0.5 # because for radio buttons, it runs the code twice for some reason. so add a TOTAL of 1 each time the user changes the radio btn
		self.updateHarryCounter()

	def updateOrigin2(self):
		radio_btn = self.sender()
		if radio_btn.isChecked():
			if radio_btn.text() == 'Hollow':
				self.origin2 = "Hollow"
			elif radio_btn.text() == 'A-site':
				self.origin2 = 'A-site'
			elif radio_btn.text() == "B-site":
				self.origin2 = "B-site"

		self.plotAtoms()
		self.harry_counter += 0.5 # because for radio buttons, it runs the code twice for some reason. so add a TOTAL of 1 each time the user changes the radio btn
		self.updateHarryCounter()

	def updateOrigin3(self):
		radio_btn = self.sender()
		if radio_btn.isChecked():
			if radio_btn.text() == 'Hollow':
				self.origin3 = "Hollow"
			elif radio_btn.text() == 'A-site':
				self.origin3 = 'A-site'
			elif radio_btn.text() == "B-site":
				self.origin3 = "B-site"
		self.plotAtoms()
		self.harry_counter += 0.5 # because for radio buttons, it runs the code twice for some reason. so add a TOTAL of 1 each time the user changes the radio btn
		self.updateHarryCounter()

	def update_alpha1(self):
		try: 	# I used eval() instead of float() in case an input is a mathematical expression like '3.2-1.9'
				# https://stackoverflow.com/questions/9383740/what-does-pythons-eval-do
			self.alpha1 = eval(self.alpha1_input.text())
			self.alpha1_input.setPlaceholderText(str(self.alpha1))
			self.plotAtoms()
			self.harry_counter += 1
			self.updateHarryCounter()
		except:
			# try/except to handle errors in case the input is a string, so it doesnt just crash, instead it pops up an error window
			# https://www.w3schools.com/python/python_try_except.asp
			# Pop up button syntax: https://pythonprogramminglanguage.com/pyqt5-message-box/
			self.alpha1_error = QMessageBox()
			self.alpha1_error.setWindowTitle("Error")
			self.alpha1_error.setText("Type in a number or numerical expression")
			self.alpha1_error.setInformativeText("Your input for alpha1 is: " +  str(self.alpha1_input.text()))
			self.alpha1_error.setIcon(QMessageBox.Warning)
			self.alpha1_error.setStandardButtons(QMessageBox.Retry)
			x = self.alpha1_error.exec()

	def update_beta1(self):
		try: 	# I used eval() instead of float() in case an input is a mathematical expression like '3.2-1.9'
				# https://stackoverflow.com/questions/9383740/what-does-pythons-eval-do
			self.beta1 = eval(self.beta1_input.text())
			self.beta1_input.setPlaceholderText(str(self.beta1))
			self.plotAtoms()
			self.harry_counter += 1
			self.updateHarryCounter()
		except:
			# try/except to handle errors in case the input is a string, so it doesnt just crash, instead it pops up an error window
			# https://www.w3schools.com/python/python_try_except.asp
			# Pop up button syntax: https://pythonprogramminglanguage.com/pyqt5-message-box/
			self.beta1_error = QMessageBox()
			self.beta1_error.setWindowTitle("Error")
			self.beta1_error.setText("Type in a number or numerical expression")
			self.beta1_error.setInformativeText("Your input for beta1 is: " +  str(self.beta1_input.text()))
			self.beta1_error.setIcon(QMessageBox.Warning)
			self.beta1_error.setStandardButtons(QMessageBox.Retry)
			x = self.beta1_error.exec()

	def update_alpha2(self):
		try: 	# I used eval() instead of float() in case an input is a mathematical expression like '3.2-1.9'
				# https://stackoverflow.com/questions/9383740/what-does-pythons-eval-do
			self.alpha2 = eval(self.alpha2_input.text())
			self.alpha2_input.setPlaceholderText(str(self.alpha2))
			self.plotAtoms()
			self.harry_counter += 1
			self.updateHarryCounter()
		except:
			# try/except to handle errors in case the input is a string, so it doesnt just crash, instead it pops up an error window
			# https://www.w3schools.com/python/python_try_except.asp
			# Pop up button syntax: https://pythonprogramminglanguage.com/pyqt5-message-box/
			self.alpha2_error = QMessageBox()
			self.alpha2_error.setWindowTitle("Error")
			self.alpha2_error.setText("Type in a number or numerical expression")
			self.alpha2_error.setInformativeText("Your input for alpha2 is: " +  str(self.alpha2_input.text()))
			self.alpha2_error.setIcon(QMessageBox.Warning)
			self.alpha2_error.setStandardButtons(QMessageBox.Retry)
			x = self.alpha2_error.exec()

	def update_beta2(self):
		try: 	# I used eval() instead of float() in case an input is a mathematical expression like '3.2-1.9'
				# https://stackoverflow.com/questions/9383740/what-does-pythons-eval-do
			self.beta2 = eval(self.beta2_input.text())
			self.beta2_input.setPlaceholderText(str(self.beta2))
			self.plotAtoms()
			self.harry_counter += 1
			self.updateHarryCounter()
		except:
			# try/except to handle errors in case the input is a string, so it doesnt just crash, instead it pops up an error window
			# https://www.w3schools.com/python/python_try_except.asp
			# Pop up button syntax: https://pythonprogramminglanguage.com/pyqt5-message-box/
			self.beta2_error = QMessageBox()
			self.beta2_error.setWindowTitle("Error")
			self.beta2_error.setText("Type in a number or numerical expression")
			self.beta2_error.setInformativeText("Your input for beta2 is: " +  str(self.beta2_input.text()))
			self.beta2_error.setIcon(QMessageBox.Warning)
			self.beta2_error.setStandardButtons(QMessageBox.Retry)
			x = self.beta2_error.exec()

	def update_alpha3(self):
		try: 	# I used eval() instead of float() in case an input is a mathematical expression like '3.2-1.9'
				# https://stackoverflow.com/questions/9383740/what-does-pythons-eval-do
			self.alpha3 = eval(self.alpha3_input.text())
			self.alpha3_input.setPlaceholderText(str(self.alpha3))
			self.plotAtoms()
			self.harry_counter += 1
			self.updateHarryCounter()
		except:
			# try/except to handle errors in case the input is a string, so it doesnt just crash, instead it pops up an error window
			# https://www.w3schools.com/python/python_try_except.asp
			# Pop up button syntax: https://pythonprogramminglanguage.com/pyqt5-message-box/
			self.alpha3_error = QMessageBox()
			self.alpha3_error.setWindowTitle("Error")
			self.alpha3_error.setText("Type in a number or numerical expression")
			self.alpha3_error.setInformativeText("Your input for alpha3 is: " +  str(self.alpha3_input.text()))
			self.alpha3_error.setIcon(QMessageBox.Warning)
			self.alpha3_error.setStandardButtons(QMessageBox.Retry)
			x = self.alpha3_error.exec()

	def update_beta3(self):
		try: 	# I used eval() instead of float() in case an input is a mathematical expression like '3.2-1.9'
				# https://stackoverflow.com/questions/9383740/what-does-pythons-eval-do
			self.beta3 = eval(self.beta3_input.text())
			self.beta3_input.setPlaceholderText(str(self.beta3))
			self.plotAtoms()
			self.harry_counter += 1
			self.updateHarryCounter()
		except:
			# try/except to handle errors in case the input is a string, so it doesnt just crash, instead it pops up an error window
			# https://www.w3schools.com/python/python_try_except.asp
			# Pop up button syntax: https://pythonprogramminglanguage.com/pyqt5-message-box/
			self.beta3_error = QMessageBox()
			self.beta3_error.setWindowTitle("Error")
			self.beta3_error.setText("Type in a number or numerical expression")
			self.beta3_error.setInformativeText("Your input for beta3 is: " +  str(self.beta3_input.text()))
			self.beta3_error.setIcon(QMessageBox.Warning)
			self.beta3_error.setStandardButtons(QMessageBox.Retry)
			x = self.beta3_error.exec()

	def update_eta(self):
		try: 	# I used eval() instead of float() in case an input is a mathematical expression like '3.2-1.9'
				# https://stackoverflow.com/questions/9383740/what-does-pythons-eval-do
			self.eta = eval(self.eta_input.text())
			self.eta_input.setPlaceholderText(str(self.eta))
			self.plotAtoms()
			self.harry_counter += 1
			self.updateHarryCounter()
		except:
			# try/except to handle errors in case the input is a string, so it doesnt just crash, instead it pops up an error window
			# https://www.w3schools.com/python/python_try_except.asp
			# Pop up button syntax: https://pythonprogramminglanguage.com/pyqt5-message-box/
			self.eta_error = QMessageBox()
			self.eta_error.setWindowTitle("Error")
			self.eta_error.setText("Type in a number or numerical expression")
			self.eta_error.setInformativeText("Your input for \u03b7 is: " +  str(self.eta_input.text()))
			self.eta_error.setIcon(QMessageBox.Warning)
			self.eta_error.setStandardButtons(QMessageBox.Retry)
			x = self.eta_error.exec()

	def update_xi(self):
		try: 	# I used eval() instead of float() in case an input is a mathematical expression like '3.2-1.9'
				# https://stackoverflow.com/questions/9383740/what-does-pythons-eval-do
			self.xi = eval(self.xi_input.text())
			self.xi_input.setPlaceholderText(str(self.xi))
			self.plotAtoms()
			self.harry_counter += 1
			self.updateHarryCounter()
		except:
			# try/except to handle errors in case the input is a string, so it doesnt just crash, instead it pops up an error window
			# https://www.w3schools.com/python/python_try_except.asp
			# Pop up button syntax: https://pythonprogramminglanguage.com/pyqt5-message-box/
			self.xi_error = QMessageBox()
			self.xi_error.setWindowTitle("Error")
			self.xi_error.setText("Type in a number or numerical expression")
			self.xi_error.setInformativeText("Your input for \u03be is: " +  str(self.xi_input.text()))
			self.xi_error.setIcon(QMessageBox.Warning)
			self.xi_error.setStandardButtons(QMessageBox.Retry)
			x = self.xi_error.exec()

	# CREATING THE MATPLOTLIB FIGURE
	def initMatplotlibFig(self):
		# Create a figure instance to plot on
		self.figure = plt.figure(figsize=(10,10))

		# Create a grid to plot mutiple plots on
		self.grid = GridSpec(nrows=1, ncols=2, wspace=0.50)

		groupbox = QGroupBox()

		# creating a Vertical Box layout for storing widgets
		vlayout = QVBoxLayout()

		# tabs used only when comparing the simulation to experimental data
		self.simulation_plot_tabs = QTabBar(self)
		self.simulation_plot_tabs.addTab("Real space")
		self.simulation_plot_tabs.addTab("FFT")
		self.simulation_plot_tabs.setCurrentIndex(0)
		self.simulation_plot_tabs.currentChanged.connect(self.updateSimulationPlotView)

		# hide these during normal pyatoms use
		self.simulation_plot_tabs.hide()

		tabLayout = QHBoxLayout()
		tabLayout.addStretch(1)
		tabLayout.addWidget(self.simulation_plot_tabs)
		tabLayout.addStretch(1)

		vlayout.addLayout(tabLayout)

		# this is the Canvas Widget that displays the 'figure'
		# it takes the 'figure' instance as a parameter to __init__
		self.canvas = FigureCanvas(self.figure)

		# This connects a button press event when u click on a plot, to the class method self.onClickEvent
		# When this is activated it performs whatever actions are specified in self.onClickEvent functin
		# self.cid = self.figure.canvas.mpl_connect('button_press_event', self.onClickEvent)

		# this is the Navigation widget for matplotlib figs - includes zoom/pan/save/other cool feats
		# it takes the Canvas widget and a parent
		self.toolbar = NavigationToolbar(self.canvas, self)
		# self.toolbar.setStyleSheet("color: red;background: black")
		# self.toolbar.setStyleSheet("background-color:magenta;")
		# groupbox.setStyleSheet("background-color:magenta;")
		# self.canvas.setStyleSheet("background-color:magenta;")

		# adding tool bar to the layout
		vlayout.addWidget(self.toolbar)

		# adding canvas to the layout
		vlayout.addWidget(self.canvas)

		groupbox.setLayout(vlayout)

		# plt.tight_layout()

		self.plotAtoms()

		return groupbox

	def updateSimulationPlotView(self, index=None):
		if not hasattr(self, "ax_real") or not hasattr(self, "ax_fft"):
			return

		# normal mode: always show both plots
		if not self.comparison_mode:
			self.ax_real.set_visible(True)
			self.ax_fft.set_visible(True)

			if self.cb_r is not None:
				self.cb_r.ax.set_visible(True)

			if self.cb_k is not None:
				self.cb_k.ax.set_visible(True)

			if hasattr(self, "canvas"):
				self.canvas.draw_idle()

			return

		if index is None:
			index = self.simulation_plot_tabs.currentIndex()

		showRealSpace = index == 0

		self.ax_real.set_visible(showRealSpace)
		self.ax_fft.set_visible(not showRealSpace)

		if self.cb_r is not None:
			self.cb_r.ax.set_visible(showRealSpace)

		if self.cb_k is not None:
			self.cb_k.ax.set_visible(not showRealSpace)

		if hasattr(self, "canvas"):
			self.canvas.draw_idle()

	# COLORBAR FUNCTION TO FIX COLORBar issues. stolen from https://joseph-long.com/writing/colorbars/
	# not using this in the gui anymore bc it caused issues. leaving it here for future reference only
	def make_colorbar(self, mappable):
		from mpl_toolkits.axes_grid1 import make_axes_locatable
		import matplotlib.pyplot as plt
		last_axes = plt.gca()
		ax = mappable.axes
		fig = ax.figure
		divider = make_axes_locatable(ax)
		cax = divider.append_axes("right", size="5%", pad=0.05)
		cbar = fig.colorbar(mappable, cax=cax)
		plt.sca(last_axes)
		return cbar

	def initColormapDropdown(self):
		groupBox = QGroupBox("Colormap")

		# Add a dropdown list to choose colormap to use for plotting the REAL SPACE image
		self.dropdownColormap_RS = QComboBox(self)
		self.dropdownColormap_RS.addItems(self.colormapList)
		self.dropdownColormap_RS.setCurrentText(self.colormap_RS)

		# This is/updates the label/text to the chosen text from the dropdown/combo list
		self.colormapLabel_RS= QLabel("Image: ", self) # idk what this actually is for

		# This sets the current value of colormap instance variable (the one thats actually used in the plotting functions) to the default / current value
		self.colormap_RS = self.dropdownColormap_RS.currentText()

		# To update which text appears in the coombo box to the chosen text from the dropdown/combo list
		self.dropdownColormap_RS.currentTextChanged.connect(self.updateColormap)


		# Add a dropdown list to choose colormap to use for plotting the REAL SPACE image
		self.dropdownColormap_FFT = QComboBox(self)
		self.dropdownColormap_FFT.addItems(self.colormapList)
		self.dropdownColormap_FFT.setCurrentText(self.colormap_FFT)

		# This is/updates the label/text to the chosen text from the dropdown/combo list
		self.colormapLabel_FFT = QLabel("FFT:", self) # idk what this actually is for

		# This sets the current value of colormap instance variable (the one thats actually used in the plotting functions) to the default / current value
		self.colormap_FFT = self.dropdownColormap_FFT.currentText()

		# To update which text appears in the coombo box to the chosen text from the dropdown/combo list
		self.dropdownColormap_FFT.currentTextChanged.connect(self.updateColormap)


		vlayout = QVBoxLayout()


		# Place the combobox
		hlayout = QHBoxLayout()
		hlayout.addWidget(self.colormapLabel_RS)
		hlayout.addWidget(self.dropdownColormap_RS)


		hlayout2 = QHBoxLayout()
		hlayout2.addWidget(self.colormapLabel_FFT)
		hlayout2.addWidget(self.dropdownColormap_FFT)

		vlayout.addLayout(hlayout)
		vlayout.addLayout(hlayout2)

		# groupBox.setLayout(vlayout) # Add the widgets and value text to the groupbox






		self.vmax_fft_label = QLabel("FFT<sub>max</sub>", self)
		self.vmax_fft_label.setToolTip("Max value for FFT")
		self.vmax_fft_input = QLineEdit(self)
		self.vmax_fft_input.returnPressed.connect(self.update_vmax_fft) # Connect this intput dialog whenever the enter/return/tab button is pressed or you click away from the widget box
		self.vmax_fft_input.setPlaceholderText(str(self.vmax_fft))
		self.vmax_fft_input.setToolTip("Max value for FFT")
		# self.cmax_fft_input.setFixedWidth(60)


		self.vmax_fft_btn = QPushButton("Go", self) # Create a QPushButton so users can press enter and/or click this button to update! connect to the same update function!
		self.vmax_fft_btn.clicked.connect(self.update_vmax_fft)
		self.vmax_fft_btn.setAutoDefault(False)
		self.vmax_fft_btn.setToolTip("Max value for FFT")



		#### NOTE: if you do QVBoxLayout(self) --> SOMETIMES will place widgets at the top left corner, VERY annoying
		vlayout2 = QVBoxLayout() # do NOT put self in here, otherwise the vmax stuff is in the wrong place and inaccessible
		vlayout2.addWidget(self.vmax_fft_label)
		vlayout2.addWidget(self.vmax_fft_input)
		vlayout2.addWidget(self.vmax_fft_btn)

		hlayout3 = QHBoxLayout(self)
		hlayout3.addLayout(vlayout)
		hlayout3.addLayout(vlayout2)


		groupBox.setLayout(hlayout3)



		return groupBox

	def updateColormap(self):
		# self.colormap_RS.setText(text)
		# This updates the value of colormap whenever its changed and so when you click the buttoon it updates the plot to the selected value from dropdown list
		self.colormap_RS = self.dropdownColormap_RS.currentText()
		self.colormap_FFT = self.dropdownColormap_FFT.currentText()

		self.plotAtoms()

		if self.experimental_data is not None:
			self.updateExperimentalPlot()

		self.harry_counter += 1
		self.updateHarryCounter()

	def update_vmax_fft(self):

		try: 	# I used eval() instead of float() in case an input is a mathematical expression like '3.2-1.9'
				# https://stackoverflow.com/questions/9383740/what-does-pythons-eval-do
			self.vmax_fft = eval(self.vmax_fft_input.text())
			self.vmax_fft_input.setPlaceholderText(str(self.vmax_fft))
			self.plotAtoms()

			if self.experimental_data is not None:
				self.updateExperimentalPlot()

			self.harry_counter += 1
			self.updateHarryCounter()
		except:
			# try/except to handle errors in case the input is a string, so it doesnt just crash, instead it pops up an error window
			# https://www.w3schools.com/python/python_try_except.asp
			# Pop up button syntax: https://pythonprogramminglanguage.com/pyqt5-message-box/
			self.vmax_fft_error = QMessageBox()
			self.vmax_fft_error.setWindowTitle("Error")
			self.vmax_fft_error.setText("Type in a number or numerical expression")
			self.vmax_fft_error.setInformativeText("Your input for FFT<sub>max</sub> is: " +  str(self.vmax_fft_input.text()))
			self.vmax_fft_error.setIcon(QMessageBox.Warning)
			self.vmax_fft_error.setStandardButtons(QMessageBox.Retry)
			x = self.vmax_fft_error.exec()



	# THIS IS THE ACTUAL PLOTTING FUNCTION
	def plotAtoms(self):
		# temporarily remove the FFT selector before rebulding the plot axes
		fft_selection_was_enabled = self.fft_filter_enabled

		if self.fft_selector is not None:
			self.fft_selector.set_active(False)
			self.fft_selector.disconnect_events()
			self.fft_selector = None

		# clearing old figure
		self.figure.clear()

		self.cb_r = None
		self.cb_k = None

		# normal pyatoms keeps the original side-by-side layout
		# comparison mode stacks the two plots so tabs can switch between them
		if self.comparison_mode:
			self.grid = GridSpec(nrows=1, ncols=1)
		else:
			self.grid = GridSpec(nrows=1, ncols=2, wspace=0.50)

		# old line-profile artists belonged to the axes that were just deleted
		self.line_profile_artist = None
		self.line_profile_start_artist = None
		self.line_profile_end_artist = None
		self.line_profile_preview = None

		# reset FFT selection patches after rebuilding the figure
		self.fft_selection_patches = []

		# if moire btn is  NOT single (ie, bilayer or trilayer), then run the moirelattice code
		if self.moireBtn != 'Single':
			self.Z, self.fftZ = moirelattice(self.pix, self.L, self.a, self.b, self.c, self.moireBtn, self.modeBtn, self.lattice1, self.lattice2, self.lattice3, self.theta_im, self.theta_tw, self.theta_tw2, self.e11, self.e12, self.e22, self.d11, self.d12, self.d22, self.f11, self.f12, self.f22, self.alpha1, self.beta1, self.alpha2, self.beta2, self.alpha3, self.beta3, self.eta, self.xi, self.origin1, self.origin2, self.origin3, self.filter_bool, self.sigma, self.center, self.strain1_frame, self.strain2_frame, self.strain3_frame)

		# if moire btn is clicked no, only plot a single lattice using the lattice1 parameters. all lattice2 inputs are ignored
		else: # if moirebtn is clicked to SINGLE layer, just run hexatoms/squareatoms/stripes,
			if self.lattice1 == 'Hexagonal':
				self.Z, self.fftZ = hexatoms(self.pix, self.L, self.a, self.theta_im, self.e11, self.e12, self.e22, self.alpha1, self.beta1, self.origin1, self.center, self.strain1_frame)
			elif self.lattice1 == 'Square':
				self.Z, self.fftZ = squareatoms(self.pix, self.L, self.a, self.theta_im, self.e11, self.e12, self.e22, self.center, self.strain1_frame)
			elif self.lattice1 == 'Stripes':
				self.Z, self.fftZ = stripes(self.pix, self.L, self.a, self.theta_im, self.e11, self.e12, self.e22, self.center, self.strain1_frame)

			# Normalize the FFTs to be between 0-1 (bc hexatoms only normalizes Z, moirelattice is what normalizes fftZ, but if you chose single lattice, moirelattice code isnt run. so need to normalize the FFT here)
			self.fftZ = mat2gray(self.fftZ)


		self.Z_ideal = self.Z.copy()

		self.Z = self.applyRawDrift(self.Z_ideal)

		# single layers dont go through moirelattice so we need to filter them here
		single_lowpass = self.moireBtn == 'Single' and self.filter_bool and self.sigma > 0

		if single_lowpass:
			self.Z = gaussian_filter(self.Z, self.sigma, mode='mirror')

			if np.ptp(self.Z) > 0:
				self.Z = mat2gray(self.Z)
			else:
				self.Z = np.zeros_like(self.Z)

		# keep the complex FFT for 2D FFT filtering
		self.fft_complex = npf.fftshift(npf.fft2(self.Z - np.mean(np.mean(self.Z))))

		# rebuild saved selections on the new FFT grid before using the filtered image
		if self.fft_selections:
			self.buildFFTMask()

		# recalculate the displayed FFT if drift or single layer filtering changed the image
		if self.drift_bool == True or single_lowpass:
			self.fftZ = np.abs(self.fft_complex)

			if np.ptp(self.fftZ) > 0:
				self.fftZ = mat2gray(self.fftZ)
			else:
				self.fftZ = np.zeros_like(self.fftZ)


		# Create an axis for plotting - the matplotlib gridspec figure was defined in self.__init__ in the GUI app
		# ax00 = self.figure.add_subplot(self.grid[0,0])
		# ax01 = self.figure.add_subplot(self.grid[0,1])

		# keep references to the real space and FFT axes for interactive tools
		self.ax_real = self.figure.add_subplot(self.grid[0, 0])

		if self.comparison_mode:
			self.ax_fft = self.figure.add_subplot(self.grid[0, 0])
		else:
			self.ax_fft = self.figure.add_subplot(self.grid[0, 1])


		# Fix to correct for issue with Matplotlib version 3.5.1 creating cartoonishly large fonts
		import matplotlib as mpl
		mpl_ver = mpl.__version__.split('.')


		# Get the operating system, since this font issue only affects OSX (at the moment)
		import platform
		OS = platform.uname().system

		if OS != 'Windows' and mpl_ver[0] == '3' and mpl_ver[1] == '5':
			# Set new font sizes and spacings to correct issue with Matplotlib 3.5.x
			params = {'font.size': 5,
			'axes.linewidth':0.5,
			'xtick.major.size': 0.5,
			'xtick.major.width': 0.5}

			plt.rcParams.update(params)
			plt.xticks(fontsize=5)
			plt.yticks(fontsize=5)

			self.ax_real.tick_params(labelsize=5)
			self.ax_fft.set_xlabel('$k_x$ (nm⁻¹)',fontsize=5)
			self.ax_fft.set_ylabel('$k_y$ (nm⁻¹)',fontsize=5)
			self.ax_fft.tick_params(labelsize=5)
			self.ax_fft.xaxis.set_tick_params(width=0.5)
			self.ax_fft.yaxis.set_tick_params(width=0.5)

			# plt.tight_layout(pad=0.5,w_pad = 1,h_pad=1) # nothing workd :(

			for axis in ['top','bottom','left','right']:
				self.ax_real.spines[axis].set_linewidth(0.5)
				self.ax_fft.spines[axis].set_linewidth(0.5)



		# Plot original image
		# fig1 = ax00.imshow(self.Z, cmap = self.colormap_RS, extent=[0,self.L,0,self.L])

		# choose which real space image to display
		Z_display = self.getFFTFilteredImage()

		self.real_space_plot = self.ax_real.imshow(Z_display, cmap = self.colormap_RS, extent=self.getSimulationExtent(), origin = "lower")
		self.ax_real.set_xticks([])
		self.ax_real.set_yticks([])
		self.ax_real.set_title('Real space image')
		self.ax_real.grid(False)
		self.cb_r = self.figure.colorbar(self.real_space_plot, ax=self.ax_real, fraction=0.046, pad=0.04)
		self.cb_r.ax.tick_params(width=0.5)
		# if Log mode is enabled for moire lattice, estimate best image range from histogram
		if self.modeBtn == 'Log':
			Zhist,bins = np.histogram(self.Z[:],self.pix//2,density=True)
			self.c_min = bins[Zhist.searchsorted(0.2)]
			self.real_space_plot.set_clim(self.c_min,1.0)
		# plt.tight_layout()

		# Plot a circular with the radius of the half-width at half-max of a 2D gaussian of width w, HWHM = sqrt(2*log(2))*w
		if self.filter_bool == True and self.sigma != 0:
			self.sigma_real = self.sigma*self.L/(self.pix-1) # Convert pixels to real-space units
			# square_size = self.L/4
			# square = plt.Rectangle((-3*self.L/8 - square_size/2, -3*self.L/8 - square_size/2), square_size, square_size, fc = 'black', ec = 'white')
			square = plt.Rectangle((-3*self.L/8 - 2*self.sigma_real,-3*self.L/8 - 2*self.sigma_real), 4*self.sigma_real, 4*self.sigma_real, fc='black',ec='white')
			circ = plt.Circle((-3*self.L/8,-3*self.L/8),self.sigma_real*np.sqrt(2*np.log(2)),fill=True,color='white',alpha=0.5)
			self.ax_real.add_artist(square)
			self.ax_real.add_artist(circ)

		from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
		import matplotlib.font_manager as fm
		# fontprops = fm.FontProperties(size=12)
		scalebar_Z = AnchoredSizeBar(self.ax_real.transData, np.ceil(self.L/10 *2)/2, str(np.ceil(self.L/10 *2)/2) + ' nm',
					     'lower right', pad=0.5, sep=5, borderpad=0.5, frameon=True, color='black', label_top=True)

		self.ax_real.add_artist(scalebar_Z)

		# Plot FFT of original image

		# Calculate min/max extent of k-space using simulation sampling interval, L/(N-1)
		dx = self.L / (self.pix - 1)

		self.freq = np.fft.fftfreq(self.pix, d=dx)

		dk = 2 * np.pi / (self.pix * dx)

		#imshow expects pixel boundaries rather than bin centers
		extL = 2 * np.pi * np.min(self.freq) - dk / 2
		extR = 2 * np.pi * np.max(self.freq) + dk / 2

		# # Below is an explicit calculation to see how Numpy sorts the frequencies for even/odd N pixels
		# if self.pix%2==0:
		# 	extL = -self.pix*np.pi/self.L
		# 	extR = (self.pix-2)*np.pi/self.L
		# else:
		# 	extL = -(self.pix-1)*np.pi/self.L
		# 	extR = (self.pix-1)*np.pi/self.L


		if self.comparison_mode:
			# none + linear reproduces the original FFT exactly
			if (
				self.comparison_fft_window == "None"
				and self.comparison_fft_scale == "Linear"
			):
				fig2 = self.ax_fft.imshow(
					self.fftZ,
					cmap=self.colormap_FFT,
					extent=[extL, extR, extL, extR],
					vmax=self.vmax_fft,
					origin="lower"
				)

			else:
				# apply the selected comparison FFT processing
				simulationDx = self.L / (self.pix - 1)
				simulationDy = self.L / (self.pix - 1)

				simulationFFTDisplay, simulationFFTExtent = self.calculateComparisonFFTDisplay(
					self.Z,
					simulationDx,
					simulationDy
				)

				fig2 = self.ax_fft.imshow(
					simulationFFTDisplay,
					cmap=self.colormap_FFT,
					extent=simulationFFTExtent,
					origin="lower",
					vmin=0.0,
					vmax=self.vmax_fft
				)
		else:
			# normal PyAtoms behavior remains unchanged
			fig2 = self.ax_fft.imshow(
				self.fftZ,
				cmap=self.colormap_FFT,
				extent=[extL, extR, extL, extR],
				vmax=self.vmax_fft,
				origin="lower"
			)
		self.ax_fft.set_xlabel('$k_x$ (nm⁻¹)')
		self.ax_fft.set_ylabel('$k_y$ (nm⁻¹)')#20)
		self.ax_fft.set_title('FFT')
		self.ax_fft.grid(False)

		self.cb_k = self.figure.colorbar(fig2, ax=self.ax_fft, fraction=0.046, pad=0.04)
		self.cb_k.ax.tick_params(width=0.5)
		# plt.tight_layout()

		if self.filter_bool == True and self.sigma != 0:
			sigma_k = 1/self.sigma_real # The width of gaussian in k-space
			circ_k = plt.Circle((0,0),sigma_k*np.sqrt(2*np.log(2)),fill=False,color='red')
			self.ax_fft.add_artist(circ_k)

		# Fix to correct for issue with Matplotlib version 3.5.x creating large fonts, thick lines, etc
		import matplotlib as mpl
		mpl_ver = mpl.__version__.split('.')

		# Get the operating system, since this font issue only affects OSX (at the moment)
		import platform
		OS = platform.uname().system

		if OS != 'Windows' and mpl_ver[0] == '3' and mpl_ver[1] == '5':
			# Set new font sizes and spacings to correct issue with Matplotlib 3.5.x
			params = {'font.size': 5,
			'axes.linewidth':0.5,
			'xtick.major.size': 0.5,
			'xtick.major.width': 0.5}
			plt.rcParams.update(params)
			# plt.rcParams['font.size']= 5
			# plt.rcParams['axes.linewidth'] = 0.5
			# plt.rcParams['xtick.major.size'] = 0.5
			# plt.rcParams['xtick.major.width'] = 0.5
			plt.xticks(fontsize=5)
			plt.yticks(fontsize=5)
			self.ax_fft.set_xlabel('$k_x$ (nm⁻¹)',fontsize=5)
			self.ax_fft.set_ylabel('$k_y$ (nm⁻¹)',fontsize=5)
			self.ax_fft.tick_params(labelsize=5)
			self.ax_real.tick_params(labelsize=5)
			self.ax_fft.xaxis.set_tick_params(width=0.5)
			self.ax_fft.yaxis.set_tick_params(width=0.5)
			self.cb_r.ax.tick_params(width=0.5)
			self.cb_k.ax.tick_params(width=0.5)
			# plt.tight_layout(pad=0.5,w_pad = 1,h_pad=1) # nothing workd :(

			for axis in ['top','bottom','left','right']:
				self.ax_real.spines[axis].set_linewidth(0.5)
				self.ax_fft.spines[axis].set_linewidth(0.5)


		# redraw any stored FFT selections only while the 2D FFT filter tab is active
		if self.filter_tabs.currentIndex() == 1 and len(self.fft_selections) > 0:
			self.drawFFTSelections()

		# recreate the FFT selector after the new axes are rebuilt
		if fft_selection_was_enabled:
			self.createFFTSelector()

		# redraw and recalculate a stored line profile after rebuilding the axes
		if len(self.line_profiles) > 0:
			self.redrawAllLineProfiles()

		self.updateSimulationPlotView()
		self.canvas.draw()


	def initSaveButton(self):
		groupBox = QGroupBox("Save files")
		groupBox.setToolTip("Creates a new folder and saves the real space image array as a .txt file,\na new .txt file with the input parameters\nand .png files of each image")

		# # Add Qline Edit to enter file name
		# self.saveFileName = QLineEdit(self)
		# self.saveFileName.returnPressed.connect(self.updateSaveButton) # Connect this intput dialog whenever the enter/return button is pressed
		# self.saveFileName.setPlaceholderText('Save as...')

		self.saveLabel = QLabel("Input file name only\n(no extension)")
		self.saveLabel.setWordWrap(True)
		self.saveLabel.setMinimumHeight(35)

		# Add QPushButton to open file directory whenever you want to save
		self.save_btn = QPushButton("Click to save", self)
		self.save_btn.clicked.connect(self.updateSaveButton)
		self.save_btn.setAutoDefault(False) # This is so its not default on, you can press enter on other widgets and this window wont pop up

		self.import_btn = QPushButton("Import settings", self)
		self.import_btn.clicked.connect(self.importSettings)
		self.import_btn.setAutoDefault(False)




		vlayout = QVBoxLayout()
		vlayout.setAlignment(Qt.AlignTop)

		vlayout.addWidget(self.saveLabel)

		vlayout.addWidget(self.save_btn)
		vlayout.addWidget(self.import_btn)

		# vlayout.setSpacing(2)
		groupBox.setLayout(vlayout)


		return groupBox

	def initOutputTabs(self):
		"""
		Combine the save controls and colormap controls into
		one tabbed output widget.
		"""

		groupBox = QGroupBox("Misc.")

		layout = QVBoxLayout()
		layout.setContentsMargins(4, 4, 4, 4)
		layout.setSpacing(2)

		self.output_tabs = QTabWidget()

		# build the two widgets we already have
		save_widget = self.initSaveButton()
		colormap_widget = self.initColormapDropdown()

		# get rid of the titles/borders on the inner group boxes -->
		# the outer Output group box already has them
		save_widget.setTitle("")
		save_widget.setStyleSheet(
			"QGroupBox { border: none; margin-top: 0px; }"
		)

		colormap_widget.setTitle("")
		colormap_widget.setStyleSheet(
			"QGroupBox { border: none; margin-top: 0px; }"
		)

		# put the existing widgets in their own tabs
		self.output_tabs.addTab(
			save_widget,
			"Save files"
		)

		self.output_tabs.addTab(
			colormap_widget,
			"Colormap"
		)

		layout.addWidget(self.output_tabs)
		groupBox.setLayout(layout)

		return groupBox

	def setImportedRadio(self, button):
		button.blockSignals(True)
		button.setChecked(True)
		button.blockSignals(False)

	def importSettings(self):
		self.importFileName = QFileDialog.getOpenFileName(
			self,
			"Import PyAtoms settings",
			os.getcwd(),
			"PyAtoms parameter files (*_params.txt);;Text files (*.txt)"
		)

		if self.importFileName[0] == "":
			return

		try:
			settings = {}
			current_lattice = None

			with open(self.importFileName[0], "r", encoding="utf-8-sig", errors="replace") as param_file:
				for raw_line in param_file:
					line = raw_line.strip()

					if line == "" or line.startswith("-"):
						continue

					if line in ("Lattice 1:", "Lattice 2:", "Lattice 3:"):
						current_lattice = line[:-1]
						continue

					if ": " in line:
						key, value = line.split(": ", 1)
						settings[key.strip()] = value.strip()

					elif current_lattice is not None and current_lattice + " type" not in settings:
						settings[current_lattice + " type"] = line

			# stop the import if the file is empty
			if not settings:
				QMessageBox.warning(self, "Import error", "The selected parameter file is empty.")
				return

			# do NOT require every setting --> older pyatoms files dont have the updates
			# so we want to preserve backwards compatability
			recognized_anchors = {"# of layers", "Pix", "L (nm)", "Lattice 1 type", "a (nm)"}

			if not any(key in settings for key in recognized_anchors):
				QMessageBox.warning(self, "Import error", "The selected file does not appear to be a PyAtoms parameter file.")
				return

			skipped_settings = []

			# parsing helpers
			def parse_text(value):
				return value.strip()

			def parse_first_float(value):
				return float(value.strip().split()[0])

			def parse_pix(value):
				pix = int(value.lower().split("x", 1)[0].strip())

				if pix < 2:
					raise ValueError("pixel count must be at least 2")

				return pix

			def parse_bool(value):
				text = value.strip().lower()

				if text in ("true", "1", "yes", "on"):
					return True

				if text in ("false", "0", "no", "off"):
					return False

				raise ValueError("expected True or False")

			def parse_pair(value):
				pair = ast.literal_eval(value)

				if not isinstance(pair, (tuple, list)) or len(pair) != 2:
					raise ValueError("expected two values")

				return float(pair[0]), float(pair[1])

			def parse_layer_setting(value):
				parts = value.split(",", 1)
				layer_count = parts[0].strip()

				if layer_count not in ("Single", "Bilayer", "Trilayer"):
					raise ValueError("unrecognized layer setting: " + layer_count)

				mode = None

				if len(parts) == 2:
					mode_text = parts[1].strip()

					if ":" in mode_text:
						mode_text = mode_text.split(":", 1)[1].strip()

					if mode_text != "":
						if mode_text not in ("Simple", "Log"):

							raise ValueError("unrecognized moiré mode: "+ mode_text)

						mode = mode_text

				return layer_count, mode

			# safe GUI-setting helpers
			def set_group_button(group, button):
				buttons = group.buttons()
				previous_states = [item.blockSignals(True) for item in buttons]

				button.setChecked(True)

				for item, was_blocked in zip(buttons, previous_states):
					item.blockSignals(was_blocked)

			def set_checked_safely(widget, checked):
				was_blocked = widget.blockSignals(True)
				widget.setChecked(checked)
				widget.blockSignals(was_blocked)

			def set_combo_safely(widget, text):
				if widget.findText(text) == -1:
					raise ValueError("unsupported option: " + text)

				was_blocked = widget.blockSignals(True)
				widget.setCurrentText(text)
				widget.blockSignals(was_blocked)

			def set_attr_and_text(attr_name, widget, value, display_value=None):
				setattr(self, attr_name, value)
				widget.setText(str(value if display_value is None else display_value))

			# specialized setting helpers
			def set_layer_setting(value):
				layer_count, mode = value

				self.moireBtn = layer_count

				layer_buttons = {
					"Single": self.noMoire,
					"Bilayer": self.yesMoire,
					"Trilayer": self.trilayer
				}

				set_group_button(self.moire_btn_group, layer_buttons[layer_count])

				if mode is not None:
					self.modeBtn = mode

					mode_buttons = {
						"Simple": self.SimpleMode_btn,
						"Log": self.LogMode_btn
					}

					set_group_button(self.mode_btn_group, mode_buttons[mode])

			def set_lattice_type(attr_name, group, hex_button, square_button, stripe_button, value):
				if value == "Hexagonal":
					button = hex_button

				elif value == "Square":
					button = square_button

				elif value == "Stripes":
					button = stripe_button

				else:
					raise ValueError("unsupported lattice type: " + value)

				setattr(self, attr_name, value)
				set_group_button(group, button)

			def set_origin(attr_name, group, hollow_button, a_button, b_button, value):
				buttons ={
					"Hollow": hollow_button,
					"A-site": a_button,
					"B-site": b_button
				}

				if value not in buttons:
					raise ValueError("unsupported origin: " + value)

				setattr(self, attr_name, value)
				set_group_button(group, buttons[value])

			def set_strain_frame(attr_name, combo, lattice_number, value):
				set_combo_safely(combo, value)
				setattr(self, attr_name, value)
				self._set_strain_label_frame(lattice_number, value)

			def set_low_pass_enabled(value):
				self.filter_bool = value
				set_checked_safely(self.filter_btn, value)

			def set_drift_enabled(value):
				self.drift_bool = value
				set_checked_safely(self.drift_checkbox, value)

			def set_fast_scan_direction(value):
				set_combo_safely(self.fast_scan_dropdown, value)
				self.fast_scan_direction = value


			# apply one setting only if it exists
			# if it exists but cant be understood then we skip only that setting
			# instead of stopping the entire import
			def apply_setting(key, parser, setter):
				if key not in settings:
					return

				try:
					setter(parser(settings[key]))

				except Exception as error:
					skipped_settings.append(key + ": " + str(error))

			# layer count and moire mode
			apply_setting("# of layers", parse_layer_setting, set_layer_setting)

			# general parameters
			apply_setting("eta", parse_first_float, lambda value: set_attr_and_text("eta", self.eta_input, value))
			apply_setting("xi", parse_first_float, lambda value: set_attr_and_text("xi", self.xi_input, value))
			apply_setting("Pix", parse_pix, lambda value: set_attr_and_text("pix", self.pix_input, value))
			apply_setting("L (nm)", float, lambda value: set_attr_and_text("L", self.L_input, value))
			apply_setting("Image center offset (nm,nm)", parse_pair, lambda value: set_attr_and_text("center", self.center_input, value))
			apply_setting("Image offset angle", float, lambda value: set_attr_and_text("theta_im", self.theta_im_input, value))
			apply_setting("Low pass filter", parse_bool, set_low_pass_enabled)
			apply_setting("Sigma (real pix)", float, lambda value: set_attr_and_text("sigma", self.sigma_input, value))

			# lattice 1
			apply_setting("Lattice 1 type", parse_text, lambda value: set_lattice_type("lattice1", self.symm_btn_group, self.hex1btn, self.sq1btn, self.stripe1btn, value))
			apply_setting("a (nm)", float, lambda value: set_attr_and_text("a", self.a_input, value))

			# strain is stored internally as a decimal, but the GUI displays percent
			apply_setting("e11", float, lambda value: set_attr_and_text("e11", self.e11_input, value, f"{value * 100:g}"))
			apply_setting("e12", float, lambda value: set_attr_and_text("e12", self.e12_input, value, f"{value * 100:g}"))
			apply_setting("e22", float, lambda value: set_attr_and_text("e22", self.e22_input, value, f"{value * 100:g}"))

			apply_setting("Strain frame 1", parse_text, lambda value: set_strain_frame("strain1_frame", self.strain1_frame_dropdown, 1, value))
			apply_setting("Alpha1", float, lambda value: set_attr_and_text("alpha1", self.alpha1_input, value))
			apply_setting("Beta1", float, lambda value: set_attr_and_text("beta1", self.beta1_input, value))
			apply_setting("Origin1", parse_text, lambda value: set_origin("origin1", self.origin1_group, self.hollowsite1, self.Asite1, self.Bsite1, value))

			# lattice 2
			apply_setting("Lattice 2 type", parse_text, lambda value: set_lattice_type("lattice2", self.symm2_btn_group, self.hex2btn, self.sq2btn, self.stripe2btn, value))
			apply_setting("b (nm)", float, lambda value: set_attr_and_text("b", self.b_input, value))

			apply_setting("d11", float, lambda value: set_attr_and_text("d11", self.d11_input, value, f"{value * 100:g}"))
			apply_setting("d12", float, lambda value: set_attr_and_text("d12", self.d12_input, value, f"{value * 100:g}"))
			apply_setting("d22", float, lambda value: set_attr_and_text("d22", self.d22_input, value, f"{value * 100:g}"))

			apply_setting("Strain frame 2", parse_text, lambda value: set_strain_frame("strain2_frame", self.strain2_frame_dropdown, 2, value))
			apply_setting("Alpha2", float, lambda value: set_attr_and_text("alpha2", self.alpha2_input, value))
			apply_setting("Beta2", float, lambda value: set_attr_and_text("beta2", self.beta2_input, value))
			apply_setting("Origin2", parse_text, lambda value: set_origin("origin2", self.origin2_group, self.hollowsite2, self.Asite2, self.Bsite2, value))
			apply_setting("Twist angle (btwn lattice 1 & 2)", float, lambda value: set_attr_and_text("theta_tw", self.thetatw_input, value))

			# lattice 3
			apply_setting("Lattice 3 type", parse_text, lambda value: set_lattice_type("lattice3", self.symm3_btn_group, self.hex3btn, self.sq3btn, self.stripe3btn, value))
			apply_setting("c (nm)", float, lambda value: set_attr_and_text("c", self.c_input, value))

			apply_setting("f11", float, lambda value: set_attr_and_text("f11", self.f11_input, value, f"{value * 100:g}"))
			apply_setting("f12", float, lambda value: set_attr_and_text("f12", self.f12_input, value, f"{value * 100:g}"))
			apply_setting("f22", float, lambda value: set_attr_and_text("f22", self.f22_input, value, f"{value * 100:g}"))

			apply_setting("Strain frame 3", parse_text, lambda value: set_strain_frame("strain3_frame", self.strain3_frame_dropdown, 3, value))
			apply_setting("Alpha3", float, lambda value: set_attr_and_text("alpha3", self.alpha3_input, value))
			apply_setting("Beta3", float, lambda value: set_attr_and_text("beta3", self.beta3_input, value))
			apply_setting("Origin3", parse_text, lambda value: set_origin("origin3", self.origin3_group, self.hollowsite3, self.Asite3, self.Bsite3, value))
			apply_setting("Twist angle (btwn lattice 2 & 3)", float, lambda value: set_attr_and_text("theta_tw2", self.thetatw2_input, value))

			# scanner, drift, and time estimators
			apply_setting("Tip scanner speed", parse_first_float, lambda value: set_attr_and_text("vt", self.vt_input, value))
			apply_setting("Drift enabled", parse_bool, set_drift_enabled)
			apply_setting("Drift velocity (nm/s)", parse_pair, lambda value: set_attr_and_text("drift_velocity", self.drift_velocity_input, value))
			apply_setting("Fast scan direction", parse_text, set_fast_scan_direction)
			apply_setting("Time per spectra", parse_first_float, lambda value: set_attr_and_text("tps", self.tps_input, value))

			# refresh derived values
			self.updateResolutions()

			self.sigma_real = self.sigma * self.L / (self.pix - 1)
			self.sigma_real_label.setText("\u03C3\u1D63: %.2f nm" % self.sigma_real)

			if self.sigma_real == 0:
				self.sigma_k_label.setText("\u03C3\u2096: \u221E nm\u207B\u00B9")

			else:
				self.sigma_k_label.setText("\u03C3\u2096: %.2f nm\u207B\u00B9" % (1 / self.sigma_real))

			# recalculate time estimates from imported Pix, L, tip speed, and time per spectrum instead of importing the saved estimatees
			if self.vt > 0:
				self.time_tot = (2 * self.pix * self.L) / self.vt

				self.hrs = int(self.time_tot // 3600)
				self.remain = self.time_tot - self.hrs * 3600
				self.mins = int(self.remain // 60)
				self.sec = int(self.time_tot - (3600 * self.hrs) - (60 * self.mins))

				self.topo_eta_label.setText("Est. time: " + str(self.hrs) + "h " + str(self.mins) + "min " + str(self.sec) + "s")

				self.time_map_tot = (self.tps * self.pix * self.pix) + self.time_tot

				self.days_map = int(self.time_map_tot // 86400)
				self.remain_map = self.time_map_tot - self.days_map * 86400
				self.hrs_map = int(self.remain_map // 3600)
				self.mins_map = int(self.time_map_tot - (self.days_map * 86400) - (3600 * self.hrs_map)) // 60

				self.map_eta_label.setText("Est. time: " + str(self.days_map) + "d " + str(self.hrs_map) + "h " + str(self.mins_map) + "m")


			# everything has been imported! update the GUI and plot once
			self.updateMoireCalcLayerVisibility()
			self.updateMoireCalcDisplays()
			self.plotAtoms()

			# missing settings are normal for older files , so do not warn about them
			# only warn when a setting existed in the file but its value was unusable
			if skipped_settings:
				QMessageBox.warning(self, "Import completed with skipped settings", "The settings file was imported, but these saved values could not be applied:\n\n" + "\n".join(skipped_settings))

		except Exception:
			QMessageBox.critical(self, "Import error", traceback.format_exc())
			return

	def updateSaveButton(self):
		# The line below opens the file directory so you can choose where to save the files...
		# from https://www.tutorialexample.com/an-introduce-to-pyqt-qfiledialog-get-directory-path-with-examples-pyqt-tutorial/
		# & https://www.tutorialexample.com/an-introduce-to-pyqt-button-bind-click-event-with-examples-pyqt-tutorial/
		# & https://pythonspot.com/pyqt5-file-dialog/
		# self.dir_path = QFileDialog.getExistingDirectory(self, "Choose Directory", os.getcwd()) # This just opens the directory files. this seems like its more for opening/selecting a certain file rather than saving it
		self.saveFileName = QFileDialog.getSaveFileName(self, "Save file as...",os.getcwd())  # This returns a 2 item tuple, and the first item is the path directory w/the file name so save the files here
		# Use try/except because the gui would crash if i opened the file dialog to save a file, then pressed cancel

		if self.saveFileName[0] == "":
			return

		try:
			self.filePath=self.saveFileName[0] # This includes the full path... has form: ~/users/Desktop/folder/filename
			self.fileName = os.path.basename(self.filePath)


			# Check whether the specified path exists or not. from https://appdividend.com/2021/07/03/how-to-create-directory-if-not-exist-in-python/
			isExist = os.path.exists(self.filePath)
			if not isExist:
				# Create a new directory because it does not exist
				os.makedirs(self.filePath) # of the form ~/users/Desktop/filename (file name has no extension!)


			# Save lattice & FFT figure as png's in the created folder:
			# plt.savefig(self.fileName+'.png')
			if self.modeBtn == 'Log':
				mplimg.imsave(self.filePath + '/' + self.fileName+'.png', self.Z, cmap = self.colormap_RS, vmin = self.c_min, vmax = 1.0)
			else:
				mplimg.imsave(self.filePath + '/' + self.fileName+'.png', self.Z, cmap = self.colormap_RS, vmin = 0.0, vmax = 1.0)
			mplimg.imsave(self.filePath + '/' + self.fileName+'_FFT.png', self.fftZ, cmap = self.colormap_FFT, vmin = 0.0, vmax = self.vmax_fft)

			# Save atoms array as txt file in the created folder
			np.savetxt(self.filePath + '/' + self.fileName +'.txt', self.Z)

			# build all parameter text before creating the file
			# this prevents an incomplete blank file if one of the values causes an error
			param_text = (
				"# of layers: " + self.moireBtn + ", Moiré mode: " + self.modeBtn +
				"\neta: " + str(self.eta) + " (relative strength of sum vs product of sublattices)" +
				"\nxi: " + str(self.xi) + " (ratio of layer distance, d, to decay length, λ)" +
				"\nPix: " + str(self.pix) + " x " + str(self.pix) +
				"\nL (nm): " + str(self.L) +
				"\nImage center offset (nm,nm): " + str(self.center) +
				"\nImage offset angle: " + str(self.theta_im) +
				"\nLow pass filter: " + str(self.filter_bool) +
				"\nSigma (real pix): " + str(self.sigma) +

				"\n\n--------------------------------" +
				"\nLattice 1:" +
				"\n--------------------------------" +
				"\n" + self.lattice1 +
				"\na (nm): " + str(self.a) +
				"\ne11: " + str(self.e11) +
				"\ne12: " + str(self.e12) +
				"\ne22: " + str(self.e22) +
				"\nStrain frame 1: " + str(self.strain1_frame) +
				"\nAlpha1: " + str(self.alpha1) +
				"\nBeta1: " + str(self.beta1) +
				"\nOrigin1: " + str(self.origin1) +

				"\n\n--------------------------------" +
				"\nLattice 2:" +
				"\n--------------------------------" +
				"\n" + self.lattice2 +
				"\nb (nm): " + str(self.b) +
				"\nd11: " + str(self.d11) +
				"\nd12: " + str(self.d12) +
				"\nd22: " + str(self.d22) +
				"\nStrain frame 2: " + str(self.strain2_frame) +
				"\nAlpha2: " + str(self.alpha2) +
				"\nBeta2: " + str(self.beta2) +
				"\nOrigin2: " + str(self.origin2) +
				"\nTwist angle (btwn lattice 1 & 2): " + str(self.theta_tw) +

				"\n\n--------------------------------" +
				"\nLattice 3:" +
				"\n--------------------------------" +
				"\n" + self.lattice3 +
				"\nc (nm): " + str(self.c) +
				"\nf11: " + str(self.f11) +
				"\nf12: " + str(self.f12) +
				"\nf22: " + str(self.f22) +
				"\nStrain frame 3: " + str(self.strain3_frame) +
				"\nAlpha3: " + str(self.alpha3) +
				"\nBeta3: " + str(self.beta3) +
				"\nOrigin3: " + str(self.origin3) +
				"\nTwist angle (btwn lattice 2 & 3): " + str(self.theta_tw2) +

				"\n\n--------------------------------" +
				"\nEstimated time to take STM topography: " + str(self.hrs) + "h " + str(self.mins) + "min " + str(self.sec) + " s" +
				"\nTip scanner speed: " + str(self.vt) + " nm/s" +
				"\nDrift enabled: " + str(self.drift_bool) +
				"\nDrift velocity (nm/s): " + str(self.drift_velocity) +
				"\nFast scan direction: " + str(self.fast_scan_direction) +
				"\nEstimated time to take spectroscopy map: " + str(self.days_map) + "days " + str(self.hrs_map) + "h " + str(self.mins_map) + "min" +
				"\nTime per spectra: " + str(self.tps) + " s"
			)

			param_path = os.path.join(self.filePath, self.fileName + "_params.txt")

			with open(param_path, "w", encoding="utf-8") as param_file:
				param_file.write(param_text)

		except Exception as error:
			QMessageBox.critical(self, "Save error", "The files could not be saved.\n\n" + str(error))
			return

	def initFiltering(self):
		# groupBox = QGroupBox("Low pass filtering")
		# groupBox.setToolTip("Low pass filter the data")

		groupBox = QGroupBox("Filtering")
		groupBox.setToolTip("Filter the data")

		self.filter_target_label = QLabel("Apply to:", self)

		self.filter_target_dropdown = QComboBox(self)
		self.filter_target_dropdown.addItems([
			"Simulation",
			"Experimental",
			"Both"
		])
		self.filter_target_dropdown.setCurrentText(self.filter_target)

		# simulation is the only possible target until experimental data are loaded
		self.filter_target_label.hide()
		self.filter_target_dropdown.hide()
		self.filter_target_dropdown.setEnabled(False)

		self.filter_target_dropdown.currentTextChanged.connect(
			lambda _text: self.updateFilterTarget()
		)

		filterTargetLayout = QHBoxLayout()
		filterTargetLayout.addWidget(self.filter_target_label)
		filterTargetLayout.addWidget(self.filter_target_dropdown)
		filterTargetLayout.addStretch(1)

		self.filter_tabs = QTabWidget(self)

		self.lowpass_tab = QWidget(self)
		self.fft_filter_tab = QWidget(self)

		self.filter_tabs.addTab(self.lowpass_tab, "Low pass")
		self.filter_tabs.addTab(self.fft_filter_tab, "2D FFT filter")

		self.filter_tabs.currentChanged.connect(self.updateActiveFilterTab)

		self.filter_btn = QCheckBox("Filter")
		self.filter_btn.setChecked(False)
		self.filter_btn.stateChanged.connect(self.updateSigma)
		self.filter_btn.setToolTip("Check to filter")

		# Create vt input text box
		self.sigma_input = QLineEdit(self)
		self.sigma_input.returnPressed.connect(self.updateSigma) # Connect this intput dialog whenever the enter/return button is pressed
		self.sigma_input.setPlaceholderText(str(self.sigma))
		self.sigma_input.setFixedWidth(50)
		self.sigma_input.setToolTip("Set size of gaussian mask (in real space)")

		self.sigmaUnitLabel = QLabel('pix', self)
		self.sigmaUnitLabel.setMinimumWidth(30)

		self.sigma_btn = QPushButton("Go", self) # Create a QPushButton so users can press enter and/or click this button to update!
		self.sigma_btn.clicked.connect(self.updateSigma)
		self.sigma_btn.setAutoDefault(False)

		# Define label to display the value of the slider next to the textbox
		self.sigma_label = QLabel("Gaussian width, \u03c3:", self)

		self.sigma_real_label = QLabel("\u03C3\u1D63: %.2f nm"  % (self.sigma_real), self)

		if self.sigma_real == 0:
			sigma_k_text = "\u221e"

		else:
			sigma_k_text = "%.2f" % (1 / self.sigma_real)

		self.sigma_k_label = QLabel("\u03C3\u2096: %s nm\u207B\u00B9"  % sigma_k_text, self)


		hbox = QHBoxLayout()
		hbox.addWidget(self.filter_btn)
		hbox.addWidget(self.sigma_real_label)
		hbox.addWidget(self.sigma_k_label)

		# vlayout = QVBoxLayout(self)

		# layout for the existing low pass filter tab
		lowpass_layout = QVBoxLayout(self.lowpass_tab)

		hbox2 = QHBoxLayout()
		hbox2.addWidget(self.sigma_label)
		hbox2.addWidget(self.sigma_input)
		hbox2.addWidget(self.sigmaUnitLabel)
		hbox2.addWidget(self.sigma_btn)
		# hbox2.setSpacing(2)

		# vlayout.addLayout(hbox)
		# vlayout.addLayout(hbox2)

		# vlayout.setSpacing(3)

		# groupBox.setLayout(vlayout)
		lowpass_layout.addLayout(hbox)
		lowpass_layout.addStretch(1)
		lowpass_layout.addLayout(hbox2)

		lowpass_layout.setSpacing(6)

		# layout for the 2D FFT filter tab
		fft_filter_layout = QVBoxLayout(self.fft_filter_tab)
		fft_filter_layout.setAlignment(Qt.AlignTop)

		# button to turn FFT region selection on and off
		self.fft_select_btn = QPushButton("Select regions", self)
		self.fft_select_btn.setAutoDefault(False)
		self.fft_select_btn.setToolTip("Select regions on the FFT to filter.")
		self.fft_select_btn.clicked.connect(self.toggleFFTSelection)

		# checkbox to center new FFT selections on the origin
		self.fft_snap_origin_checkbox = QCheckBox("Snap to origin", self)
		self.fft_snap_origin_checkbox.setToolTip("Center new FFT selections on the origin.")

		self.fft_precise_checkbox = QCheckBox("Precise dimensions", self)
		self.fft_precise_checkbox.setToolTip("Enable exact width, height, and angle editing for FFT selections.")
		self.fft_precise_checkbox.toggled.connect(self.toggleFFTPreciseDimensions)

		self.fft_width_label = QLabel("Width:", self)
		self.fft_width_input = QLineEdit(self)
		self.fft_width_input.setPlaceholderText("Width")
		self.fft_width_input.setToolTip("Width of the FFT selection in reciprocal-space units.")
		self.fft_width_input.returnPressed.connect(self.applyFFTPreciseDimensions)
		self.fft_width_unit_label = QLabel("nm\u207B\u00B9", self)

		self.fft_height_label = QLabel("Height:", self)
		self.fft_height_input = QLineEdit(self)
		self.fft_height_input.setPlaceholderText("Height")
		self.fft_height_input.setToolTip("Height of the FFT selection in reciprocal-space units.")
		self.fft_height_input.returnPressed.connect(self.applyFFTPreciseDimensions)
		self.fft_height_unit_label = QLabel("nm\u207B\u00B9", self)

		self.fft_angle_label = QLabel("Angle:", self)
		self.fft_angle_input = QLineEdit(self)
		self.fft_angle_input.setPlaceholderText("0")
		self.fft_angle_input.setToolTip("Rotation angle of the FFT selection in degrees.")
		self.fft_angle_input.returnPressed.connect(self.applyFFTPreciseDimensions)
		self.fft_angle_unit_label = QLabel("\u00B0", self)

		self.fft_width_input.setFixedWidth(75)
		self.fft_height_input.setFixedWidth(75)
		self.fft_angle_input.setFixedWidth(60)

		self.fft_apply_size_btn = QPushButton("Apply", self)
		self.fft_apply_size_btn.setAutoDefault(False)
		self.fft_apply_size_btn.clicked.connect(self.applyFFTPreciseDimensions)

		# precise-dimension controls
		self.fft_precise_controls_widget = QWidget(self)
		self.fft_precise_controls_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

		fft_size_layout = QVBoxLayout(self.fft_precise_controls_widget)
		fft_size_layout.setContentsMargins(0, 2, 0, 0)
		fft_size_layout.setSpacing(4)

		fft_size_top_layout = QHBoxLayout()
		fft_size_top_layout.setSpacing(6)

		fft_size_top_layout.addWidget(self.fft_width_label)
		fft_size_top_layout.addWidget(self.fft_width_input)
		fft_size_top_layout.addWidget(self.fft_width_unit_label)

		fft_size_top_layout.addSpacing(8)

		fft_size_top_layout.addWidget(self.fft_height_label)
		fft_size_top_layout.addWidget(self.fft_height_input)
		fft_size_top_layout.addWidget(self.fft_height_unit_label)

		fft_size_top_layout.addSpacing(8)

		fft_size_top_layout.addWidget(self.fft_angle_label)
		fft_size_top_layout.addWidget(self.fft_angle_input)
		fft_size_top_layout.addWidget(self.fft_angle_unit_label)

		fft_size_top_layout.addStretch(1)
		fft_size_top_layout.addWidget(self.fft_apply_size_btn)

		fft_size_layout.addLayout(fft_size_top_layout)

		self.fft_precise_controls_widget.setVisible(False)

		# choode which version of the image to display
		self.fft_original_btn = QRadioButton("Original")
		self.fft_filtered_btn = QRadioButton("Filtered")
		self.fft_difference_btn = QRadioButton("Difference")

		self.fft_original_btn.setChecked(True)

		# keep the FFT display options mutually exclusive
		self.fft_display_btn_group = QButtonGroup(self)
		self.fft_display_btn_group.addButton(self.fft_original_btn)
		self.fft_display_btn_group.addButton(self.fft_filtered_btn)
		self.fft_display_btn_group.addButton(self.fft_difference_btn)

		self.fft_original_btn.toggled.connect(self.updateFFTFilterDisplay)
		self.fft_filtered_btn.toggled.connect(self.updateFFTFilterDisplay)
		self.fft_difference_btn.toggled.connect(self.updateFFTFilterDisplay)

		fft_display_layout = QHBoxLayout()
		fft_display_layout.addWidget(self.fft_original_btn)
		fft_display_layout.addWidget(self.fft_filtered_btn)
		fft_display_layout.addWidget(self.fft_difference_btn)

		# buttons for removing fft selections
		self.fft_undo_btn = QPushButton("Undo", self)
		self.fft_undo_btn.setAutoDefault(False)
		self.fft_undo_btn.setToolTip("Remove the most recent FFT selection")
		self.fft_undo_btn.clicked.connect(self.undoFFTSelection)

		self.fft_clear_btn = QPushButton("Clear", self)
		self.fft_clear_btn.setAutoDefault(False)
		self.fft_clear_btn.setToolTip("Clear all FFT selections")
		self.fft_clear_btn.clicked.connect(self.clearFFTSelections)

		# main FFT selection controls
		fft_selection_layout = QHBoxLayout()
		fft_selection_layout.setSpacing(6)

		fft_selection_layout.addWidget(self.fft_select_btn, 1)
		fft_selection_layout.addWidget(self.fft_undo_btn, 1)
		fft_selection_layout.addWidget(self.fft_clear_btn, 1)

		# selection options
		fft_options_layout = QHBoxLayout()
		fft_options_layout.setSpacing(12)

		fft_options_layout.addWidget(self.fft_snap_origin_checkbox)
		fft_options_layout.addStretch(1)
		fft_options_layout.addWidget(self.fft_precise_checkbox)

		fft_filter_layout.addLayout(fft_selection_layout)
		fft_filter_layout.addLayout(fft_options_layout)
		fft_filter_layout.addWidget(self.fft_precise_controls_widget)
		fft_filter_layout.addLayout(fft_display_layout)
		fft_filter_layout.setSpacing(4)

		# add the filtering tabs to the outer group box
		vlayout = QVBoxLayout()
		vlayout.addLayout(filterTargetLayout)
		vlayout.addWidget(self.filter_tabs)

		groupBox.setLayout(vlayout)

		return groupBox

	def updateFilterTarget(self):
		self.filter_target = self.filter_target_dropdown.currentText()

		# changing targets should not leave a hidden FFT selection active
		self.fft_active_selection = None
		self.fft_width_input.clear()
		self.fft_height_input.clear()
		self.fft_angle_input.clear()

		if self.fft_filter_enabled:
			self.updateFFTSelectorsForTarget()

		# redraw only the selections that belong to each FFT
		self.drawFFTSelections()
		self.drawExperimentalFFTSelections()

		# low pass filter
		if self.filter_tabs.currentIndex() == 0:
			if self.filter_btn.isChecked():
				self.updateSigma()

		# 2D FFT filter
		elif self.filter_tabs.currentIndex() == 1:
			self.buildFFTMask()
			self.updateFFTFilteredImage()

	def hideFFTSelections(self):
		for patch in self.fft_selection_patches:
			try:
				patch.remove()
			except Exception:
				pass

		self.fft_selection_patches = []

		# also remove the mirrored drawings from the experimental FFT
		for patch in self.experimental_fft_selection_patches:
			try:
				patch.remove()
			except Exception:
				pass

		self.experimental_fft_selection_patches = []

		self.canvas.draw_idle()

		if hasattr(self, "experimental_fft_canvas"):
			self.experimental_fft_canvas.draw_idle()

	def updateActiveFilterTab(self, index):
		"""
		make the lowpass and 2d fft filters mutually exclusive
		"""

		# low pass tab
		if index == 0:
			# turn off fft selectiom ode
			if self.fft_filter_enabled:
				self.toggleFFTSelection()

			# hide fft selection drawings, but keep their stored data
			self.hideFFTSelections()

			# retrn the fft display to the original image
			self.fft_original_btn.setChecked(True)

		# 2d fft filter tab
		elif index == 1:
			# turn off the lowpass filter
			if self.filter_btn.isChecked():
				self.filter_btn.setChecked(False)

			# redraw any saved fft selections
			self.drawFFTSelections()

	def toggleFFTPreciseDimensions(self, checked):
		self.fft_precise_controls_widget.setVisible(checked)

		# let the 2D FFT tab grow enough to show all of its controls
		self.fft_filter_tab.layout().activate()

		if checked:
			contentHeight = self.fft_filter_tab.layout().sizeHint().height()
			tabBarHeight = self.filter_tabs.tabBar().sizeHint().height()

			self.filter_tabs.setMinimumHeight(
				contentHeight + tabBarHeight + 8
			)
		else:
			self.filter_tabs.setMinimumHeight(0)

		# let the analysis tools area recalculate its height after this section opens/closes
		parent = self.parent()

		if parent is not None and hasattr(parent, "updateTopControlsTabHeight"):
			QTimer.singleShot(0, parent.updateTopControlsTabHeight)

		if checked and self.fft_active_selection is not None:
			if self.fft_active_selection < len(self.fft_selections):
				selection = self.fft_selections[self.fft_active_selection]

				self.fft_width_input.setText(f"{selection['width']:.4f}")
				self.fft_height_input.setText(f"{selection['height']:.4f}")
				self.fft_angle_input.setText(f"{selection['angle']:.2f}")

		self.drawFFTSelections()

	def applyFFTPreciseDimensions(self):
		"""
		apply exact width and height to the most recent FFT selection
		"""
		try:
			width = eval(self.fft_width_input.text())
			height = eval(self.fft_height_input.text())
			angle = eval(self.fft_angle_input.text())

		except ValueError:
			return

		if width <= 0 or height <= 0:
			return

		if len(self.fft_selections) == 0:
			return

		if self.fft_active_selection is None:
			return

		if self.fft_active_selection >= len(self.fft_selections):
			return

		selection = self.fft_selections[self.fft_active_selection]

		if len(selection.get("targets", {"Simulation"})) == 0:
			return

		# edit the most recently created FFT selection
		self.fft_selections[self.fft_active_selection]["width"] = width
		self.fft_selections[self.fft_active_selection]["height"] = height
		self.fft_selections[self.fft_active_selection]["angle"] = angle

		# redraw the selections and rebuild the FFT mask
		self.drawFFTSelections()
		self.buildFFTMask()

		if self.fft_filter_display != "Original":
			self.updateFFTFilteredImage()

	def createFFTSelector(self):
		"""
		create the interactive FFT ellipse selector
		"""

		# dscard the old selector before attaching one to the new FFT axes
		if self.fft_selector is not None:
			self.fft_selector.set_active(False)
			self.fft_selector.disconnect_events()
			self.fft_selector = None

		self.fft_selector = EllipseSelector(self.ax_fft, self.onFFTSelect, useblit = True, button = [1], interactive = False, props = dict(facecolor = "cyan", edgecolor = "cyan", alpha = 0.25), state_modifier_keys = {"square": "shift"})

	def createExperimentalFFTSelector(self):
		"""
		create the interactive FFT ellipse selector on the experimental FFT
		"""

		if not self.comparison_mode:
			return

		if self.experimental_data is None:
			return

		if not hasattr(self, "experimental_fft_ax"):
			return

		# discard the old selector before attaching one to the new FFT axes
		if self.experimental_fft_selector is not None:
			self.experimental_fft_selector.set_active(False)
			self.experimental_fft_selector.disconnect_events()
			self.experimental_fft_selector = None

		self.experimental_fft_selector = EllipseSelector(
			self.experimental_fft_ax,
			self.onFFTSelect,
			useblit=True,
			button=[1],
			interactive=False,
			props=dict(
				facecolor="cyan",
				edgecolor="cyan",
				alpha=0.25
			),
			state_modifier_keys={"square": "shift"}
		)

	def toggleFFTSelection(self):
		"""
		turn interactive FFT region selection on and off
		"""
		if not self.fft_filter_enabled:
			self.fft_filter_enabled = True
			self.fft_select_btn.setText("Stop selecting")

			# show both FFT tabs while selecting in comparison mode
			if self.comparison_mode:
				if hasattr(self, "simulation_plot_tabs"):
					self.simulation_plot_tabs.setCurrentIndex(1)

				if hasattr(self, "experimental_plot_tabs"):
					self.experimental_plot_tabs.setCurrentIndex(1)

			# create the FFT selector(s) for the selected dataset target
			self.updateFFTSelectorsForTarget()

			# update the mirrored region while the user drags a selection
			self.fft_press_cid = self.canvas.mpl_connect(
				"button_press_event",
				self.startFFTMirrorPreview
			)

			self.fft_motion_cid = self.canvas.mpl_connect(
				"motion_notify_event",
				self.updateFFTMirrorPreview
			)

			self.fft_release_cid = self.canvas.mpl_connect(
				"button_release_event",
				self.stopFFTMirrorPreview
			)

			self.fft_click_cid = self.canvas.mpl_connect(
				"button_press_event",
				self.selectExistingFFTRegion
			)

			# connect the same selection controls to the experimental FFT
			if (
				self.comparison_mode
				and self.experimental_data is not None
				and hasattr(self, "experimental_fft_canvas")
			):
				self.experimental_fft_press_cid = (
					self.experimental_fft_canvas.mpl_connect(
						"button_press_event",
						self.startFFTMirrorPreview
					)
				)

				self.experimental_fft_motion_cid = (
					self.experimental_fft_canvas.mpl_connect(
						"motion_notify_event",
						self.updateFFTMirrorPreview
					)
				)

				self.experimental_fft_release_cid = (
					self.experimental_fft_canvas.mpl_connect(
						"button_release_event",
						self.stopFFTMirrorPreview
					)
				)

				self.experimental_fft_click_cid = (
					self.experimental_fft_canvas.mpl_connect(
						"button_press_event",
						self.selectExistingFFTRegion
					)
				)

		else:
			self.fft_filter_enabled = False
			self.fft_select_btn.setText("Select regions")

			# turn off the FFT selector when selection mode is disabled
			if self.fft_selector is not None:
				self.fft_selector.set_active(False)
				self.fft_selector.disconnect_events()
				self.fft_selector = None

			if self.experimental_fft_selector is not None:
				self.experimental_fft_selector.set_active(False)
				self.experimental_fft_selector.disconnect_events()
				self.experimental_fft_selector = None

			# disconnect the mirrored selection preview
			if self.fft_press_cid is not None:
				self.canvas.mpl_disconnect(self.fft_press_cid)
				self.fft_press_cid = None

			if self.fft_motion_cid is not None:
				self.canvas.mpl_disconnect(self.fft_motion_cid)
				self.fft_motion_cid = None

			if self.fft_release_cid is not None:
				self.canvas.mpl_disconnect(self.fft_release_cid)
				self.fft_release_cid = None

			if self.fft_click_cid is not None:
				self.canvas.mpl_disconnect(self.fft_click_cid)
				self.fft_click_cid = None

			# disconnect the experimental FFT selection events
			if (
				self.experimental_fft_press_cid is not None
				and hasattr(self, "experimental_fft_canvas")
			):
				self.experimental_fft_canvas.mpl_disconnect(
					self.experimental_fft_press_cid
				)
				self.experimental_fft_press_cid = None

			if (
				self.experimental_fft_motion_cid is not None
				and hasattr(self, "experimental_fft_canvas")
			):
				self.experimental_fft_canvas.mpl_disconnect(
					self.experimental_fft_motion_cid
				)
				self.experimental_fft_motion_cid = None

			if (
				self.experimental_fft_release_cid is not None
				and hasattr(self, "experimental_fft_canvas")
			):
				self.experimental_fft_canvas.mpl_disconnect(
					self.experimental_fft_release_cid
				)
				self.experimental_fft_release_cid = None

			if (
				self.experimental_fft_click_cid is not None
				and hasattr(self, "experimental_fft_canvas")
			):
				self.experimental_fft_canvas.mpl_disconnect(
					self.experimental_fft_click_cid
				)
				self.experimental_fft_click_cid = None

			self.fft_drag_start = None
			self.fft_drag_axis = None

			if self.fft_main_preview is not None:
				self.fft_main_preview.remove()
				self.fft_main_preview = None

			if self.fft_mirror_preview is not None:
				self.fft_mirror_preview.remove()
				self.fft_mirror_preview = None

			self.canvas.draw_idle()

			if hasattr(self, "experimental_fft_canvas"):
				self.experimental_fft_canvas.draw_idle()

	def selectExistingFFTRegion(self, event):
		if not self.fft_precise_checkbox.isChecked():
			return

		onSimulation = event.inaxes == self.ax_fft

		onExperimental = (
			self.comparison_mode
			and self.experimental_data is not None
			and hasattr(self, "experimental_fft_ax")
			and event.inaxes == self.experimental_fft_ax
		)

		if not onSimulation and not onExperimental:
			return

		if event.xdata is None or event.ydata is None:
			return

		if len(self.fft_selections) == 0:
			return

		x = event.xdata
		y = event.ydata

		if onSimulation:
			clickTarget = "Simulation"
		else:
			clickTarget = "Experimental"

		# search newest selections first
		for i in range(len(self.fft_selections) - 1, -1, -1):
			selection = self.fft_selections[i]

			targets = selection.get("targets", {"Simulation"})

			# only allow selections belonging to the FFT that was clicked
			if clickTarget not in targets:
				continue

			center_x = selection["center_x"]
			center_y = selection["center_y"]
			width = selection["width"]
			height = selection["height"]
			angle = selection["angle"]

			if width <= 0 or height <= 0:
				continue

			# rotate the clicked point into the ellipse's local coordinates
			theta = np.deg2rad(angle)
			cosTheta = np.cos(theta)
			sinTheta = np.sin(theta)

			dx = x - center_x
			dy = y - center_y

			rotatedX = dx * cosTheta + dy * sinTheta
			rotatedY = -dx * sinTheta + dy * cosTheta

			# normalized ellipse equation
			normalizedX = rotatedX / (width / 2)
			normalizedY = rotatedY / (height / 2)

			if normalizedX**2 + normalizedY**2 <= 1:
				self.fft_active_selection = i

				self.drawFFTSelections()
				self.drawExperimentalFFTSelections()

				self.canvas.draw_idle()

				if hasattr(self, "experimental_fft_canvas"):
					self.experimental_fft_canvas.draw_idle()

				self.fft_width_input.setText(f"{width:.4f}")
				self.fft_height_input.setText(f"{height:.4f}")
				self.fft_angle_input.setText(f"{angle:.2f}")

				return


	def startFFTMirrorPreview(self, event):
		"""
		start the mirrored FFT selection preview
		"""

		# only start selections made with the left mouse button on the fft
		onSimulation = event.inaxes == self.ax_fft

		onExperimental = (
			self.comparison_mode
			and self.experimental_data is not None
			and hasattr(self, "experimental_fft_ax")
			and event.inaxes == self.experimental_fft_ax
		)

		if not onSimulation and not onExperimental:
			return

		filterTarget = getattr(self, "filter_target", "Simulation")

		# only allow previews on the dataset selected by Apply to
		if filterTarget == "Simulation" and not onSimulation:
			return

		if filterTarget == "Experimental" and not onExperimental:
			return

		if event.button != 1:
			return

		if event.xdata is None or event.ydata is None:
			return

		self.fft_drag_start = (event.xdata, event.ydata)

		# remember which FFT the drag began on
		self.fft_drag_axis = event.inaxes


	def updateFFTMirrorPreview(self, event):
		""""
		update the mirrored FFT region while dragging
		"""

		if self.fft_drag_start is None:
			return

		if self.fft_drag_axis is None:
			return

		if event.inaxes != self.fft_drag_axis:
			return

		if event.xdata is None or event.ydata is None:
			return

		x1, y1 = self.fft_drag_start
		x2 = event.xdata
		y2 = event.ydata

		snap_origin = self.fft_snap_origin_checkbox.isChecked()

		# hold Shift while dragging to constrain the selection to a circle
		shift_held = QApplication.keyboardModifiers() & Qt.ShiftModifier

		dx = x2 - x1
		dy = y2 - y1

		if snap_origin:
			width = abs(dx)
			height = abs(dy)

			if shift_held:
				size = max(width, height)
				width = size
				height = size

			center_x = 0.0
			center_y = 0.0

		else:
			if shift_held:
				diameter = np.hypot(dx, dy)

				width = diameter
				height = diameter

			else:
				width = abs(dx)
				height = abs(dy)

			center_x = (x1 + x2) / 2
			center_y = (y1 + y2) / 2

		# determine which FFT axes and selector started this drag
		if self.fft_drag_axis == self.ax_fft:
			sourceAxis = self.ax_fft
			sourceSelector = self.fft_selector
			sourceCanvas = self.canvas

		else:
			sourceAxis = self.experimental_fft_ax
			sourceSelector = self.experimental_fft_selector
			sourceCanvas = self.experimental_fft_canvas

		if shift_held or snap_origin:
			# hide matplotlib's unconstrained temporary ellipse
			if sourceSelector is not None:
				sourceSelector.set_visible(False)

			# create the main circular preview
			if self.fft_main_preview is None:
				self.fft_main_preview = Ellipse(
					(center_x, center_y),
					width,
					height,
					facecolor="cyan",
					edgecolor="cyan",
					alpha=0.25
				)

				sourceAxis.add_patch(
					self.fft_main_preview
				)

			else:
				self.fft_main_preview.center = (
					center_x,
					center_y
				)

				self.fft_main_preview.width = width
				self.fft_main_preview.height = height

		else:
			# show matplotlib's normal ellipse preview again
			if sourceSelector is not None:
				sourceSelector.set_visible(True)

			# remove our custom main preview when Shift is released
			if self.fft_main_preview is not None:
				self.fft_main_preview.remove()
				self.fft_main_preview = None


		# create the mirroed preview the first time the mouse moves
		if self.fft_mirror_preview is None:
			self.fft_mirror_preview = Ellipse(
				(-center_x, -center_y),
				width,
				height,
				facecolor="cyan",
				edgecolor="cyan",
				alpha=0.25
			)

			sourceAxis.add_patch(
				self.fft_mirror_preview
			)

		# update the existing preview as the selection changes
		else:
			self.fft_mirror_preview.center = (
				-center_x,
				-center_y
			)

			self.fft_mirror_preview.width = width
			self.fft_mirror_preview.height = height

		sourceCanvas.draw_idle()

	def stopFFTMirrorPreview(self, event):
		"""
		remove the temporary mirrored FFT selection preview
		"""

		self.fft_drag_start = None
		self.fft_drag_axis = None

		if self.fft_main_preview is not None:
			self.fft_main_preview.remove()
			self.fft_main_preview = None

		if self.fft_mirror_preview is not None:
			self.fft_mirror_preview.remove()
			self.fft_mirror_preview = None

		self.canvas.draw_idle()

		if hasattr(self, "experimental_fft_canvas"):
			self.experimental_fft_canvas.draw_idle()


	def updateFFTFilterDisplay(self):
		"""
		update which version of the real space image is displayed
		"""

		if self.fft_original_btn.isChecked():
			self.fft_filter_display = "Original"

		if self.fft_filtered_btn.isChecked():
			self.fft_filter_display = "Filtered"

		if self.fft_difference_btn.isChecked():
			self.fft_filter_display = "Difference"

		self.updateFFTFilteredImage()

	def hasFFTSelectionsForTarget(self, target):
		for selection in self.fft_selections:
			targets = selection.get("targets", {"Simulation"})

			if target in targets:
				return True

		return False

	def getExperimentalFFTFilteredImage(self):
		"""
		return the experimental real space image for the selected FFT display mode
		"""

		if self.experimental_data is None:
			return None

		if self.experimental_data.processed is None:
			return None

		originalImage = np.asarray(
			self.experimental_data.processed,
			dtype=float
		)

		# leave experimental untouched when the FFT filter is only applied to simulation
		if self.filter_target not in (
			"Experimental",
			"Both"
		):
			return originalImage

		if self.fft_filter_display == "Original":
			return originalImage

		if not self.hasFFTSelectionsForTarget("Experimental"):
			return originalImage

		if self.experimental_fft_filtered_image is None:
			return originalImage

		if self.fft_filter_display == "Filtered":
			return self.experimental_fft_filtered_image

		if self.fft_filter_display == "Difference":
			return originalImage - self.experimental_fft_filtered_image

		return originalImage

	def getFFTFilteredImage(self):
		"""
		return the real space image for the selected FFT display mode
		"""

		# leave simulation untouched when the FFT filter is only applied to experimental
		if self.filter_target not in (
			"Simulation",
			"Both"
		):
			return self.Z

		if self.fft_filter_display == "Original":
			return self.Z

		if not self.hasFFTSelectionsForTarget("Simulation"):
			return self.Z

		if self.fft_filtered_image is None:
			return self.Z

		if self.fft_filter_display == "Filtered":
			return self.fft_filtered_image

		if self.fft_filter_display == "Difference":
			return self.Z - self.fft_filtered_image

		return self.Z

	def updateFFTFilteredImage(self):
		"""
		update the displayed real space image without rebuilding the simulatiom
		"""

		if self.real_space_plot is None:
			return

		Z_display = self.getFFTFilteredImage()

		self.real_space_plot.set_data(Z_display)

		# update the displayed height range for the selected FFT components
		zmin = np.nanmin(Z_display)
		zmax = np.nanmax(Z_display)

		if zmax > zmin:
			self.real_space_plot.set_clim(zmin, zmax)


		# update the experimental real-space image independently
		if (
			self.experimental_data is not None
			and hasattr(self, "experimental_image_plot")
			and self.experimental_image_plot is not None
		):
			experimentalDisplay = self.getExperimentalFFTFilteredImage()

			if experimentalDisplay is not None:
				self.experimental_image_plot.set_data(
					experimentalDisplay
				)

				finiteMask = np.isfinite(experimentalDisplay)

				# only rescale automatically if the user hasnt changed the contrast
				current_clim = self.experimental_image_plot.get_clim()
				auto_clim = getattr(self, "_experimental_auto_clim", current_clim)

				if np.any(finiteMask) and current_clim == auto_clim:
					expMin = np.min(
						experimentalDisplay[finiteMask]
					)

					expMax = np.max(
						experimentalDisplay[finiteMask]
					)

					if expMax > expMin:
						self.experimental_image_plot.set_clim(
							expMin,
							expMax
						)

						self._experimental_auto_clim = self.experimental_image_plot.get_clim()

		# update stored line profiles to match the currently displayed FFT-filtered data
		self.refreshSimulationLineProfileData()

		if self.experimental_data is not None:
			self.refreshExperimentalLineProfileData()

		else:
			self.refreshOpenLineProfilePlot()

		self.updateOpenLineProfileInfo()

		self.canvas.draw_idle()

		if hasattr(self, "experimental_canvas"):
			self.experimental_canvas.draw_idle()



	def onFFTSelect(self, eclick, erelease):
		"""
		store a selected FFT region and its mirrored region
		"""

		x1 = eclick.xdata
		y1 = eclick.ydata
		x2 = erelease.xdata
		y2 = erelease.ydata

		# ignore selections that start or end outside the FFT axes
		if x1 is None or y1 is None or x2 is None or y2 is None:
			return

		# determine which FFT the selection came from
		onSimulation = eclick.inaxes == self.ax_fft

		onExperimental = (
			self.comparison_mode
			and self.experimental_data is not None
			and hasattr(self, "experimental_fft_ax")
			and eclick.inaxes == self.experimental_fft_ax
		)

		if not onSimulation and not onExperimental:
			return

		filterTarget = getattr(self, "filter_target", "Simulation")

		# only allow drawing on the dataset selected by Apply to
		if filterTarget == "Simulation" and not onSimulation:
			return

		if filterTarget == "Experimental" and not onExperimental:
			return

		snap_origin = self.fft_snap_origin_checkbox.isChecked()

		# hold Shift while dragging to constrain the selection to a circle
		shift_held = QApplication.keyboardModifiers() & Qt.ShiftModifier

		dx = x2 - x1
		dy = y2 - y1

		if snap_origin:
			width = abs(dx)
			height = abs(dy)

			if shift_held:
				size = max(width, height)
				width = size
				height = size

			center_x = 0.0
			center_y = 0.0

		else:
			if shift_held:
				diameter = np.hypot(dx, dy)

				width = diameter
				height = diameter

			else:
				width = abs(dx)
				height = abs(dy)

			center_x = (x1 + x2) / 2
			center_y = (y1 + y2) / 2

		# ignore selections with no area
		if width == 0 or height == 0:
			return

		if filterTarget == "Both":
			targets = {"Simulation", "Experimental"}

		elif filterTarget == "Experimental":
			targets = {"Experimental"}

		else:
			targets = {"Simulation"}

		# store one selection -> the mirrored region is generated from this one
		self.fft_selections.append({
			"center_x": center_x,
			"center_y": center_y,
			"width": width,
			"height": height,
			"angle": 0.0,
			"targets": targets
		})

		self.fft_active_selection = len(self.fft_selections) - 1

		if self.fft_precise_checkbox.isChecked():
			self.fft_width_input.setText(f"{width:.4f}")
			self.fft_height_input.setText(f"{height:.4f}")
			self.fft_angle_input.setText("0.00")

		self.drawFFTSelections()
		self.buildFFTMask()

		if self.fft_filter_display != "Original":
			self.updateFFTFilteredImage()

		# hide the selector's temporary ellipse after storign the selection
		if self.fft_selector is not None:
			self.fft_selector.set_visible(False)

		if self.experimental_fft_selector is not None:
			self.experimental_fft_selector.set_visible(False)

	def drawFFTSelections(self):
		""""
		draw stored FFT selections and their mirrored regions
		"""

		# remove previously drawn selection patches before redrawing
		for patch in self.fft_selection_patches:
			patch.remove()

		self.fft_selection_patches = []

		# redraw every saved selection
		for i, selection in enumerate(self.fft_selections):
			targets = selection.get("targets", {"Simulation"})

			if "Simulation" not in targets:
				continue

			center_x = selection["center_x"]
			center_y = selection["center_y"]
			width = selection["width"]
			height = selection["height"]
			angle = selection["angle"]

			# make the active selection easier to see
			is_active = self.fft_precise_checkbox.isChecked() and i == self.fft_active_selection

			linewidth = 2.5 if is_active else 1.0
			edgecolor = "yellow" if is_active else "cyan"

			# selected region
			ellipse = Ellipse((center_x, center_y), width, height, angle = angle, facecolor = "cyan", edgecolor = edgecolor, alpha = 0.25)
			self.ax_fft.add_patch(ellipse)
			self.fft_selection_patches.append(ellipse)

			# mirrored region across the FFT origin
			mirror_ellipse = Ellipse((-center_x, -center_y), width, height, angle = angle, facecolor = "cyan", edgecolor = edgecolor, alpha = 0.25)
			self.ax_fft.add_patch(mirror_ellipse)
			self.fft_selection_patches.append(mirror_ellipse)

		self.canvas.draw_idle()

		self.drawExperimentalFFTSelections()

	def updateFFTSelectorsForTarget(self):
		if not self.fft_filter_enabled:
			return

		filterTarget = getattr(self, "filter_target", "Simulation")

		# Simulation selector
		if filterTarget in ("Simulation", "Both"):
			self.createFFTSelector()

		else:
			if self.fft_selector is not None:
				self.fft_selector.set_active(False)
				self.fft_selector.disconnect_events()
				self.fft_selector = None

		# Experimental selector
		if (
			filterTarget in ("Experimental", "Both")
			and self.experimental_data is not None
		):
			self.createExperimentalFFTSelector()

		else:
			if self.experimental_fft_selector is not None:
				self.experimental_fft_selector.set_active(False)
				self.experimental_fft_selector.disconnect_events()
				self.experimental_fft_selector = None

	def drawExperimentalFFTSelections(self):
		if not self.comparison_mode:
			return

		if self.experimental_data is None:
			return

		if not hasattr(self, "experimental_fft_ax"):
			return

		# remove previously drawn selection patches before redrawing
		for patch in self.experimental_fft_selection_patches:
			try:
				patch.remove()
			except Exception:
				pass

		self.experimental_fft_selection_patches = []

		# redraw every saved selection
		for i, selection in enumerate(self.fft_selections):
			targets = selection.get("targets", {"Simulation"})

			if "Experimental" not in targets:
				continue

			center_x = selection["center_x"]
			center_y = selection["center_y"]
			width = selection["width"]
			height = selection["height"]
			angle = selection["angle"]

			# make the active selection easier to see
			is_active = (
				self.fft_precise_checkbox.isChecked()
				and i == self.fft_active_selection
			)

			linewidth = 2.5 if is_active else 1.0
			edgecolor = "yellow" if is_active else "cyan"

			# selected region
			ellipse = Ellipse(
				(center_x, center_y),
				width,
				height,
				angle=angle,
				facecolor="cyan",
				edgecolor=edgecolor,
				linewidth=linewidth,
				alpha=0.25
			)

			self.experimental_fft_ax.add_patch(ellipse)
			self.experimental_fft_selection_patches.append(ellipse)

			# mirrored region across the FFT origin
			mirror_ellipse = Ellipse(
				(-center_x, -center_y),
				width,
				height,
				angle=angle,
				facecolor="cyan",
				edgecolor=edgecolor,
				linewidth=linewidth,
				alpha=0.25
			)

			self.experimental_fft_ax.add_patch(mirror_ellipse)
			self.experimental_fft_selection_patches.append(mirror_ellipse)

		self.experimental_fft_canvas.draw_idle()

	def buildFFTSelectionMask(self, kx, ky, target):
		"""
		build the stored FFT selections on a supplied reciprocal-space grid
		"""

		KX, KY = np.meshgrid(kx, ky)
		mask = np.zeros(KX.shape, dtype=bool)

		for selection in self.fft_selections:
			targets = selection.get("targets", {"Simulation"})

			if target not in targets:
				continue

			center_x = selection["center_x"]
			center_y = selection["center_y"]
			radius_x = selection["width"] / 2
			radius_y = selection["height"] / 2
			angle = selection.get("angle", 0.0)

			if radius_x <= 0 or radius_y <= 0:
				continue

			theta = np.deg2rad(angle)
			cosTheta = np.cos(theta)
			sinTheta = np.sin(theta)

			# selected ellipse
			dx = KX - center_x
			dy = KY - center_y

			rotatedX = dx * cosTheta + dy * sinTheta
			rotatedY = -dx * sinTheta + dy * cosTheta

			selected_region = (
				(rotatedX / radius_x) ** 2
				+ (rotatedY / radius_y) ** 2
				<= 1
			)

			# mirrored ellipse
			dxMirror = KX + center_x
			dyMirror = KY + center_y

			rotatedMirrorX = dxMirror * cosTheta + dyMirror * sinTheta
			rotatedMirrorY = -dxMirror * sinTheta + dyMirror * cosTheta

			mirrored_region = (
				(rotatedMirrorX / radius_x) ** 2
				+ (rotatedMirrorY / radius_y) ** 2
				<= 1
			)

			mask = mask | selected_region | mirrored_region

		# mirroring the selection about the origin works fine for MOST frequencies,
		# but i run into an issue at the nyquist boundaries bc the fft grid is discrete and periodic

		# could end up with the wrong amplitdude if only one of the conjugate peaks is in the mask

		# first have to undo the fftshift so we work with the original fft indexing (zero freq at index 0)
		unshiftedMask = np.fft.ifftshift(mask)
		ny, nx = unshiftedMask.shape

		# conugate partner of index i is (-i) % N instead of just -i
		# modulo takes care of wraparound at nyquist boundaries

		# using nx and ny separaetly since experimental images arent usually square
		# either dimension can be even or odd
		mirroredMask = unshiftedMask[np.ix_(
            (-np.arange(ny)) % ny,
            (-np.arange(nx)) % nx
        )]

		# take union of two masks so we keep everything the user selected and include any missing conjugate partners

		# shift back since the rest of our filtering is done using the centered one
		mask = np.fft.fftshift(unshiftedMask | mirroredMask)

		return mask

	def buildFFTMask(self):
		"""
		create a mask from the selected FFT regions
		"""

		# start with an empty mask the same size as the FFT
		mask = np.zeros(self.fft_complex.shape, dtype=bool)

		if len(self.fft_selections) == 0:
			self.fft_mask = mask
			self.fft_filtered_image = np.zeros_like(self.Z)

			if self.experimental_data is not None:
				experimentalImage = np.asarray(self.experimental_data.processed, dtype=float)

				self.experimental_fft_mask = np.zeros(experimentalImage.shape, dtype=bool)
				self.experimental_fft_complex = None
				self.experimental_fft_filtered_image = np.zeros_like(experimentalImage)

			return mask

		# reciprocal space coords used by the displayed FFT
		k = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(self.pix, d=self.L/(self.pix-1)))

		mask = self.buildFFTSelectionMask(k, k, "Simulation")

		self.fft_mask = mask

		# reconstrut the selected FFT components when the mask changes
		selected_fft = self.fft_complex * self.fft_mask
		self.fft_filtered_image = np.real(npf.ifft2(npf.ifftshift(selected_fft)))

		# build the same physical mask independently on the experimental FFT grid
		if self.experimental_data is not None and self.experimental_data.processed is not None:
			experimentalImage = np.asarray(self.experimental_data.processed, dtype=float)

			ny, nx = experimentalImage.shape

			xCoords = np.asarray(self.experimental_data.x_display_nm, dtype=float)
			yCoords = np.asarray(self.experimental_data.y_display_nm, dtype=float)

			if nx > 1 and ny > 1 and len(xCoords) > 1 and len(yCoords) > 1:
				dx = abs(float(np.mean(np.diff(xCoords))))
				dy = abs(float(np.mean(np.diff(yCoords))))

				kx = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(nx, d=dx))
				ky = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(ny, d=dy))

				self.experimental_fft_mask = self.buildFFTSelectionMask(kx, ky, "Experimental")

				finiteMask = np.isfinite(experimentalImage)

				if np.any(finiteMask):
					imageMean = np.mean(experimentalImage[finiteMask])

					fftInput = np.nan_to_num(
						experimentalImage - imageMean,
						nan=0.0,
						posinf=0.0,
						neginf=0.0
					)

				else:
					fftInput = np.zeros_like(experimentalImage)

				self.experimental_fft_complex = np.fft.fftshift(np.fft.fft2(fftInput))

				selectedExperimentalFFT = self.experimental_fft_complex * self.experimental_fft_mask

				self.experimental_fft_filtered_image = np.real(
					np.fft.ifft2(np.fft.ifftshift(selectedExperimentalFFT))
				)

				# preserve locations that were missing in the original STM image
				self.experimental_fft_filtered_image[~finiteMask] = np.nan

		return mask


	def undoFFTSelection(self):
		filterTarget = getattr(self, "filter_target", "Simulation")

		if filterTarget == "Both":
			targetNames = {"Simulation", "Experimental"}
		else:
			targetNames = {filterTarget}

		selectionIndex = None

		# search newest selections first
		for i in range(len(self.fft_selections) - 1, -1, -1):
			targets = self.fft_selections[i].get("targets", {"Simulation"})

			if len(targets & targetNames) > 0:
				selectionIndex = i
				break

		if selectionIndex is None:
			return

		selection = self.fft_selections[selectionIndex]
		targets = selection.get("targets", {"Simulation"})

		if filterTarget == "Both":
			# remove the most recent selection from both datasets
			self.fft_selections.pop(selectionIndex)

		else:
			# remove only the currently selected dataset from this ROI
			targets = targets - targetNames

			if len(targets) == 0:
				self.fft_selections.pop(selectionIndex)

			else:
				selection["targets"] = targets

		# update the active selection and dimension fields
		if len(self.fft_selections) == 0:
			self.fft_active_selection = None
			self.fft_width_input.clear()
			self.fft_height_input.clear()
			self.fft_angle_input.clear()

		else:
			self.fft_active_selection = len(self.fft_selections) - 1

			selection = self.fft_selections[self.fft_active_selection]

			self.fft_width_input.setText(f"{selection['width']:.4f}")
			self.fft_height_input.setText(f"{selection['height']:.4f}")
			self.fft_angle_input.setText(f"{selection['angle']:.2f}")

		# redraw the remaining selections
		self.drawFFTSelections()
		self.drawExperimentalFFTSelections()

		# rebuild the FFT mask
		self.buildFFTMask()

		# update the displayed filtered image IF needed
		if self.fft_filter_display != "Original":
			self.updateFFTFilteredImage()

		if len(self.fft_selections) == 0:
			self.fft_original_btn.setChecked(True)

	def clearFFTSelections(self):
		filterTarget = getattr(self, "filter_target", "Simulation")

		if filterTarget == "Both":
			self.fft_selections = []

		else:
			targetName = filterTarget
			remainingSelections = []

			for selection in self.fft_selections:
				targets = selection.get("targets", {"Simulation"})

				if targetName in targets:
					targets = targets - {targetName}

				if len(targets) > 0:
					selection["targets"] = targets
					remainingSelections.append(selection)

			self.fft_selections = remainingSelections

		self.fft_active_selection = None
		self.fft_width_input.clear()
		self.fft_height_input.clear()
		self.fft_angle_input.clear()

		self.drawFFTSelections()
		self.drawExperimentalFFTSelections()
		self.buildFFTMask()

		if self.fft_filter_display != "Original":
			self.updateFFTFilteredImage()

		if len(self.fft_selections) == 0:
			self.fft_original_btn.setChecked(True)


	def updateSigma(self):
		if self.filter_btn.isChecked():
			try: 	# I used eval() instead of float() in case an input is a mathematical expression like '3.2-1.9'
				# https://stackoverflow.com/questions/9383740/what-does-pythons-eval-do
				if self.sigma_input.text() == '':
					self.sigma = 0
				else:
					self.sigma = eval(self.sigma_input.text()) #float(self.a_input.text())
					self.sigma_input.setPlaceholderText(str(self.sigma))

				if self.sigma < 0:
					raise ValueError

				# convert the simulation-pixel sigma into a physical width
				self.sigma_real = self.sigma*self.L/(self.pix-1)
				self.sigma_real_label.setText("\u03C3\u1D63: %.2f nm" % self.sigma_real)

				if self.sigma_real == 0:
					self.sigma_k_label.setText("\u03C3\u2096: \u221e nm\u207B\u00B9")

				else:
					sigma_k = 1/self.sigma_real
					self.sigma_k_label.setText("\u03C3\u2096: %.2f nm\u207B\u00B9" % sigma_k)

				# determine which dataset(s) should receive the filter
				filterTarget = getattr(
					self,
					"filter_target",
					"Simulation"
				)

				applySimulation = filterTarget in (
					"Simulation",
					"Both"
				)

				applyExperimental = (
					filterTarget in (
						"Experimental",
						"Both"
					)
					and self.experimental_data is not None
				)

				# keep the original simulation filtering behavior
				self.filter_bool = (
					applySimulation
					and self.sigma > 0
				)

				# apply the same physical Gaussian width to the experimental image
				self.experimental_lowpass_enabled = (
					applyExperimental
					and self.sigma_real > 0
				)

				if self.experimental_lowpass_enabled:
					self.experimental_lowpass_sigma_nm = self.sigma_real

				else:
					self.experimental_lowpass_sigma_nm = 0.0

				# redraw the simulation, including removing an old simulation filter IF the target was changed to exp
				self.plotAtoms()

				# redraw the experimental image and line profiles if loaded
				if self.experimental_data is not None:
					self.updateExperimentalPlot()
					self.refreshExperimentalLineProfileData()

				self.harry_counter += 1
				self.updateHarryCounter()

			except:
				# try/except to handle errors in case the input is a string, so it doesnt just crash, instead it pops up an error window
				# https://www.w3schools.com/python/python_try_except.asp
				# Pop up button syntax: https://pythonprogramminglanguage.com/pyqt5-message-box/
				self.sigma_error = QMessageBox()
				self.sigma_error.setWindowTitle("Error")
				self.sigma_error.setText("Type in a number or numerical expression.")
				self.sigma_error.setInformativeText("Your input for sigma is: " +  str(self.sigma_input.text()))
				self.sigma_error.setIcon(QMessageBox.Warning)
				self.sigma_error.setStandardButtons(QMessageBox.Retry)
				x = self.sigma_error.exec()

				# if typo in sigma input, just set self.sigma = 0 (default value) to avoid crashes when changing to bilayer/trilayer
				self.sigma = 0

				# also make sure neither comparison image is left in a partially updated filter state
				self.filter_bool = False
				self.experimental_lowpass_enabled = False
				self.experimental_lowpass_sigma_nm = 0.0

		else:
			self.filter_bool = False

			# turning the filter off also removes it from the experimental image
			self.experimental_lowpass_enabled = False
			self.experimental_lowpass_sigma_nm = 0.0

			self.plotAtoms()

			if self.experimental_data is not None:
				self.updateExperimentalPlot()
				self.refreshExperimentalLineProfileData()

			pass

	def initSpotifyButton(self):
		groupBox = QGroupBox(":)")
		# groupBox.setToolTip("Saves the real space image array as a .txt file,\na new .txt file with the input parameters\nand a .png of the displayed matplotlib figure")


		# self.saveLabel = QLabel("Input file name only (no extension)")
		# Add QPushButton to open file directory whenever you want to save
		self.spotify_btn = QPushButton(":)", self)
		self.spotify_btn.clicked.connect(self.updateSpotifyButton)
		self.spotify_btn.setAutoDefault(False) # This is so its not default on, you can press enter on other widgets and this window wont pop up
		self.spotify_btn.setIcon(QIcon("HH.png"))
		vlayout = QVBoxLayout()
		vlayout.addWidget(self.spotify_btn)
		groupBox.setLayout(vlayout)

		return groupBox

	def updateSpotifyButton(self):
		self.url = 'https://open.spotify.com/album/5r36AJ6VOJtp00oxSkBZ5h?si=RVB4b2eNR6iBZH4vQln6rQ'
		webbrowser.open(self.url)


	def updateHarryCounter(self): # Open harry spotify link after every 250 changes a user makes :)
		if self.harry_counter % 250 == 0:
			return

			# self.harry_window = QMessageBox()
			# self.harry_window.setText("Thank you for using PyAtoms! Enjoy some Harry Styles :)")
			# self.harry_window.setInformativeText("Music recommendation courtesy of asariprado@physics.ucla.edu")
			# self.harry_window.setIcon(QMessageBox.Information)
			# self.harry_window.setStandardButtons(QMessageBox.Open | QMessageBox.Cancel)
			# x = self.harry_window.exec()

			# if x == 8192: # 8192 is the code corresponding to the 'Open' button being clicked
			# 	self.url = 'https://open.spotify.com/album/5r36AJ6VOJtp00oxSkBZ5h?si=RVB4b2eNR6iBZH4vQln6rQ'
			# 	webbrowser.open(self.url)

	# TO SUPPRESS QLAYOUT WARNING IN TERMINAL. from: https://stackoverflow.com/questions/25660597/hide-critical-pyqt-warning-when-clicking-a-checkboc
	def handler(msg_type, msg_log_context, msg_string):
  	  pass

	qInstallMessageHandler(handler)


# explicit function to normalize the 2D matrix.
def mat2gray(Z_un):
    Z = (Z_un - np.min(np.min(Z_un)))/(np.max(np.max(Z_un)) - np.min(np.min(Z_un)))
    return Z




