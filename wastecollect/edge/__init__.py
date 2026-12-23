"""Waste-image classifier: data, config, training, evaluation and reports.

All submodules import without torch; torch/torchvision are loaded lazily inside
wastecollect.edge.train so CI can check configuration, metrics and reports on CPU.
"""
from . import config, data, evaluate, report  # noqa: F401
