"""Mimic-5's desktop app (PySide6).

Importing this package never imports Qt; only ``mimic5.gui.app`` and friends do. The decisions the
windows make live in :mod:`mimic5.gui.logic` so they can be tested without a display.
"""
