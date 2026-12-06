from __future__ import annotations

import numpy as np

from climatesim.plots import zonal_spectrum


def test_zonal_spectrum_peaks_at_the_sine_wavenumber():
    width = 8
    longitude = np.arange(width)
    wave = np.sin(2 * np.pi * 2 * longitude / width)
    field = np.broadcast_to(wave, (3, width))
    latitude = np.array([-30.0, 0.0, 30.0])
    wavenumber, spectrum = zonal_spectrum(field, latitude)
    assert wavenumber[np.argmax(spectrum)] == 2
    assert np.all(spectrum >= 0)
