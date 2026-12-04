import numpy as np

from garnet.utilities.refinement import NuclearStructureRefinement


def test_wavelength_spectrum_correction():
    ref = NuclearStructureRefinement.__new__(NuclearStructureRefinement)
    ref.lamda = np.linspace(0.6, 2.5, 50)
    ref.lamda2_ref = np.mean(ref.lamda**2)

    assert np.allclose(ref.normalization_correction([0.0]), 1)

    y = ref.normalization_correction([0.125])

    # no overall scale: the log-mean over the refined peaks is zero
    assert np.isclose(np.mean(np.log(y)), 0)
    assert np.all(np.diff(y) < 0)
    assert np.isclose(y[-1] / y[0], np.exp(-0.125 * (2.5**2 - 0.6**2)))

    # the reference stays fixed when other peaks are corrected
    ref.lamda = np.array([np.sqrt(ref.lamda2_ref)])
    assert np.allclose(ref.normalization_correction([0.125]), 1)
