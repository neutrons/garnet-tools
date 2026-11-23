import numpy as np
import pytest

from mantid.kernel import MaterialBuilder

from garnet.utilities.absorption import (
    AbsorptionEllipsoid,
    attenuation_coefficient,
)


def _directions(n, seed):
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(n, 3))
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def test_attenuation_is_absorption_and_incoherent_scattering():
    mat = (
        MaterialBuilder()
        .setFormula("Tb-As-S")
        .setZParameter(4)
        .setUnitCellVolume(250.0)
        .build()
    )
    lamdas = [0.7, 1.8, 2.9]
    mu = attenuation_coefficient(mat, lamdas)

    n = mat.numberDensityEffective
    expected = [
        n * (mat.incohScatterXSection() + mat.absorbXSection(lamda))
        for lamda in lamdas
    ]
    assert mu == pytest.approx(expected)
    # absorption grows with wavelength, incoherent scattering does not
    assert np.all(np.diff(mu) > 0)
    assert mu[0] > n * mat.absorbXSection(0.7)


def test_orientation_angles_put_thickness_along_u():
    a, b, c = 3.8556, 3.8498, 16.907
    UB = np.diag([1 / a, 1 / b, 1 / c])
    # a rotated crystal, so that the angles are not trivial
    theta = np.radians(30)
    Rz = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0],
            [np.sin(theta), np.cos(theta), 0],
            [0, 0, 1],
        ]
    )
    UB = (
        Rz
        @ np.array(
            [[1, 0, 0], [0, np.cos(0.4), -np.sin(0.4)], [0, np.sin(0.4), 0.9]]
        )
        @ UB
    )

    u_vector, v_vector = [0, 0, 1], [1, 0, 0]
    angles = AbsorptionEllipsoid.orientation_angles(UB, u_vector, v_vector)

    ellipsoid = AbsorptionEllipsoid(N=10)
    coeffs = (*angles, 1.0, 2.0, 3.0)
    _, R, _ = ellipsoid.calculate_ellipsoid_surface(coeffs)

    u = UB @ u_vector
    u /= np.linalg.norm(u)
    v = UB @ v_vector
    v -= (v @ u) * u
    v /= np.linalg.norm(v)

    # the third axis is the thickness, the first the width
    assert R[:, 2] == pytest.approx(u, abs=1e-8)
    assert R[:, 0] == pytest.approx(v, abs=1e-8)


def test_sphere_weak_absorption_mean_path():
    # for weak absorption A = 1 - mu <t_in + t_out>; in a sphere of radius
    # r the mean path to the surface along any direction is 3r/4
    ellipsoid = AbsorptionEllipsoid()
    r = 0.1
    coeffs = (0, 0, 0, 4 / 3 * np.pi * r**3, 1, 1)

    ri, sf = _directions(200, 1), _directions(200, 2)
    mu = np.full(200, 1e-3)
    A, Tbar = ellipsoid.correction(coeffs, mu, ri, sf)

    assert np.mean(1 - A) / mu[0] == pytest.approx(1.5 * r, rel=0.02)
    assert np.mean(Tbar) == pytest.approx(1.5 * r, rel=0.02)


def test_correction_independent_of_chunk():
    ellipsoid = AbsorptionEllipsoid()
    coeffs = (10, 20, 30, np.pi / 6 * 0.05 * 0.2 * 0.2, 4, 4)

    ri, sf = _directions(500, 3), _directions(500, 4)
    mu = np.linspace(0.5, 20, 500)

    A, Tbar = ellipsoid.correction(coeffs, mu, ri, sf)
    A_chunk, Tbar_chunk = ellipsoid.correction(coeffs, mu, ri, sf, chunk=7)

    assert A_chunk == pytest.approx(A, rel=1e-6)
    assert Tbar_chunk == pytest.approx(Tbar, rel=1e-6)
