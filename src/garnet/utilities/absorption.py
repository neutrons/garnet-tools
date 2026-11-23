import numpy as np

from scipy.spatial.transform import Rotation


def attenuation_coefficient(material, lamdas):
    """
    Linear attenuation coefficient of each wavelength, from true absorption
    and incoherent scattering. Coherent scattering is left out: its Bragg
    part is extinction, modeled separately.

    Parameters
    ----------
    material : Material
        Mantid material of the sample.
    lamdas : array-like
        Wavelengths, in Angstroms.

    Returns
    -------
    mu : ndarray
        Attenuation coefficient of each wavelength, in 1/cm (number density
        in 1/A^3 times cross section in barn).

    """

    n = material.numberDensityEffective
    sigma_inc = material.incohScatterXSection()
    sigma_abs = np.array(
        [material.absorbXSection(lamda) for lamda in np.atleast_1d(lamdas)]
    )

    return n * (sigma_inc + sigma_abs)


class AbsorptionEllipsoid:
    """
    Analytical absorption correction for an ellipsoidal sample shape.

    Evaluates the absorption factor and absorption-weighted path
    length (Tbar) for every peak at once via a fixed, pre-sampled
    Monte Carlo point cloud inside a unit ellipsoid, transformed
    analytically per orientation .
    """

    def __init__(self, N=1000, seed=42, beta=3):
        self.prepare_absorption_table(N=N, seed=seed, beta=beta)

    def prepare_absorption_table(self, N=1000, seed=42, beta=3):
        rng = np.random.default_rng(seed)

        v = rng.normal(size=(N, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)

        u = rng.random(N).astype(np.float32)
        r = u ** (1.0 / beta)
        p = v * r[:, None]

        w = (3.0 / beta) * (r ** (3.0 - beta))

        self.sample_points = p.astype(np.float32)
        self.sample_weights = w.astype(np.float32)
        self.N_mc = N

    @staticmethod
    def orientation_angles(UB, u_vector, v_vector):
        """
        Euler angles of an ellipsoid whose thickness is along the reciprocal
        lattice vector `u_vector` and whose width is along `v_vector`, made
        orthogonal to it, in the sample frame.

        Parameters
        ----------
        UB : ndarray
            UB matrix.
        u_vector, v_vector : array-like
            Thickness and width directions, as reciprocal lattice vectors.

        Returns
        -------
        alpha, beta, gamma : float
            Angles in degrees about x, y and z, the intrinsic "ZYX" rotation
            of `calculate_ellipsoid_surface`.

        """

        u = np.dot(UB, u_vector)
        v = np.dot(UB, v_vector)

        u = u / np.linalg.norm(u)

        w = np.cross(u, v)
        w = w / np.linalg.norm(w)

        v = np.cross(w, u)

        # columns are the width, height and thickness axes
        T = np.column_stack([v, w, u])

        gamma, beta, alpha = Rotation.from_matrix(T).as_euler(
            "ZYX", degrees=True
        )

        return alpha, beta, gamma

    def ellipsoid_parameters(self, coeffs):
        alpha, beta, gamma, vol, ratio_b, ratio_c = coeffs

        a = np.cbrt(6 * vol / (np.pi * ratio_b * ratio_c))

        thickness = a
        width = a * ratio_b
        height = a * ratio_c

        return alpha, beta, gamma, thickness, width, height

    def calculate_ellipsoid_surface(self, coeffs):
        params = self.ellipsoid_parameters(coeffs)
        alpha, beta, gamma, thickness, width, height = params

        R = Rotation.from_euler(
            "ZYX", [gamma, beta, alpha], degrees=True
        ).as_matrix()

        D = np.diag([1 / width**2, 1 / height**2, 1 / thickness**2]) * 4

        return D, R, R @ D @ R.T

    def _exit_lengths_for_directions(self, Q, yQ, cquad, dirs):
        a = np.einsum("mi,ij,mj->m", dirs, Q, dirs)

        b = 2 * (yQ @ dirs.T)

        disc = b * b - 4 * (cquad[:, None] * a[None, :])
        disc = np.maximum(disc, 0.0)

        eps = 1e-12
        a_safe = np.where(np.abs(a) < eps, np.sign(a) * eps + eps, a)

        t = (-b + np.sqrt(disc)) / (2 * a_safe[None, :])
        t = np.maximum(t, 0.0)
        return t

    def _absorption_factors(self, mu, Q, yQ, cquad, n_in_rev, n_out_rev):
        P = n_in_rev.shape[0]

        dirs = np.vstack([n_in_rev, n_out_rev])
        t = self._exit_lengths_for_directions(Q, yQ, cquad, dirs)

        t_total = t[:, :P] + t[:, P:]

        w = np.exp(-t_total * mu[None, :])
        ws = self.sample_weights[:, None]

        ws_sum = np.sum(ws, axis=0)
        A = np.sum(ws * w, axis=0) / ws_sum

        denom = np.sum(ws * w, axis=0)
        Tbar = np.sum(ws * w * t_total, axis=0) / np.clip(denom, 1e-30, None)

        return A, Tbar

    def correction(self, coeffs, mu, ri_hat, sf_hat, chunk=2000):
        """
        Absorption factor and Tbar for every peak, given the ellipsoid.

        Parameters
        ----------
        coeffs : array-like
            Euler angles, volume and width and height to thickness ratios.
        mu : array-like
            Attenuation coefficient of each peak, in 1/cm.
        ri_hat, sf_hat : array-like
            Directions to the source and to the detector of each peak, in
            the sample frame.
        chunk : int, optional
            Peaks evaluated at once, which bounds the memory used. The
            default is 2000.

        Returns
        -------
        T : ndarray
            Absorption factor per peak, clipped away from zero.
        Tbar : ndarray
            Absorption-weighted path length per peak.
        """
        D, R, Q = self.calculate_ellipsoid_surface(coeffs)

        S = (R @ np.diag(1 / np.sqrt(np.diag(D)))).astype(np.float32)
        y = self.sample_points @ S.T
        yQ = y @ Q
        cquad = np.einsum("ij,ij->i", yQ, y) - 1.0

        mu = np.asarray(mu, dtype=np.float32)
        ri_hat = np.asarray(ri_hat, dtype=np.float32)
        sf_hat = np.asarray(sf_hat, dtype=np.float32)

        A = np.empty(len(mu))
        Tbar = np.empty(len(mu))
        for i in range(0, len(mu), chunk):
            j = slice(i, i + chunk)
            A[j], Tbar[j] = self._absorption_factors(
                mu[j], Q, yQ, cquad, ri_hat[j], sf_hat[j]
            )

        T = np.clip(A, 1e-8, None)
        return T, Tbar
