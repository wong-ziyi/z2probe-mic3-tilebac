"""Image-quality observables with a physical interpretation, and hidden probe diagnostics."""
import numpy as np


def _power_spectrum(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hann-windowed, mean-subtracted power spectrum and radial frequency in units of Nyquist."""
    x = np.asarray(image, dtype=float)
    w = np.outer(np.hanning(x.shape[0]), np.hanning(x.shape[1]))
    p = np.abs(np.fft.fft2((x - x.mean()) * w)) ** 2
    fy, fx = np.meshgrid(np.fft.fftfreq(x.shape[0]) * 2, np.fft.fftfreq(x.shape[1]) * 2, indexing="ij")
    return p, np.hypot(fy, fx)


def _band_tensor(image: np.ndarray, band: tuple[float, float]) -> tuple[np.ndarray, float]:
    """Orientation tensor of noise-subtracted power in a frequency annulus, and the image's total counts.

    ``M = sum_k (P(k) - floor) * u_k u_k^T`` over the annulus, with ``u_k`` the unit vector of k. Its trace is
    the transferred power; its eigenvalues split that power into the best- and worst-transferred directions.
    The floor is the white shot-noise level, estimated from 0.7-1.0 Nyquist where a band-limited probe
    transfers nothing.
    """
    p, r = _power_spectrum(image)
    x = np.asarray(image, float)
    fy, fx = np.meshgrid(np.fft.fftfreq(x.shape[0]) * 2, np.fft.fftfreq(x.shape[1]) * 2, indexing="ij")
    floor = float(np.mean(p[(r >= 0.7) & (r <= 1.0)]))
    m = (r >= band[0]) & (r <= band[1])
    w = p[m] - floor
    ux, uy = fx[m] / r[m], fy[m] / r[m]
    tensor = np.array([[np.sum(w * ux * ux), np.sum(w * ux * uy)],
                       [np.sum(w * ux * uy), np.sum(w * uy * uy)]])
    return tensor, max(float(x.sum()), 1.0)


def hf_power(image: np.ndarray, band: tuple[float, float] = (0.1, 0.5)) -> float:
    """log10 of the dose-normalised power transferred at 0.1-0.5 Nyquist, all directions summed.

    HAADF is an incoherent convolution of specimen and probe intensity, so this rises as the probe
    transfers more lattice frequencies. Caveat: it is fooled by astigmatic *line foci*, where a probe
    stretched along one axis still transfers lattice fringes perpendicular to it at near-focus strength
    (the image shows stripes). Hence it is reported but not the objective; see ``sharpness``.
    """
    tensor, total = _band_tensor(image, band)
    return float(np.log10(max(np.trace(tensor), 0.0) / total**2 * 1e4 + 1e-6))


def sharpness(image: np.ndarray, band: tuple[float, float] = (0.1, 0.5)) -> float:
    """Isotropic sharpness: log10 of the dose-normalised power transferred in the WORST direction.

    A round, focused probe transfers lattice frequencies equally in all directions; two-fold astigmatism
    stretches it so that, at a line focus, fringes along one direction stay sharp (stripes) while the others
    are lost. Using ``2 * lambda_min`` of the orientation tensor (which equals the trace for isotropic
    transfer and goes to 0 for 1-D stripes) rewards only probes that resolve the specimen in every
    direction. Uses only the image; dose-normalised (divided by squared total counts).

    Scope (see README): equivalently ``2*lambda_min = T - |second angular harmonic|``, i.e. transferred power
    penalised by two-fold anisotropy - exactly the signature of two-fold astigmatism. The ideal-image tensor
    is isotropic for hexagonal/square lattices and amorphous specimens. It is NOT for rectangular/oblique
    lattices (a perfect probe is penalised; whiten by a reference tensor first) or a single periodicity (blur
    perpendicular to it is invisible). Low dose biases lambda_min downward (eigenvalue of a noisy matrix).
    """
    tensor, total = _band_tensor(image, band)
    lam_min = max(float(np.linalg.eigvalsh(tensor)[0]), 0.0)
    return float(np.log10(2 * lam_min / total**2 * 1e4 + 1e-6))


def hf_fraction(image: np.ndarray) -> float:
    """Fraction of (noise-subtracted) power at 0.1-0.5 Nyquist relative to 0.02-0.5 Nyquist.

    Kept as a secondary, scale-free descriptor. It saturates near focus and can rise on a
    periodic specimen even as the probe broadens, so it is NOT used as the objective.
    """
    p, r = _power_spectrum(image)
    floor = float(np.mean(p[(r >= 0.7) & (r <= 1.0)]))
    m = (r >= 0.1) & (r <= 0.5)
    num = max(float(p[m].sum() - floor * m.sum()), 0.0)
    den = float(p[(r >= 0.02) & (r <= 0.5)].sum())
    return num / max(den, 1e-15)


def probe_rms_radius(probe_intensity: np.ndarray, pixel_nm: float) -> float:
    """RMS distance from the central probe position, including aberration tails (hidden diagnostic)."""
    p = np.asarray(probe_intensity, float)
    y, x = np.indices(p.shape)
    r2 = (y - p.shape[0] // 2) ** 2 + (x - p.shape[1] // 2) ** 2
    return float(np.sqrt((p * r2).sum() / p.sum()) * pixel_nm)


def encircled_radius(probe_intensity: np.ndarray, pixel_nm: float, fraction: float = 0.5) -> float:
    """Radius (about the probe centroid) containing ``fraction`` of the probe current (hidden diagnostic).

    Complements the RMS radius, which is dominated by weak distant tails (and diverges for an ideal Airy
    disc on an infinite grid); the 50% encircled-current radius describes the probe core.
    """
    p = np.asarray(probe_intensity, float)
    p = p / p.sum()
    y, x = np.indices(p.shape)
    cy, cx = (p * y).sum(), (p * x).sum()
    r = np.hypot(y - cy, x - cx).ravel()
    order = np.argsort(r)
    cum = np.cumsum(p.ravel()[order])
    return float(r[order][np.searchsorted(cum, fraction)] * pixel_nm)
