"""Re-check HAETAE public-key rounding and KeyGen rejection. Run: python haetae_vk_rounding_check.py (requires NumPy).

Based on ePrint 2023/624 pages 9-10, Figure 8, Table 4. Each sample is an independent candidate.
An independent uniform a_gen makes b uniform before rejection and independent of the raw short
vector, so b can be sampled directly.
The experiment only computes N(s) and the rounding distribution; it does not simulate consecutive
retries under a fixed seedA or the signing process.
The controls round down to a multiple of 2 or round to the nearest multiple of 4 (ties to even).
The random seed is fixed for reproducibility.
"""

import numpy as np


Q, N = 64513, 256
SEED = 20261225
BATCHES, BATCH_SIZE = 100, 100
PARAMETERS = [
    # level, k, ell, tau, gamma, rounding used in the paper
    (120, 2, 4, 58, 48.858, "HAETAE-1"),
    (180, 3, 6, 80, 57.707, "HAETAE-1"),
    (260, 4, 7, 128, 55.130, "full"),
]


def nearest_residue(b, d):
    """Round to a multiple of 2**d; on ties choose the one with an even quotient. Return b minus the reconstructed value."""
    step = 1 << d
    r = b % step
    up = (2 * r > step) | ((2 * r == step) & ((b // step) % 2 == 1))
    return np.where(up, r - step, r)


def residuals(b):
    yield "full", np.zeros_like(b)
    yield "HAETAE-1", nearest_residue(b, 1)
    yield "floor-1", b % 2
    yield "nearest-2", nearest_residue(b, 2)


def check_rounding():
    b = np.arange(Q)
    np.testing.assert_array_equal(nearest_residue(b, 1), np.choose(b % 4, [0, 1, 0, -1]))
    for name, r in residuals(b):
        values, counts = np.unique(r, return_counts=True)
        high, preimages = np.unique(b - r, return_counts=True)
        print(name, dict(zip(values.tolist(), counts.tolist())),
              "bits", (len(high) - 1).bit_length(),
              "E[r]", round(r.mean(), 7), "E[r^2]", round((r*r).mean(), 7),
              "preimages min/max", preimages.min(), preimages.max())
        for t in (0, 1098, Q - 1):
            a = (b - t) % Q
            assert np.all((2 * (a - (b - r) + t - r)) % (2 * Q) == 0)

    # Toy example: exhaust independent uniform a and u; fix any high part and check the effective-column distribution.
    q = 13
    a, u = np.mgrid[0:q, 0:q]
    b = (a + u) % q
    reconstructed = b - nearest_residue(b, 1)
    effective = (a - reconstructed) % q
    for value in np.unique(reconstructed):
        counts = np.bincount(effective[reconstructed == value], minlength=q)
        assert np.all(counts == counts[0])
    print("q=13, reconstructed", reconstructed[0].tolist(),
          "effective column counts", np.bincount(effective.ravel()).tolist())


def required_gamma(tail, tau, check=False):
    """Return sqrt(N(s)/n) for each candidate. tail omits the first-coordinate constant polynomial 1."""
    spectrum = np.fft.fft(tail, 2*N, axis=-1)[..., 1::2]
    energy = 1 + (abs(spectrum)**2).sum(axis=1)
    if check:
        # Cross-check all complex roots of the first sample by direct polynomial evaluation.
        roots = np.exp(-1j * np.pi * (2*np.arange(N) + 1) / N)
        direct = np.polynomial.polynomial.polyval(roots, tail[0].T)
        np.testing.assert_allclose(spectrum[0], direct, rtol=1e-9, atol=1e-9)
    m, r = divmod(N, tau)
    ordered = np.sort(energy, axis=1)[:, ::-1]
    return np.sqrt((tau * ordered[:, :m].sum(axis=1) + r * ordered[:, m]) / N)


def experiment(level, k, ell, tau, gamma, official):
    rng = np.random.default_rng(SEED)
    scores = {}
    for batch in range(BATCHES):
        raw = rng.integers(-1, 2, size=(BATCH_SIZE, ell - 1 + k, N))
        b = rng.integers(0, Q, size=(BATCH_SIZE, k, N))
        for name, r in residuals(b):
            tail = raw.copy()
            tail[:, ell-1:] -= r
            values = required_gamma(tail, tau, check=(batch == 0))
            scores.setdefault(name, []).append(values)
    print(f"HAETAE-{level}   gamma={gamma}   paper={official}")
    for name, batches in scores.items():
        v = np.concatenate(batches)
        print(f"{name:12s}  accepted={np.count_nonzero(v <= gamma):5d}/{len(v)}"
              f"  10% quantile={np.quantile(v, 0.1):7.3f}  median={np.median(v):7.3f}")


if __name__ == "__main__":
    check_rounding()
    for params in PARAMETERS:
        experiment(*params)
