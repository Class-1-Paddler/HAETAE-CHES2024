# HAETAE (CHES 2024) introduces N to estimate an upper bound on the norm of polynomial products; the idea is related to N_kappa in DDLL13.
# It is known that one cannot mathematically prove which bound is tighter; so under HAETAE-120 parameters, whose upper bound is actually tighter?

"""HAETAE paper reading example (Python 3 + NumPy).

Compares two norm upper bounds on the same batch of HAETAE-120-type candidate
vectors, and checks the public-key truncation identity.
Based on DDLL13 full version Definition 3.1, HAETAE ePrint 2023/624 Lemma 3,
Figure 8, Table 4.
For computation illustration only. Does not implement the signing algorithm,
and does not measure actual runtime cost or security strength.
"""
from itertools import combinations
import numpy as np


def shifts(s):
    """Coefficient matrix of the multiplication map c -> s*c in Z[X]/(X^n+1)."""
    n = s.shape[-1]
    i, j = np.indices((n, n))
    return (s[:, (i - j) % n] * np.where(i < j, -1, 1)).reshape(-1, n)


def bliss(gram, weight):
    # Take the top `weight` values in each row, then the top `weight` of the row sums.
    def top_sum(x):
        return np.partition(x, -weight, axis=-1)[..., -weight:].sum(axis=-1)
    return top_sum(top_sum(gram))


def spectrum(s):
    # A length-2n zero-padded FFT at odd indices gives the values at all n roots of X^n+1.
    values = np.fft.fft(s, n=2 * s.shape[-1], axis=-1)[..., 1::2]
    return np.sum(np.abs(values) ** 2, axis=-2)


def haetae(lam, weight):
    n = lam.shape[-1]
    m, r = divmod(n, weight)
    ordered = np.sort(lam, axis=-1)[..., ::-1]
    score = weight * ordered[..., :m].sum(axis=-1)
    if r:
        score += r * ordered[..., m]
    return weight * score / n


def gram_from_spectrum(lam):
    # T_ij = <s, X^|i-j| s>. Multiply the inverse FFT by the half-bin phase factor.
    n = lam.shape[-1]
    t = np.fft.ifft(lam, axis=-1) * np.exp(1j * np.pi * np.arange(n) / n)
    assert np.max(np.abs(t - np.rint(t.real))) < 1e-7
    i, j = np.indices((n, n))
    return np.rint(t.real).astype(np.int32)[..., np.abs(i - j)]


def check_small():
    # Exhaust challenges in a small ring to check both bounds and the spectral computation.
    rng = np.random.default_rng(8)
    for _ in range(12):
        s = rng.integers(-2, 3, (3, 8))
        mat = shifts(s)
        gram = mat.T @ mat
        lam = spectrum(s)
        assert np.array_equal(gram_from_spectrum(lam), gram)
        for weight in range(1, 9):
            c = np.zeros(8, dtype=np.int64)
            upper = min(bliss(gram, weight), haetae(lam, weight))
            for support in combinations(range(8), weight):
                c.fill(0)
                c[list(support)] = 1
                exact = np.sum((mat @ c) ** 2)
                assert exact <= upper + 1e-7
                assert abs(spectrum(c[None, :]) @ lam / 8 - exact) < 1e-7


def check_rounding():
    # Constant-polynomial example. Take q=17, a=2, G=4, u=e=1, b=7; after rounding it is 8.
    q, a, G, u, e = 17, 2, 4, 1, 1
    b = (a + G * u + e) % q
    b0 = (b % 2) * (1 - 2 * ((b // 2) % 2))
    full = np.array([q + 2 * (a - b), 2 * G, 2])
    cut = full + np.array([2 * b0, 0, 0])
    old = np.array([1, u, e])
    new = np.array([1, u, e - b0])
    assert (full @ old) % (2*q) == (cut @ new) % (2*q) == q
    assert (cut @ old) % (2*q) == (q + 2*b0) % (2*q)
    for sign in (-1, 1):
        y = np.array([5, -1, 2])
        c = 1
        z = y + sign*c*old
        assert (cut @ z - q*c - full @ y) % (2*q) == (2*b0*z[0]) % (2*q)
        assert (cut @ z - q*c - cut @ y) % (2*q) == (sign*2*b0*c) % (2*q)
        assert (cut @ (y + sign*c*new) - q*c - cut @ y) % (2*q) == 0


def compare():
    n, k, ell, q, weight = 256, 2, 4, 64513, 58
    samples, batch = 4096, 32
    rng = np.random.default_rng(20261222)
    data = []
    for i in range(0, samples, batch):
        s = np.zeros((batch, k + ell, n), dtype=np.int64)
        s[:, 0, 0] = 1
        s[:, 1:] = rng.integers(-1, 2, (batch, k + ell - 1, n))
        # When a_gen is independent uniform, b for a single candidate is still uniform given s_gen, e_gen.
        # Sample b directly to simulate the marginal distribution of the first candidate; no retries under a fixed seedA.
        b = rng.integers(0, q, (batch, k, n))
        b0 = (b % 2) * (1 - 2 * ((b // 2) % 2))
        original = haetae(spectrum(s), weight)
        s[:, -k:] -= b0
        lam = spectrum(s)
        gram = gram_from_spectrum(lam)
        b_sq, h_sq = bliss(gram, weight), haetae(lam, weight)
        # Re-check the first sample and all samples with a reversed comparison, using explicit matrices, full sorting, and eigendecomposition.
        for j in range(batch):
            if i + j != 0 and h_sq[j] < b_sq[j]:
                continue
            mat = shifts(s[j])
            direct = mat.T @ mat
            assert np.array_equal(direct, gram[j])
            rows = np.sort(direct, axis=1)[:, -weight:].sum(axis=1)
            assert np.sort(rows)[-weight:].sum() == b_sq[j]
            eig = np.linalg.eigvalsh(direct)[::-1]
            assert np.allclose(eig, np.sort(lam[j])[::-1], rtol=1e-10, atol=1e-8)
            assert abs((58 * eig[:4].sum() + 24 * eig[4]) * 58 / 256 - h_sq[j]) < 1e-6
            print(f'checked candidate {i+j+1}: BLISS {np.sqrt(b_sq[j]):.3f}, HAETAE {np.sqrt(h_sq[j]):.3f}')
        data.append(np.stack([b_sq, h_sq, original]))
    # Both formulas first bound ||c*s||_2^2, then take square roots to compare.
    B, H, H0 = np.sqrt(np.concatenate(data, axis=1))
    print(f'NumPy {np.__version__}, candidates = {samples}')
    print(f'median bound BLISS = {np.median(B):.3f}, HAETAE = {np.median(H):.3f}')
    print(f'relative change of medians = {np.median(H)/np.median(B)-1:.2%}')
    print(f'paired counts H < B: {np.sum(H < B)}, H > B: {np.sum(H > B)}')
    for label, bound in [('BLISS', B), ('HAETAE', H), ('HAETAE without rounding', H0)]:
        print(label, '10th percentile of norm bound:', round(np.quantile(bound, .1), 3))
    print(f'HAETAE bound <= 48.858 sqrt(58): {np.mean(H <= 48.858 * np.sqrt(weight)):.2%}')


if __name__ == '__main__':
    check_small()
    check_rounding()
    print('Small-ring and rounding checks passed.')
    compare()