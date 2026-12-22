# HAETAE(CHES2018)中给出了N以估计多项式乘积的范数上界，其思想与DDLL13中N_kappa有相通之处。
# 已知从数学上无法证明哪个的界更紧致，那么在HAETAE-120参数下到底谁的上界更紧致？

"""HAETAE 论文读书算例（Python 3 + NumPy）。

同一批 HAETAE-120 型候选向量上比较两种范数上界，并核对公钥截断等式。
依据 DDLL13 长版定义 3.1，HAETAE ePrint 2023/624 引理 3、图 8、表 4。
仅作计算示例。未实现签名算法，未测实际运行开销或安全强度。
"""
from itertools import combinations
import numpy as np


def shifts(s):
    """乘法映射 c -> s*c 在 Z[X]/(X^n+1) 中的系数矩阵。"""
    n = s.shape[-1]
    i, j = np.indices((n, n))
    return (s[:, (i - j) % n] * np.where(i < j, -1, 1)).reshape(-1, n)


def bliss(gram, weight):
    # 每行单独取 weight 个最大值，再从行和中取 weight 个最大值。
    def top_sum(x):
        return np.partition(x, -weight, axis=-1)[..., -weight:].sum(axis=-1)
    return top_sum(top_sum(gram))


def spectrum(s):
    # 长度 2n 的零填充 FFT 在奇数下标给出 X^n+1 的全部 n 个根处的值。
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
    # T_ij = <s, X^|i-j| s>。对逆 FFT 乘回半个频点的相位。
    n = lam.shape[-1]
    t = np.fft.ifft(lam, axis=-1) * np.exp(1j * np.pi * np.arange(n) / n)
    assert np.max(np.abs(t - np.rint(t.real))) < 1e-7
    i, j = np.indices((n, n))
    return np.rint(t.real).astype(np.int32)[..., np.abs(i - j)]


def check_small():
    # 在小环中穷举挑战，核对两个上界和频域计算。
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
    # 常数多项式算例。取 q=17，a=2，G=4，u=e=1，b=7，舍入后为 8。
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
        # a_gen 独立均匀时，单个候选的 b 在给定 s_gen、e_gen 后仍均匀。
        # 直接抽 b 来模拟首次候选的边缘分布，不模拟固定 seedA 下的重试。
        b = rng.integers(0, q, (batch, k, n))
        b0 = (b % 2) * (1 - 2 * ((b // 2) % 2))
        original = haetae(spectrum(s), weight)
        s[:, -k:] -= b0
        lam = spectrum(s)
        gram = gram_from_spectrum(lam)
        b_sq, h_sq = bliss(gram, weight), haetae(lam, weight)
        # 复核首个样本和所有反向比较的样本，用显式矩阵、完整排序和特征值分解。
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
    # 两种公式均先求 ||c*s||_2^2 上界，再开平方比较。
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
