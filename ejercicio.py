"""Laboratory 3: Hadamard ratio and sphericity test.

Roberto Ávila García and María de las Mercedes Molina Sanz
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


M = 4
N = 20
K = 50_000
PLOT_DIR = Path(__file__).resolve().parent / "figures"
TEST_NAMES = ("Sphericity test", "Hadamard ratio")


def test_statistics(x):
    """Compute both ratios for each simulated set of N observations."""
    s = x.transpose(0, 2, 1) @ x / N
    diagonal = s.diagonal(axis1=1, axis2=2)
    determinant = np.linalg.det(s)
    sphericity = determinant / diagonal.mean(axis=1)**M
    hadamard = determinant / diagonal.prod(axis=1)
    return sphericity, hadamard


def roc_curve(h0, h1):
    # Each statistic lies in [0, 1]. Include the two endpoint decisions.
    thresholds = np.unique(np.concatenate(([0.0], h0, h1, [1.0])))
    pfa = np.searchsorted(np.sort(h0), thresholds, side="right") / h0.size
    pd = np.searchsorted(np.sort(h1), thresholds, side="right") / h1.size
    return pfa, pd


def plot_roc(h0, h1, title, filename):
    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    for label, style, values_h0, values_h1 in zip(TEST_NAMES, ("-", "--"), h0, h1):
        pfa, pd = roc_curve(values_h0, values_h1)
        ax.plot(pfa, pd, style, label=label)

    ax.plot([0, 1], [0, 1], ":", color="0.6", linewidth=1)
    ax.set(title=title, xlabel=r"False alarm probability $p_{fa}$",
           ylabel=r"Detection probability $p_d$", xlim=(-0.02, 1.02),
           ylim=(-0.02, 1.02))
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right")
    fig.savefig(PLOT_DIR / filename, dpi=180)
    plt.close(fig)


def main():
    rng = np.random.default_rng(42)
    PLOT_DIR.mkdir(exist_ok=True)

    # Each run uses its own Y under H1. The rows of z @ Y.T have covariance Y @ Y.T.
    y = rng.normal(scale=np.sqrt(2), size=(K, M, M))
    z = rng.standard_normal((K, N, M))
    h1 = test_statistics(z @ y.transpose(0, 2, 1))

    # Reuse the standard normals across the H0 cases to compare the variance ranges.
    z = rng.standard_normal((K, N, M))
    h0_spherical = test_statistics(z)
    variances = rng.uniform(0.8, 1.2, size=(K, 1, M))
    h0_diagonal = test_statistics(z * np.sqrt(variances))
    variances = rng.uniform(0.25, 1.75, size=(K, 1, M))
    h0_wide = test_statistics(z * np.sqrt(variances))

    print(f"Monte Carlo runs per hypothesis: {K:,}")
    for section, label, values_h0, values_h1, threshold in (
        (2, TEST_NAMES[0], h0_spherical[0], h1[0], 0.25),
        (3, TEST_NAMES[1], h0_diagonal[1], h1[1], 0.50),
    ):
        pfa = np.mean(values_h0 <= threshold)
        pd = np.mean(values_h1 <= threshold)
        print(f"Section {section} | {label} (eta = {threshold:.2f}): "
              f"p_fa = {pfa:.5f}, p_d = {pd:.5f}")

    plot_roc(h0_spherical, h1, r"Section 2: $C_0 = I$", "roc_spherical.png")
    plot_roc(h0_diagonal, h1, r"Section 3: $\sigma_i^2 \sim U(0.8, 1.2)$",
             "roc_diagonal.png")
    plot_roc(h0_wide, h1, r"Section 3 (wider range): $\sigma_i^2 \sim U(0.25, 1.75)$",
             "roc_diagonal_wide.png")


if __name__ == "__main__":
    main()
