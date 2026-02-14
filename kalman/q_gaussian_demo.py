import os
import numpy as np
import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button


def build_q_matrix(dt: float, q_scale: float) -> np.ndarray:
    base = np.array(
        [[dt**4 / 4.0, dt**3 / 2.0], [dt**3 / 2.0, dt**2]],
        dtype=float,
    )
    return q_scale * base


def regularize_covariance(cov: np.ndarray, min_eig: float = 1e-8) -> np.ndarray:
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, min_eig)
    return eigvecs @ np.diag(eigvals) @ eigvecs.T


def gaussian_pdf_grid(cov: np.ndarray, grid_limit: float, grid_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.linspace(-grid_limit, grid_limit, grid_size)
    y = np.linspace(-grid_limit, grid_limit, grid_size)
    xx, yy = np.meshgrid(x, y)
    points = np.stack([xx, yy], axis=-1)

    cov_reg = regularize_covariance(cov)
    inv_cov = np.linalg.inv(cov_reg)
    det_cov = np.linalg.det(cov_reg)
    norm = 1.0 / (2.0 * np.pi * np.sqrt(det_cov))

    quad = np.einsum("...i,ij,...j->...", points, inv_cov, points)
    zz = norm * np.exp(-0.5 * quad)
    return xx, yy, zz


def sigma_ellipse(cov: np.ndarray, sigma: float = 2.0, n_points: int = 300) -> tuple[np.ndarray, np.ndarray]:
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 1e-12)

    theta = np.linspace(0.0, 2.0 * np.pi, n_points)
    circle = np.stack([np.cos(theta), np.sin(theta)], axis=0)
    axes = np.diag(sigma * np.sqrt(eigvals))
    ellipse = eigvecs @ axes @ circle
    return ellipse[0], ellipse[1]


def configure_latex_rendering() -> None:
    miktex_bin = r"C:\Users\lanhu\AppData\Local\Programs\MiKTeX\miktex\bin\x64"
    if os.path.isdir(miktex_bin) and miktex_bin not in os.environ.get("PATH", ""):
        os.environ["PATH"] = f"{os.environ.get('PATH', '')};{miktex_bin}"

    plt.rcParams["text.usetex"] = True
    plt.rcParams["text.latex.preamble"] = r"\usepackage{amsmath}"


def build_formula_text(dt: float, q_scale: float, q_matrix: np.ndarray) -> str:
    return (
        r"$\mathrm{Model:}$"
        + "\n"
        + r"$x_k = F x_{k-1} + w_k$"
        + "\n"
        + r"$w_k \sim \mathcal{N}(0, Q)$"
        + "\n"
        + r"$p(w)=\frac{1}{\sqrt{(2\pi)^n|Q|}}\exp\!\left(-\frac{1}{2}w^\top Q^{-1}w\right)$"
        + "\n"
        + "$F=\\begin{bmatrix}1&dt\\\\0&1\\end{bmatrix}$"
        + "\n"
        + "$Q=q\\begin{bmatrix}dt^4/4&dt^3/2\\\\dt^3/2&dt^2\\end{bmatrix}$"
        + "\n\n"
        + f"$dt={dt:.3f}$\n"
        + f"$q={q_scale:.3f}$\n"
        + "$Q=\\begin{bmatrix}"
        + f"{q_matrix[0, 0]:.4f}&{q_matrix[0, 1]:.4f}\\\\"
        + f"{q_matrix[1, 0]:.4f}&{q_matrix[1, 1]:.4f}"
        + "\\end{bmatrix}$"
    )


def setup_plot(dt0: float, q0: float) -> tuple[plt.Figure, plt.Axes, Slider, Slider, Button]:
    fig, ax = plt.subplots(figsize=(9, 7))
    plt.subplots_adjust(bottom=0.22, right=0.74)

    q_matrix = build_q_matrix(dt0, q0)
    xx, yy, zz = gaussian_pdf_grid(q_matrix, grid_limit=8.0, grid_size=181)
    levels = np.linspace(zz.max() * 0.05, zz.max(), 10)
    ax.contourf(xx, yy, zz, levels=levels, cmap="viridis")

    ex, ey = sigma_ellipse(q_matrix, sigma=2.0)
    ax.plot(ex, ey, color="white", linewidth=2.0, label=r"$2\sigma$ ellipse")

    ax.set_title(r"Process Noise Distribution: $w_k \sim \mathcal{N}(0, Q)$")
    ax.set_xlabel("position noise component")
    ax.set_ylabel("velocity noise component")
    ax.set_aspect("equal", "box")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper right")

    txt = build_formula_text(dt0, q0, q_matrix)
    ax.text(
        1.02,
        0.95,
        txt,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=10,
        bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"),
    )

    ax_q = plt.axes([0.12, 0.11, 0.76, 0.03])
    ax_dt = plt.axes([0.12, 0.06, 0.76, 0.03])
    s_q = Slider(ax_q, "Q scale (q)", 0.001, 50.0, valinit=q0, valfmt="%.3f")
    s_dt = Slider(ax_dt, "dt", 0.1, 3.0, valinit=dt0, valfmt="%.2f")

    ax_btn = plt.axes([0.86, 0.012, 0.1, 0.04])
    btn = Button(ax_btn, "Reset")
    return fig, ax, s_q, s_dt, btn


def main() -> None:
    configure_latex_rendering()
    init_dt = 1.0
    init_q = 1.0
    fig, ax, s_q, s_dt, btn = setup_plot(init_dt, init_q)

    def redraw(_=None) -> None:
        q_val = s_q.val
        dt_val = s_dt.val
        q_matrix = build_q_matrix(dt_val, q_val)
        xx, yy, zz = gaussian_pdf_grid(q_matrix, grid_limit=8.0, grid_size=181)
        levels = np.linspace(zz.max() * 0.05, zz.max(), 10)

        ax.clear()
        ax.contourf(xx, yy, zz, levels=levels, cmap="viridis")
        ex, ey = sigma_ellipse(q_matrix, sigma=2.0)
        ax.plot(ex, ey, color="white", linewidth=2.0, label=r"$2\sigma$ ellipse")
        ax.set_title(r"Process Noise Distribution: $w_k \sim \mathcal{N}(0, Q)$")
        ax.set_xlabel("position noise component")
        ax.set_ylabel("velocity noise component")
        ax.set_aspect("equal", "box")
        ax.grid(alpha=0.2)
        ax.legend(loc="upper right")

        txt = build_formula_text(dt_val, q_val, q_matrix)
        ax.text(
            1.02,
            0.95,
            txt,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=10,
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"),
        )
        fig.canvas.draw_idle()

    def reset(_):
        s_q.reset()
        s_dt.reset()

    s_q.on_changed(redraw)
    s_dt.on_changed(redraw)
    btn.on_clicked(reset)
    plt.show()


if __name__ == "__main__":
    main()
