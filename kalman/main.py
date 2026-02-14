import numpy as np
import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button


np.random.seed(0)
dt = 1.0
N = 200
t = np.arange(N) * dt


true_pos = np.zeros(N)
true_vel = np.zeros(N)
true_pos[0], true_vel[0] = 0.0, 1.0

acc_std = 0.2
for k in range(1, N):
    a = np.random.randn() * acc_std
    true_vel[k] = true_vel[k - 1] + a * dt
    true_pos[k] = true_pos[k - 1] + true_vel[k - 1] * dt + 0.5 * a * dt * dt

meas_std = 2.0
z = true_pos + np.random.randn(N) * meas_std


F = np.array([[1, dt], [0, 1]], dtype=float)
H = np.array([[1, 0]], dtype=float)


def run_kf(q_scale: float, r_value: float) -> tuple[np.ndarray, np.ndarray]:
    q = q_scale
    q_matrix = q * np.array(
        [[dt**4 / 4, dt**3 / 2], [dt**3 / 2, dt**2]],
        dtype=float,
    )
    r_matrix = np.array([[r_value]], dtype=float)

    x = np.array([[0.0], [0.0]])
    p = np.eye(2) * 10.0
    est_pos = np.zeros(N)
    est_std = np.zeros(N)

    i_matrix = np.eye(2)
    for k in range(N):
        x = F @ x
        p = F @ p @ F.T + q_matrix

        y = np.array([[z[k]]]) - (H @ x)
        s = H @ p @ H.T + r_matrix
        k_gain = p @ H.T @ np.linalg.inv(s)
        x = x + k_gain @ y
        p = (i_matrix - k_gain @ H) @ p

        est_pos[k] = x[0, 0]
        est_std[k] = np.sqrt(max(p[0, 0], 0.0))

    return est_pos, est_std


def calc_rmse(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - target) ** 2)))


init_q = 1.0
init_r = meas_std**2
est_pos, est_std = run_kf(init_q, init_r)

fig, ax = plt.subplots(figsize=(11, 5))
plt.subplots_adjust(bottom=0.25)

ax.plot(t, true_pos, linewidth=2, label="True position (hidden)")
ax.scatter(t, z, s=12, alpha=0.5, label="Measurement z (noisy)")
line_est, = ax.plot(t, est_pos, linewidth=2, label="KF estimate")
band = ax.fill_between(
    t,
    est_pos - 2 * est_std,
    est_pos + 2 * est_std,
    alpha=0.2,
    label="±2σ (uncertainty)",
)

rmse_text = ax.text(
    0.99,
    0.98,
    f"RMSE: {calc_rmse(est_pos, true_pos):.3f}",
    transform=ax.transAxes,
    ha="right",
    va="top",
    fontsize=11,
    bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"),
)

ax.set_title("Kalman Filter Visualization (1D position from noisy measurements)")
ax.set_xlabel("time")
ax.set_ylabel("position")
ax.legend(loc="upper left")
ax.grid(True, alpha=0.3)

ax_q = plt.axes([0.12, 0.12, 0.76, 0.03])
ax_r = plt.axes([0.12, 0.07, 0.76, 0.03])

s_q = Slider(ax_q, "Q (model noise)", 0.001, 50.0, valinit=init_q, valfmt="%.3f")
s_r = Slider(ax_r, "R (meas noise)", 0.001, 50.0, valinit=init_r, valfmt="%.3f")

ax_btn = plt.axes([0.86, 0.015, 0.1, 0.04])
btn = Button(ax_btn, "Reset")


def redraw(_=None):
    global band
    q_value = s_q.val
    r_value = s_r.val
    est_pos_new, est_std_new = run_kf(q_value, r_value)

    line_est.set_ydata(est_pos_new)

    band.remove()
    band = ax.fill_between(
        t,
        est_pos_new - 2 * est_std_new,
        est_pos_new + 2 * est_std_new,
        alpha=0.2,
    )

    rmse_text.set_text(f"RMSE: {calc_rmse(est_pos_new, true_pos):.3f}")
    fig.canvas.draw_idle()


def reset(_):
    s_q.reset()
    s_r.reset()


s_q.on_changed(redraw)
s_r.on_changed(redraw)
btn.on_clicked(reset)

plt.show()
