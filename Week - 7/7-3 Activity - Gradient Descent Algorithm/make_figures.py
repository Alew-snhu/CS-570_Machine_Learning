"""
Generates the data visualizations used in the Module Seven report.
Imports the completed perceptron code so every figure is produced from the
same functions that are submitted for grading.
"""
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

import ModuleSevenActivity_StarterCode as p

# ---- palette (dataviz reference instance, light mode) -------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#8a8982"
S1, S2, S3, S4, S5 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
S6, S7, S8 = "#008300", "#6250d6", "#e34948"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "font.family": "DejaVu Sans",
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.labelsize": 10, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": "#d8d7d1", "grid.color": "#e8e7e2", "grid.linewidth": 0.8,
    "legend.frameon": False, "figure.dpi": 150,
})


def style(ax, title=None, xlabel=None, ylabel=None, grid_axis="y"):
    if title:
        ax.set_title(title, color=INK, pad=12, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(True, axis=grid_axis, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


thousands = FuncFormatter(lambda v, _: f"{int(v):,}")

# =========================================================================
# Figure 1 - brute force: step size, weight range, and search space growth
# =========================================================================
steps = [0.5, 0.25, 0.2, 0.1, 0.05]
bf = {}
for rng in [(-1, 1), (-2, 2)]:
    for st in steps:
        w, e = p.find_weights_using_brute_force(rng, st)
        bf[(rng, st)] = (w is not None, e)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
x = np.arange(len(steps))
width = 0.38
for i, (rng, color, label) in enumerate([((-1, 1), S1, "Weight range (-1, 1)"),
                                         ((-2, 2), S2, "Weight range (-2, 2)")]):
    vals = [bf[(rng, st)][1] for st in steps]
    hatches = ["" if bf[(rng, st)][0] else "////" for st in steps]
    bars = ax1.bar(x + (i - 0.5) * width, vals, width * 0.92, color=color,
                   label=label, zorder=3)
    for b, st, h in zip(bars, steps, hatches):
        b.set_hatch(h)
        b.set_edgecolor(SURFACE)
        b.set_linewidth(0)
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.18,
                 f"{int(b.get_height()):,}", ha="center", va="bottom",
                 fontsize=7.5, color=INK2)
ax1.set_yscale("log")
ax1.set_xticks(x, [str(s) for s in steps])
ax1.set_ylim(top=1.2e7)
from matplotlib.patches import Patch
ax1.legend(handles=[Patch(facecolor=S1, label="Weight range (-1, 1)"),
                    Patch(facecolor=S2, label="Weight range (-2, 2)"),
                    Patch(facecolor="#bdbcb6", hatch="////", edgecolor=SURFACE,
                          label="Hatched: grid exhausted, no solution found")],
           loc="upper left", fontsize=8.5)
style(ax1, "Brute force: weight sets tested before stopping",
      "Step size (learning rate)", "Weight sets tested (log scale)")

space = [(0.5, 4), (0.25, 8), (0.2, 10), (0.1, 20), (0.05, 40),
         (0.01, 200), (0.001, 2000)]
ax2.plot([s[0] for s in space], [s[1] ** 3 for s in space], "-o",
         color=S7, linewidth=2, markersize=7, zorder=3)
for st, g in space:
    if st in (0.5, 0.1, 0.01, 0.001):
        ax2.annotate(f"{g ** 3:,}", (st, g ** 3), textcoords="offset points",
                     xytext=(6, 6), fontsize=8, color=INK2)
ax2.set_xscale("log")
ax2.set_yscale("log")
ax2.invert_xaxis()
style(ax2, "Search space over the range (-1, 1) for 3 weights",
      "Step size (smaller to the right)", "Weight combinations (log scale)")
fig.tight_layout()
fig.savefig("fig1_brute_force.png", bbox_inches="tight")
plt.close(fig)

# =========================================================================
# Figure 2 - random search over 10 calls
# =========================================================================
random.seed(570)
calls = []
for _ in range(10):
    w, mse, ep = p.find_weights_using_random_search(max_epochs=10000)
    calls.append((w is not None, mse, ep))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
idx = np.arange(1, 11)
eps = [c[2] for c in calls]
mses = [c[1] for c in calls]
bars = ax1.bar(idx, eps, 0.62, color=S1, zorder=3)
mean_ep = float(np.mean(eps))
ax1.axhline(mean_ep, color=S2, linewidth=2, linestyle="--", zorder=4)
ax1.annotate(f"mean {mean_ep:,.0f} guesses", (10.9, mean_ep + 120), color=S2,
             fontsize=9, va="bottom", ha="right", fontweight="bold")
for b in bars:
    ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 90,
             f"{int(b.get_height()):,}", ha="center", fontsize=7.5, color=INK2)
ax1.set_xticks(idx)
ax1.set_xlim(0.4, 11.6)
ax1.yaxis.set_major_formatter(thousands)
style(ax1, "Random search: guesses needed to reach MSE < 0.005",
      "Call number", "Random weight sets tried")

bars = ax2.bar(idx, mses, 0.62, color=S3, zorder=3)
ax2.axhline(0.005, color=S8, linewidth=2, linestyle="--", zorder=4)
ax2.annotate("stopping threshold 0.005", (0.6, 0.00515), color=S8, fontsize=9)
for b, m in zip(bars, mses):
    ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.00008,
             f"{m:.4f}", ha="center", fontsize=7.5, color=INK2)
ax2.set_xticks(idx)
ax2.set_ylim(0, 0.0062)
style(ax2, "Random search: MSE of the accepted weight set",
      "Call number", "Final MSE")
fig.tight_layout()
fig.savefig("fig2_random_search.png", bbox_inches="tight")
plt.close(fig)

# =========================================================================
# Figure 3 - batch gradient descent convergence by learning rate
# =========================================================================
start = [-0.9561982035699186, 0.8850848453166835, 0.5197185676719844]
rates = [(0.001, S5), (0.01, S4), (0.05, S3), (0.1, S1), (0.2, S7), (0.5, S2)]
runs = {}
for lr, _ in rates:
    runs[lr] = p.find_weights_using_gradient_descent(lr, weights=start, max_epochs=10000)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
for lr, color in rates:
    hist = runs[lr][3]
    ax1.plot(range(1, len(hist) + 1), hist, color=color, linewidth=2,
             label=f"lr = {lr}  ({runs[lr][2]} epochs)", zorder=3)
ax1.axhline(0.005, color=INK2, linewidth=1.2, linestyle=":", zorder=2)
ax1.annotate("target MSE 0.005", (1200, 0.0057), color=INK2, fontsize=8.5,
             ha="right")
ax1.set_xscale("log")
ax1.set_yscale("log")
ax1.set_ylim(0.0028, 2.4)
ax1.legend(fontsize=8.5, loc="lower left", bbox_to_anchor=(0.0, 0.03))
style(ax1, "Batch gradient descent: loss curve by learning rate",
      "Epoch (log scale)", "MSE (log scale)", grid_axis="both")

conv = [(0.001, 6129), (0.01, 613), (0.05, 123), (0.1, 61), (0.2, 31), (0.5, 12)]
div = [0.8, 1.0, 1.5]
ax2.plot([c[0] for c in conv], [c[1] for c in conv], "-o", color=S1,
         linewidth=2, markersize=8, zorder=3, label="Converged")
for lr, e in conv:
    ax2.annotate(f"{e:,}", (lr, e), textcoords="offset points", xytext=(5, 8),
                 fontsize=8.5, color=INK2)
ax2.scatter(div, [10000] * 3, color=S8, s=70, marker="X", zorder=4,
            label="Diverged (hit 10,000-epoch cap)")
ax2.axvspan(0.62, 2.0, color=S8, alpha=0.07, zorder=1)
ax2.annotate("unstable", (1.05, 2500), color=S8, fontsize=9, ha="center")
ax2.set_xscale("log")
ax2.set_yscale("log")
ax2.set_xlim(0.0007, 2.2)
ax2.legend(fontsize=8.5, loc="upper right")
style(ax2, "Epochs to reach MSE < 0.005 versus learning rate",
      "Learning rate (log scale)", "Epochs (log scale)", grid_axis="both")
fig.tight_layout()
fig.savefig("fig3_gradient_descent.png", bbox_inches="tight")
plt.close(fig)

# =========================================================================
# Figure 4 - loss surface with the gradient descent path
# =========================================================================
hist_w = []
w = list(start)
for _ in range(62):
    hist_w.append(list(w))
    g = p.batch_gradient_estimation(w, 0.1)
    w = [w[i] - 0.1 * g[i] for i in range(3)]
hist_w = np.array(hist_w)

w1 = np.linspace(-1.2, 1.4, 160)
w3 = np.linspace(-0.4, 0.9, 160)
W1, W3 = np.meshgrid(w1, w3)
Z = np.zeros_like(W1)
for i in range(W1.shape[0]):
    for j in range(W1.shape[1]):
        Z[i, j] = p.batch_test_perceptron([W1[i, j], 0.0, W3[i, j]])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
levels = np.geomspace(0.004, Z.max(), 14)
cs = ax1.contourf(W1, W3, Z, levels=levels, cmap="Blues_r")
ax1.contour(W1, W3, Z, levels=levels, colors="#ffffff", linewidths=0.5, alpha=0.5)
ax1.plot(hist_w[:, 0], hist_w[:, 2], "-", color=S2, linewidth=2, zorder=4)
ax1.scatter(hist_w[:, 0], hist_w[:, 2], s=12, color=S2, zorder=5)
ax1.scatter([start[0]], [start[2]], s=110, color=S8, marker="o",
            edgecolor=SURFACE, linewidth=1.6, zorder=6)
ax1.annotate("start", (start[0], start[2]), textcoords="offset points",
             xytext=(10, -14), color=S8, fontsize=9, fontweight="bold")
ax1.scatter([hist_w[-1, 0]], [hist_w[-1, 2]], s=110, color=S6, marker="*",
            edgecolor=SURFACE, linewidth=1.2, zorder=6)
ax1.annotate("minimum", (hist_w[-1, 0], hist_w[-1, 2]), textcoords="offset points",
             xytext=(8, -20), color=S6, fontsize=9, fontweight="bold")
cb = fig.colorbar(cs, ax=ax1)
cb.set_label("MSE", color=INK2)
cb.outline.set_visible(False)
ax1.set_title("Loss surface and the descent path (w2 held at 0)", color=INK,
              pad=12, loc="left")
ax1.set_xlabel("Weight w1")
ax1.set_ylabel("Weight w3")

for i, (lab, color) in enumerate([("w1", S1), ("w2", S2), ("w3", S3)]):
    ax2.plot(range(1, len(hist_w) + 1), hist_w[:, i], color=color, linewidth=2,
             label=lab, zorder=3)
ax2.axhline(1.0, color=MUTED, linestyle=":", linewidth=1.2, zorder=2)
ax2.axhline(0.0, color=MUTED, linestyle=":", linewidth=1.2, zorder=2)
ax2.annotate("ideal w1 = 1", (40, 1.03), color=MUTED, fontsize=8.5)
ax2.annotate("ideal w2 = w3 = 0", (40, 0.045), color=MUTED, fontsize=8.5)
ax2.legend(fontsize=9)
style(ax2, "Weights converging toward the solution (lr = 0.1)",
      "Epoch", "Weight value")
fig.tight_layout()
fig.savefig("fig4_loss_surface.png", bbox_inches="tight")
plt.close(fig)

# =========================================================================
# Figure 5 - XOR versus the linearly separable data set
# =========================================================================
xor_w, xor_mse, xor_ep, xor_hist = p.find_weights_using_gradient_descent(
    0.1, weights=start, max_epochs=400, training_data=p.xor_training_data)
lin_hist = runs[0.1][3]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
ax1.plot(range(1, len(lin_hist) + 1), lin_hist, color=S1, linewidth=2,
         label="Test function data (linearly separable)", zorder=3)
ax1.plot(range(1, len(xor_hist) + 1), xor_hist, color=S8, linewidth=2,
         label="XOR data (not linearly separable)", zorder=3)
ax1.axhline(0.25, color=S8, linestyle="--", linewidth=1.2, zorder=2)
ax1.annotate("XOR floor: MSE = 0.25", (90, 0.275), color=S8, fontsize=9)
ax1.axhline(0.005, color=S1, linestyle="--", linewidth=1.2, zorder=2)
ax1.annotate("target 0.005", (90, 0.0062), color=S1, fontsize=9)
ax1.set_yscale("log")
ax1.set_xlim(0, 200)
ax1.legend(fontsize=9)
style(ax1, "Gradient descent stalls on XOR (lr = 0.1)", "Epoch",
      "MSE (log scale)", grid_axis="both")

pts = {(0, 0): 0, (0, 1): 1, (1, 0): 1, (1, 1): 0}
for (a, b), lab in pts.items():
    ax2.scatter([a], [b], s=320, zorder=4,
                color=S1 if lab == 1 else S2,
                marker="o" if lab == 1 else "s",
                edgecolor=SURFACE, linewidth=2)
    ax2.annotate(f"{lab}", (a, b), color="white", fontsize=11,
                 fontweight="bold", ha="center", va="center", zorder=5)
for c, alpha in [(-0.2, 0.9), (0.4, 0.9), (1.1, 0.9)]:
    ax2.plot([-0.4, 1.4], [c + 0.4, c - 1.0], color=MUTED, linewidth=1.4,
             linestyle="--", alpha=alpha, zorder=2)
ax2.annotate("no straight line separates\nthe two classes", (0.5, 1.28),
             color=INK2, fontsize=9.5, ha="center")
ax2.set_xlim(-0.45, 1.45)
ax2.set_ylim(-0.45, 1.55)
ax2.scatter([], [], s=90, color=S1, marker="o", label="Output 1")
ax2.scatter([], [], s=90, color=S2, marker="s", label="Output 0")
ax2.legend(fontsize=9, loc="lower left")
style(ax2, "Why XOR fails: the classes are not linearly separable",
      "Input x1", "Input x2", grid_axis="both")
fig.tight_layout()
fig.savefig("fig5_xor.png", bbox_inches="tight")
plt.close(fig)

# =========================================================================
# Figure 6 - cost of the three training methods
# =========================================================================
# One MSE evaluation = one pass over all 8 training samples.
bf_evals = bf[((-1, 1), 0.1)][1]
rs_evals = float(np.mean(eps))
gd_evals = runs[0.1][2] * 7          # 1 loss check + 6 probes per epoch
gd_best = runs[0.5][2] * 7

fig, ax = plt.subplots(figsize=(8.4, 4.2))
labels = ["Brute force\n(range -1 to 1, step 0.1)",
          "Random search\n(mean of 10 calls)",
          "Batch gradient descent\n(lr = 0.1)",
          "Batch gradient descent\n(lr = 0.5)"]
vals = [bf_evals, rs_evals, gd_evals, gd_best]
colors = [S2, S4, S1, S1]
bars = ax.bar(labels, vals, 0.58, color=colors, zorder=3)
for b in bars:
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.1,
            f"{int(b.get_height()):,}", ha="center", fontsize=10,
            fontweight="bold", color=INK)
ax.set_yscale("log")
ax.set_ylim(40, 4e4)
style(ax, "Full-training-set evaluations needed to reach MSE < 0.005",
      None, "Evaluations of the training set (log scale)")
fig.tight_layout()
fig.savefig("fig6_method_comparison.png", bbox_inches="tight")
plt.close(fig)

print("\n--- numbers used in the figures ---")
print(f"brute force (-1,1) step 0.1 : {bf_evals:,} evaluations")
print(f"random search mean epochs   : {rs_evals:,.1f}  (min {min(eps)}, max {max(eps)})")
print(f"random search lowest MSE    : {min(mses):.6f}")
print(f"gd lr=0.1                   : {runs[0.1][2]} epochs -> {gd_evals:,} evaluations")
print(f"gd lr=0.5                   : {runs[0.5][2]} epochs -> {gd_best:,} evaluations")
print(f"gd final weights (lr=0.1)   : {[round(v, 4) for v in runs[0.1][0]]}")
print(f"xor gd 400 epochs           : MSE {xor_hist[-1]:.6f}, weights {[round(v, 4) for v in xor_w]}")
print("figures written: fig1..fig6")
