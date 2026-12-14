import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.colors import LinearSegmentedColormap

rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                 "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                 "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
                 "pdf.fonttype": 42, "figure.facecolor": "white", "axes.facecolor": "white"})
DB, MB, LB = "#1B4F9C", "#4F8FD0", "#A9CBEE"
DR, MR, LR = "#B3261E", "#E06358", "#F3B3AC"
BLUES = LinearSegmentedColormap.from_list("wb", ["#FFFFFF", LB, MB, DB])
REDS = LinearSegmentedColormap.from_list("wr", ["#FFFFFF", LR, MR, DR])
OUT = "figs/"
os.makedirs(OUT, exist_ok=True)

# ---- backbone bake off and head grid ----
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.7), gridspec_kw={"width_ratios": [1.35, 1]})
names = ["Both encoders, whole and crop", "DINOv3 L, whole and crop", "DINOv3 L, whole", "DINOv3 L, crop",
         "DermFM Zero, whole and crop", "DermFM Zero, whole", "DermFM Zero, crop"]
f1 = [0.9711, 0.9647, 0.9635, 0.9387, 0.9355, 0.9337, 0.9001]
se = [0.0021, 0.0023, 0.0024, 0.0030, 0.0030, 0.0031, 0.0038]
ax[0].bar(range(7), f1, yerr=se, color=[DB] + [LB] * 6, edgecolor=DB, linewidth=0.6, capsize=2, width=0.7, error_kw={"lw": 0.8})
for i, v in enumerate(f1):
    ax[0].text(i, v + 0.0065, f"{v:.4f}", ha="center", fontsize=6.3)
ax[0].set_xticks(range(7)); ax[0].set_xticklabels(names, fontsize=5.8, rotation=30, ha="right")
ax[0].set_ylim(0.88, 0.99); ax[0].set_ylabel("Validation macro F1")
ax[0].set_title("(a) Frozen linear probe, seven candidates", loc="left")
grid = np.array([[0.9695, 0.9708, 0.9698, 0.9673], [0.9807, 0.9826, 0.9765, 0.9589], [0.9812, 0.9843, 0.9796, 0.9595]])
ax[1].imshow(grid, cmap=BLUES, vmin=0.955, vmax=0.986, aspect="auto")
for i in range(3):
    for j in range(4):
        ax[1].text(j, i, f"{grid[i, j]:.4f}", ha="center", va="center", fontsize=6.6, color="white" if grid[i, j] > 0.977 else "black")
ax[1].set_xticks(range(4)); ax[1].set_xticklabels(["3e-4", "1e-3", "3e-3", "1e-2"])
ax[1].set_yticks(range(3)); ax[1].set_yticklabels(["Linear", "MLP 512", "MLP 1,024"])
ax[1].set_xlabel("Learning rate"); ax[1].set_title("(b) Nonprivate head search", loc="left")
for s in ax[1].spines.values(): s.set_visible(False)
plt.tight_layout(); plt.savefig(OUT + "fig_backbone.pdf"); plt.close()

# ---- privacy utility ----
eps = [1, 2, 3, 5, 8, 12, 16, 24, 32, 48, 64]
val = [0.8493, 0.8817, 0.8943, 0.9039, 0.9141, 0.9200, 0.9250, 0.9307, 0.9368, 0.9400, 0.9425]
fig, ax = plt.subplots(figsize=(3.45, 2.6))
ax.plot(eps, val, "o-", color=DB, ms=3.2, lw=1.3, label="Validation, distributed noise")
ax.axhline(0.9598, color=DR, ls=":", lw=1.1, label="Validation, no noise")
ax.plot([2, 3], [0.8910, 0.9077], "s", color=DR, ms=5, label="Test, distributed noise")
ax.plot([2, 3], [0.8756, 0.8927], "^", color=MB, mec=DB, ms=5.5, label="Test, local noise")
ax.axvline(3, color=LB, ls="--", lw=1.0)
ax.text(3.15, 0.846, "knee", fontsize=6.5, color=DB)
ax.set_xscale("log"); ax.set_xticks([1, 2, 3, 5, 8, 16, 32, 64]); ax.set_xticklabels(["1", "2", "3", "5", "8", "16", "32", "64"])
ax.set_xlabel(r"Privacy budget $\varepsilon$ ($\delta=10^{-5}$)"); ax.set_ylabel("Macro F1")
ax.set_ylim(0.84, 0.97); ax.legend(loc="lower right", frameon=False); ax.grid(alpha=0.25, color=LB)
plt.tight_layout(); plt.savefig(OUT + "fig_privacy.pdf"); plt.close()

# ---- per class F1 ----
cls = ["BCC", "Nevi", "Melanoma", "Nail psoriasis", "Psoriasis, LP", "SJS TEN", "SK", "Vitiligo"]
npf = [0.9861, 0.9879, 0.9947, 0.9901, 0.9618, 0.9881, 0.9619, 0.9853]
pf = [0.9596, 0.9627, 0.9670, 0.9373, 0.8180, 0.8741, 0.8398, 0.9032]
x = np.arange(8); w = 0.38
fig, ax = plt.subplots(figsize=(3.45, 2.7))
ax.bar(x - w / 2, npf, w, color=DB, label="Nonprivate H1")
ax.bar(x + w / 2, pf, w, color=DR, label=r"Private, $\varepsilon=3$")
ax.set_xticks(x); ax.set_xticklabels(cls, fontsize=6.2, rotation=40, ha="right")
ax.set_ylim(0.78, 1.01); ax.set_ylabel("Test F1"); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=2, fontsize=6.5)
ax.grid(axis="y", alpha=0.25, color=LB)
plt.tight_layout(); plt.savefig(OUT + "fig_perclass.pdf"); plt.close()

# ---- confusion matrices ----
cl = ["Basal cell carcinoma", "Melanocytic nevi", "Melanoma", "Nail psoriasis", "Psoriasis, lichen planus", "SJS TEN", "Seborrheic keratoses", "Vitiligo"]
npm = np.array([[.99,.01,0,0,0,0,0,0],[.01,.98,0,0,0,0,.01,0],[.01,0,.99,0,0,0,0,0],[0,0,0,1.0,0,0,0,0],
                [0,0,0,.01,.96,.01,.03,0],[0,0,0,0,0,.99,0,.01],[0,0,0,0,.03,0,.96,0],[0,0,0,.01,0,.01,0,.98]])
pm = np.array([[.95,.02,.02,0,0,0,.01,0],[.02,.96,.02,0,0,0,0,0],[.01,.01,.97,0,0,0,0,0],[0,0,0,.95,0,.02,0,.02],
               [0,0,0,.03,.81,.04,.09,.02],[0,0,0,.03,.02,.89,.01,.05],[0,.01,0,.01,.14,.02,.81,.01],[0,0,0,.01,.01,.06,.01,.91]])
fig, ax = plt.subplots(1, 2, figsize=(7.1, 3.6))
for a, M, cm, title in [(ax[0], npm, BLUES, "(a) Nonprivate H1"), (ax[1], pm, REDS, r"(b) Private, $\varepsilon=3$")]:
    a.imshow(M, cmap=cm, vmin=0, vmax=1)
    for i in range(8):
        for j in range(8):
            a.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=5.8, color="white" if M[i, j] > 0.55 else "black")
    a.set_xticks(range(8)); a.set_xticklabels(cl, rotation=45, ha="right", fontsize=6)
    a.set_yticks(range(8)); a.set_yticklabels(cl, fontsize=6)
    a.set_xlabel("Predicted class"); a.set_ylabel("True class"); a.set_title(title, loc="left")
    for s in a.spines.values(): s.set_visible(False)
plt.tight_layout(); plt.savefig(OUT + "fig_cm.pdf"); plt.close()

# ---- forest ----
labels = [r"Distributed vs local noise, $\varepsilon=3$", r"Distributed vs local noise, $\varepsilon=2$",
          r"No noise vs $\varepsilon=3$", r"No noise vs $\varepsilon=2$",
          "Final H1 vs baseline F", "Final H1 vs baseline V", "Final H1 vs baseline B"]
d = [0.0151, 0.0153, 0.0500, 0.0667, 0.0241, 0.0253, 0.0417]
lo = [0.0118, 0.0117, 0.0428, 0.0589, 0.0192, 0.0198, 0.0358]
hi = [0.0187, 0.0188, 0.0572, 0.0744, 0.0293, 0.0307, 0.0477]
fig, ax = plt.subplots(figsize=(3.45, 2.6))
y = np.arange(len(d))[::-1]
for yi, di, l, h, c in zip(y, d, lo, hi, [DB, DB, DR, DR, MB, MB, MB]):
    ax.plot([l, h], [yi, yi], color=c, lw=1.8); ax.plot(di, yi, "o", color=c, ms=4.2)
    ax.text(h + 0.002, yi, f"{di:.4f}", va="center", fontsize=6.3)
ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=6.3)
ax.axvline(0, color="black", lw=0.7); ax.set_xlim(-0.003, 0.095)
ax.set_xlabel("Difference in test macro F1, 95% interval"); ax.grid(axis="x", alpha=0.25, color=LB)
plt.tight_layout(); plt.savefig(OUT + "fig_forest.pdf"); plt.close()

# ---- explanation metrics ----
methods = ["Grad CAM", "Grad CAM++", "IG", "LRP 0", "Attn. rollout"]
road_np = [-0.0036, -0.0064, 0.0276, 0.0401, -0.0010]
road_p = [-0.0279, -0.0297, 0.0610, 0.0409, -0.0317]
pg_np = [0.167, 0.167, 0.167, 0.0, 0.5]
pg_p = [0.0, 0.167, 0.0, 0.167, 0.5]
agree = [0.363, 0.293, 0.743, 0.677, 1.000]
x = np.arange(5); w = 0.38
fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.5))
ax[0].bar(x - w / 2, road_np, w, color=DB, label="Nonprivate"); ax[0].bar(x + w / 2, road_p, w, color=DR, label=r"Private, $\varepsilon=3$")
ax[0].axhline(0, color="black", lw=0.7); ax[0].set_ylabel("ROAD gap"); ax[0].set_title("(a) Faithfulness", loc="left"); ax[0].legend(frameon=False, fontsize=6.3, loc="upper left")
ax[1].bar(x - w / 2, pg_np, w, color=DB); ax[1].bar(x + w / 2, pg_p, w, color=DR)
ax[1].set_ylabel("Pointing game score"); ax[1].set_title("(b) Localisation", loc="left"); ax[1].set_ylim(0, 0.62)
ax[2].bar(x, agree, 0.55, color=MB, edgecolor=DB, linewidth=0.6)
for i, v in enumerate(agree): ax[2].text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=6.5)
ax[2].set_ylabel("Mean Spearman correlation"); ax[2].set_title("(c) Agreement of the two models", loc="left"); ax[2].set_ylim(0, 1.15)
for a in ax:
    a.set_xticks(x); a.set_xticklabels(methods, fontsize=6, rotation=30, ha="right"); a.grid(axis="y", alpha=0.25, color=LB)
plt.tight_layout(); plt.savefig(OUT + "fig_xai_metrics.pdf"); plt.close()

# ---- padding share and lesion focus ----
cls8 = ["BCC", "Nevi", "Melanoma", "Nail psoriasis", "Psoriasis, LP", "SJS TEN", "SK", "Vitiligo"]
pad = np.array([[0.000, 0.885, 0.000, 0.002, 0.309, 0.000, 0.987, 0.309], [0.000, 0.882, 0.000, 0.073, 0.829, 0.126, 0.948, 0.396]]).T
foc_cls = ["BCC", "Nevi", "Melanoma", "SK"]
foc = np.array([[1.497, 0.000, 0.230, 0.000], [1.719, 0.000, 0.665, 0.255]]).T
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.8))
for a, M, rows, title, vmax, cm in [(ax[0], pad, cls8, "(a) Share of Grad CAM++ energy on padding", 1.0, BLUES), (ax[1], foc, foc_cls, "(b) Lesion focus ratio of Grad CAM++", 1.8, REDS)]:
    a.imshow(M, cmap=cm, vmin=0, vmax=vmax, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(2):
            a.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if M[i, j] > 0.55 * vmax else "black")
    a.set_yticks(range(len(rows))); a.set_yticklabels(rows); a.set_xticks([0, 1]); a.set_xticklabels(["Nonprivate", r"Private, $\varepsilon=3$"])
    a.set_title(title, loc="left")
    for s in a.spines.values(): s.set_visible(False)
plt.tight_layout(); plt.savefig(OUT + "fig_padding.pdf"); plt.close()
print("charts written")
