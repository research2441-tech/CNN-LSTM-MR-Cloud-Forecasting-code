"""Figures of the paper from the CSV files and result_. Writes fig1.png ... fig7.png."""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import config as C, data
from evaluate import replay, seeds, LEAD
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman"], "mathtext.fontset": "stix", "font.size": 9,
    "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400, "axes.linewidth": 0.7, "axes.titlelocation": "left"})
COL = {"CNN-LSTM-MR": "#B2182B", "CNN-LSTM": "#2166AC", "MR": "#E08214", "Random forest": "#4D4D4D", "Persistence": "#8C8C8C", "Gradient boosting": "#35978F", "Static": "#7B3294"}
STY = {"CNN-LSTM-MR": ("-", "o"), "CNN-LSTM": ("--", "s"), "MR": ("-.", "^"), "Random forest": (":", "D"), "Persistence": ((0, (5, 2, 1, 2)), "v"), "Gradient boosting": ((0, (1, 1)), "P")}
D = list(C.DATASETS); S = json.load(open("result_summary.json")); R = {d: np.load(f"result_{d}.npz") for d in D}
YL = {"Alibaba": "CPU (%)", "Google": "CPU (norm. \u00d7 100)", "Azure": "CPU (% of mean)"}

def fig1():
    f, ax = plt.subplots(3, 1, figsize=(6.6, 4.7), layout="constrained")
    for a, d in zip(ax, D):
        y = data.load(d).iloc[:, 0].to_numpy(); n = len(y); x = np.arange(n) * 5 / 1440
        a.plot(x, y, lw=0.5, color="#333333")
        for (p, q), c, l in zip(((.6, .7), (.7, .8), (.8, 1)), ("#D1E5F0", "#FDDBC7", "#D9D9D9"), ("Validation", "Selection", "Test")):
            a.axvspan(x[int(p * n)], x[min(int(q * n), n - 1)], color=c, lw=0, zorder=0, label=l if d == D[0] else None)
        a.set(ylabel=YL[d], title=d, xlim=(0, x[-1]))
    ax[-1].set_xlabel("Elapsed time (days)"); f.legend(loc="outside lower center", ncols=3); f.savefig("fig1.png"); plt.close(f)

def fig2():
    f, a = plt.subplots(figsize=(6.6, 2.75)); a.set(xlim=(0, 100), ylim=(0, 42)); a.axis("off")
    def box(x, y, w, h, t, c):
        a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1", fc=c, ec="#333333", lw=0.8)); a.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8)
    def arr(p, q): a.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#333333", shrinkA=0, shrinkB=0))
    box(1, 15, 13, 12, "Window $\\mathbf{Z}_t$\n$L$ lags,\n$d$ channels", "#F0F0F0")
    for x, t, w in ((20, "Conv 3,\nReLU", 9), (31.5, "Conv 3,\nReLU", 9), (43, "Max\npool 2", 8), (53.5, "LSTM\n$K$ units", 9)): box(x, 28, w, 9, t, "#D1E5F0")
    for x0, x1 in ((29.2, 31.3), (40.7, 42.8), (51.2, 53.3)): arr((x0, 32.5), (x1, 32.5))
    box(20, 5, 42.5, 9, "Ridge-penalised multiple regression\non all lags of all channels", "#FEE0B6")
    box(68, 15, 13, 12, "Fusion\n$w_h\\hat{y}^{N}+(1-w_h)\\hat{y}^{R}$" , "#FDDBC7") if False else box(67, 15, 15, 12, "Fusion with\nweight $w_h$\nper horizon", "#FDDBC7")
    box(87, 15, 12, 12, "Reserve\n$\\hat{y}_\\tau+q_\\tau$", "#D9F0D3")
    arr((14.2, 24), (19.8, 31)); arr((14.2, 18), (19.8, 11)); arr((62.7, 31), (68, 27.2)); arr((62.7, 11), (68, 14.8)); arr((82.2, 21), (86.8, 21))
    a.text(41, 39, "CNN-LSTM branch", ha="center", fontsize=8.5); a.text(41, 1.6, "Regression branch", ha="center", fontsize=8.5)
    box(80, 1.5, 19, 7, "Last $B$ known errors", "#F0F0F0"); arr((93, 8.7), (93, 14.8)); f.savefig("fig2.png", bbox_inches="tight", pad_inches=0.03); plt.close(f)

def fig3():
    f, ax = plt.subplots(3, 2, figsize=(6.6, 5.4), layout="constrained")
    for r, d in enumerate(D):
        y = R[d]["y_test"]; m = min(288, len(y))
        for c, h in enumerate((1, 12)):
            a = ax[r, c]; x = np.arange(m) * 5 / 60
            a.plot(x, y[:m, h - 1], color="#999999", lw=0.9, label="Observed")
            for k in ("CNN-LSTM", "CNN-LSTM-MR"):
                a.plot(x, seeds(R[d][f"{k}|test"]).mean(0)[:m, h - 1], color=COL[k], ls=STY[k][0], lw=1.1, label=k)
            a.set_title(f"{d}, {5*h} min ahead"); a.margins(x=0.01)
            if c == 0: a.set_ylabel(YL[d])
        ax[2, 0].set_xlabel("Hours into the test block"); ax[2, 1].set_xlabel("Hours into the test block")
    f.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3); f.savefig("fig3.png"); plt.close(f)

def fig4():
    f, ax = plt.subplots(1, 3, figsize=(6.6, 2.75), layout="constrained")
    x = np.arange(1, 13) * 5
    for a, d in zip(ax, D):
        for k in ("Persistence", "Random forest", "MR", "CNN-LSTM", "CNN-LSTM-MR"):
            z = np.array(S[d]["acc"][k]["rmse_h"]); s = S[d]["acc"][k]["rmse_h_sd"]
            a.plot(x, z, color=COL[k], ls=STY[k][0], marker=STY[k][1], ms=3, lw=1.6 if k == "CNN-LSTM-MR" else 1.0, label=k, zorder=3 if k == "CNN-LSTM-MR" else 2)
            if s: a.fill_between(x, z - np.array(s), z + np.array(s), color=COL[k], alpha=0.18, lw=0)
        a.set(title=d, xlabel="Minutes ahead", xticks=[5, 15, 30, 45, 60])
    ax[0].set_ylabel("RMSE (points)"); f.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=5, columnspacing=1.2, handlelength=2.6); f.savefig("fig4.png"); plt.close(f)

def fig5():
    f, ax = plt.subplots(1, 3, figsize=(6.6, 2.4), layout="constrained", sharey=True); x = np.arange(1, 13) * 5
    for a, d in zip(ax, D):
        W = np.array(json.load(open(f"result_{d}.json"))["W"])
        a.plot(x, W.T, color=COL["CNN-LSTM-MR"], lw=0.6, alpha=0.35); a.plot(x, W.mean(0), color=COL["CNN-LSTM-MR"], marker="o", ms=3.5, lw=1.6)
        a.axhline(0.5, color="#777777", ls=":", lw=0.8); a.set(title=d, xlabel="Minutes ahead", xticks=[5, 15, 30, 45, 60], ylim=(-0.03, 1.0))
    ax[0].set_ylabel("Weight of the network, $w_h$"); f.savefig("fig5.png"); plt.close(f)

def fig6():
    f, ax = plt.subplots(1, 3, figsize=(6.6, 2.85), layout="constrained")
    T = [t for t in S["Alibaba"]["prov"]]
    for a, d in zip(ax, D):
        P = S[d]["prov"]
        a.plot([P[t]["Static quantile"]["viol"] for t in T], [P[t]["Static quantile"]["idle"] for t in T], color=COL["Static"], marker="x", ms=4, lw=1, ls=(0, (3, 1, 1, 1)), label="Static quantile")
        for k in ("Persistence", "MR", "CNN-LSTM", "CNN-LSTM-MR"):
            a.plot([P[t][k]["viol"] for t in T], [P[t][k]["idle"] for t in T], color=COL[k], ls=STY[k][0], marker=STY[k][1], ms=3, lw=1.6 if k == "CNN-LSTM-MR" else 1, label=k)
        a.set(title=d, xlabel="Steps with shortage (%)"); a.set_ylim(bottom=0)
    ax[0].set_ylabel("Mean unused reserve (points)"); f.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=5, columnspacing=1.2, handlelength=2.6); f.savefig("fig6.png"); plt.close(f)

def fig7():
    f, ax = plt.subplots(3, 1, figsize=(6.6, 5.0), layout="constrained"); k = LEAD - 1
    for a, d in zip(ax, D):
        y, yc = R[d]["y_test"][:, k], R[d]["y_cal"][:, k]; g = R[d]["CNN-LSTM-MR|test"][0, :, k]; c = R[d]["CNN-LSTM-MR|cal"][0, :, k]
        cap = replay(y, g, yc, c, 0.95)["cap"]; raw = data.load(d).iloc[:, 0].to_numpy(); peak = raw[:int(.8 * len(raw))].max(); m = min(len(y), 432); x = np.arange(m) * 5 / 60
        a.fill_between(x, y[:m], cap[:m], where=cap[:m] >= y[:m], color="#FDDBC7", lw=0, label="Unused reserve"); a.plot(x, y[:m], color="#333333", lw=0.8, label="Observed load")
        a.plot(x, cap[:m], color=COL["CNN-LSTM-MR"], lw=1, label="Reserved capacity"); s = y[:m] > cap[:m]; a.plot(x[s], y[:m][s], "v", color="#2166AC", ms=3.5, label="Shortage")
        a.axhline(peak, color=COL["Static"], ls="--", lw=1, label="Static peak"); a.set(title=d, ylabel=YL[d]); a.margins(x=0.01)
    ax[-1].set_xlabel("Hours into the test block"); f.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=5); f.savefig("fig7.png"); plt.close(f)

if __name__ == "__main__":
    for g in (fig1, fig2, fig3, fig4, fig5, fig6, fig7): g()
