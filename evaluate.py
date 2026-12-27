"""Accuracy, significance and provisioning replay from result_*.npz -> result_summary.json"""
import json, os
import numpy as np
from scipy import stats
import config as C, data

MODELS = ["Persistence", "Seasonal naive", "Random forest", "Gradient boosting",
          "MR", "CNN", "LSTM", "CNN-LSTM", "CNN-LSTM-MR"]
ABLATION = ["CNN (no refit)", "LSTM (no refit)", "CNN-LSTM (no refit)", "Equal weights", "Free stacking", "Recent-block regression"]
TAUS = (0.80, 0.85, 0.90, 0.95, 0.975, 0.99)
LEAD = 3                 # capacity is requested 15 min ahead
MEMORY = 288             # number of latest realised errors that set the margin

def seeds(a): return a if a.ndim == 3 else a[None]

def dm(l1, l2, h):
    """Diebold-Mariano with the Harvey-Leybourne-Newbold correction; l1, l2 are loss series."""
    d = l1 - l2; n = len(d); m = d.mean(); g = [np.mean((d[k:] - m) * (d[:n - k] - m)) for k in range(h)]
    v = (g[0] + 2 * sum(g[1:])) / n
    if v <= 0: v = g[0] / n
    s = m / np.sqrt(v) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(s), float(2 * stats.t.sf(abs(s), n - 1))

def holm(p):
    o = np.argsort(p); q = np.empty(len(p)); r = 0
    for i, j in enumerate(o): r = max(r, (len(p) - i) * p[j]); q[j] = min(1, r)
    return q.tolist()

def replay(y, f, ycal, fcal, tau, lead=LEAD):
    """Reserve f + margin for each target step. The margin is the tau-quantile of the last
    MEMORY errors already observed when the request is sent, i.e. targets up to t-lead."""
    e = np.concatenate([ycal - fcal, y - f]); off = len(ycal); cap = np.empty(len(y))
    for i in range(len(y)):
        end = max(off + i - lead + 1, 1); cap[i] = f[i] + np.quantile(e[max(0, end - MEMORY):end], tau)
    return score(y, cap, tau) | {"cap": cap}

def score(y, cap, tau):
    gap = cap - y; short = gap < 0
    return dict(viol=float(100 * short.mean()), idle=float(np.maximum(gap, 0).mean()),
                short=float(np.maximum(-gap, 0).mean()), reserve=float(cap.mean()),
                cost=float(np.mean(np.where(short, -tau * gap, (1 - tau) * gap))))

def main():
    S = {}
    for name in C.DATASETS:
        if not os.path.exists(f"result_{name}.npz"): continue
        R = np.load(f"result_{name}.npz"); y, yc = R["y_test"], R["y_cal"]; raw = data.load(name).to_numpy()[:, 0]
        n0 = int(C.SPLIT[2] * len(raw)); D = S[name] = {"acc": {}, "dm": {}, "prov": {}}
        scale = np.mean(np.abs(np.diff(raw[:int(C.SPLIT[0] * len(raw))]))); D["mase_scale"] = float(scale)
        var = [np.sum((y[:, h] - y[:, h].mean()) ** 2) for h in range(C.HORIZON)]
        sqloss = {}
        for m in MODELS + ABLATION:
            P = seeds(R[f"{m}|test"]); E = P - y[None]; sq = E ** 2; ab = np.abs(E)
            rm = np.sqrt(sq.mean(1)); ma = ab.mean(1); r2 = 1 - sq.sum(1) / np.array(var)
            D["acc"][m] = dict(rmse_h=rm.mean(0).tolist(), rmse_h_sd=rm.std(0, ddof=1).tolist() if len(P) > 1 else None,
                mae_h=ma.mean(0).tolist(), r2_h=r2.mean(0).tolist(),
                rmse=float(rm.mean()), rmse_sd=float(rm.mean(1).std(ddof=1)) if len(P) > 1 else None,
                mae=float(ma.mean()), mae_sd=float(ma.mean(1).std(ddof=1)) if len(P) > 1 else None,
                mase=float(ma.mean() / scale), r2=float(r2.mean()), rmse_seeds=rm.mean(1).tolist())
            sqloss[m] = sq.mean(0)
        for h in C.REPORT_H:
            o = [m for m in MODELS if m != "CNN-LSTM-MR"]
            t = [dm(sqloss["CNN-LSTM-MR"][:, h - 1], sqloss[m][:, h - 1], h) for m in o]
            q = holm([p for _, p in t]); D["dm"][str(h)] = {m: dict(stat=a, p=p, p_holm=b) for m, (a, p), b in zip(o, t, q)}
        k = LEAD - 1
        for tau in TAUS:
            T = D["prov"][str(tau)] = {}
            T["Static peak"] = score(y[:, k], np.full(len(y), raw[:n0].max()), tau)
            T["Static quantile"] = score(y[:, k], np.full(len(y), np.quantile(raw[:n0], tau)), tau)
            for m in MODELS:
                a, b = seeds(R[f"{m}|test"])[:, :, k], seeds(R[f"{m}|cal"])[:, :, k]
                r = [replay(y[:, k], f, yc[:, k], c, tau) for f, c in zip(a, b)]
                T[m] = {q: float(np.mean([x[q] for x in r])) for q in ("viol", "idle", "short", "reserve", "cost")}
                if len(r) > 1: T[m]["cost_sd"] = float(np.std([x["cost"] for x in r], ddof=1))
        # seed-paired comparison of the fused model with its two parts
        F = np.array(D["acc"]["CNN-LSTM-MR"]["rmse_seeds"])
        D["seeds_better"] = {m: int((F < np.array(D["acc"][m]["rmse_seeds"])).sum()) for m in ("CNN-LSTM", "MR")}
        D["selection"] = {k: float(np.mean(v)) for k, v in json.load(open(f"result_{name}.json"))["selection"].items()}
    json.dump(S, open("result_summary.json", "w"), indent=1)
    for d in S:
        print(d); [print("  %-18s RMSE %.3f MAE %.3f MASE %.3f R2 %.3f | " % (m, a["rmse"], a["mae"], a["mase"], a["r2"]), [round(a["rmse_h"][h - 1], 3) for h in C.REPORT_H]) for m, a in S[d]["acc"].items()]
        [print("   prov95 %-18s" % m, {q: round(v, 3) for q, v in x.items()}) for m, x in S[d]["prov"]["0.95"].items()]
        print("   DM h=1", {m: (round(v["stat"], 2), round(v["p_holm"], 4)) for m, v in S[d]["dm"]["1"].items()}); print("   DM h=12", {m: (round(v["stat"], 2), round(v["p_holm"], 4)) for m, v in S[d]["dm"]["12"].items()})

if __name__ == "__main__": main()
