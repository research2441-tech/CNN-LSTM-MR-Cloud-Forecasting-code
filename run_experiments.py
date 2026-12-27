"""Trains every model and stores forecasts in result_<dataset>.npz.
Usage: python run_experiments.py Alibaba [Google Azure]

Blocks (fractions of the series): fit 0-0.6 | validation 0.6-0.7 | selection 0.7-0.8 | test 0.8-1.
Hyper-parameters come from the validation block, the fusion rule from the selection block.
Final models are refitted on 0-0.8 and applied once to the test block."""
import sys, json, time, os
import numpy as np
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
import config as C, data
from models import (fit, flat, MultipleRegression, convex_weight, free_stack, apply_free,
                    block_refine_fit, block_refine_apply)

def rmse(a, b): return float(np.sqrt(np.mean((a - b) ** 2)))

def run(name):
    t0 = time.time(); log = {}; out = {}
    raw, mu, sd, q = data.cuts(name)
    sY = lambda Y: (Y - mu[0]) / sd[0]; inv = lambda Z: Z * sd[0] + mu[0]
    B = lambda a, b, w: data.block(raw, mu, sd, q[a], q[b], w)
    say = lambda *a: print(name, *a, round(time.time() - t0), flush=True)

    # 1. window length and width of the networks (validation block, two extra seeds)
    gf = f"result_{name}_grid.json"
    if os.path.exists(gf): grid = json.load(open(gf))
    else:
        grid = {}
        for w in C.WINDOWS:
            tr, va = B(0.0, 0.60, w), B(0.60, 0.70, w)
            for u in C.UNITS:
                grid[f"{w},{u}"] = float(np.mean([rmse(inv(fit("CNN-LSTM", s, u, tr.X, sY(tr.Y), va.X, sY(va.Y))[0]
                                        .predict(va.X, verbose=0)), va.Y) for s in (100, 101)]))
        json.dump(grid, open(gf, "w"))
    w, u = map(int, min(grid, key=grid.get).split(",")); log.update(grid=grid, window=w, units=u); say("grid", w, u)
    tr, va, se, te = B(0.0, .6, w), B(.6, .7, w), B(.7, .8, w), B(.8, 1.0, w)
    p70, p80 = B(0.0, .7, w), B(0.0, .8, w)
    out.update(y_test=te.Y, y_cal=se.Y, t_test=te.origin, t_cal=se.origin)

    # 2. reference and classical models
    H = np.arange(C.HORIZON)
    for key, b in (("test", te), ("cal", se)):
        out[f"Persistence|{key}"] = np.repeat(raw[b.origin - 1, 0][:, None], C.HORIZON, 1)
        out[f"Seasonal naive|{key}"] = raw[(b.origin - 288)[:, None] + H, 0]
    sc = [rmse(MultipleRegression(a).fit(tr.X, tr.Y).predict(va.X), va.Y) for a in C.RIDGE_ALPHAS]
    alpha = C.RIDGE_ALPHAS[int(np.argmin(sc))]; log["MR"] = dict(val=sc, alpha=alpha)
    MR = lambda b: MultipleRegression(alpha).fit(b.X, b.Y)
    out["MR|cal"], out["MR|test"] = MR(p70).predict(se.X), MR(p80).predict(te.X)
    cand = {"Random forest": [(l, RandomForestRegressor(300, min_samples_leaf=l, max_features=0.33, n_jobs=2, random_state=0)) for l in (2, 5, 10)],
            "Gradient boosting": [(n, MultiOutputRegressor(HistGradientBoostingRegressor(learning_rate=0.05, max_iter=n,
                                   max_leaf_nodes=15, l2_regularization=1.0, random_state=0))) for n in (50, 100, 200)]}
    for k, ms in cand.items():
        sc = [rmse(m.fit(flat(tr.X), tr.Y).predict(flat(va.X)), va.Y) for _, m in ms]
        v, m = ms[int(np.argmin(sc))]; log[k] = dict(val=sc, pick=v)
        out[f"{k}|cal"] = m.fit(flat(p70.X), p70.Y).predict(flat(se.X))
        out[f"{k}|test"] = m.fit(flat(p80.X), p80.Y).predict(flat(te.X)); say(k)

    # 3. epochs: early stopping on the validation block, median over ten seeds
    res = {}; add = lambda k, v: res.setdefault(k, []).append(v); ep = {}; early = {}
    for kind in ("CNN", "LSTM", "CNN-LSTM"):
        e = []
        for s in C.SEEDS:
            m, b, h = fit(kind, s, u, tr.X, sY(tr.Y), va.X, sY(va.Y)); e.append(b)
            add(f"{kind} (no refit)|test", inv(m.predict(te.X, verbose=0)))
            if kind == "CNN-LSTM":
                early[s] = [inv(m.predict(b_.X, verbose=0)) for b_ in (va, se, te)]
                if s == 0: log["history"] = {k: list(map(float, v)) for k, v in h.items()}; log["params"] = m.count_params()
        ep[kind] = int(np.median(e)); log.setdefault("epochs", {})[kind] = e; say("epochs", kind, e)
    log["epochs_used"] = ep

    # 4. refitted networks and the fusion
    def net(kind, s, b, *targets):
        m, _, _ = fit(kind, s, u, b.X, sY(b.Y), epochs=ep[kind]); return [inv(m.predict(t.X, verbose=0)) for t in targets]
    folds = [(B(0.0, a, w), B(a, b, w)) for a, b in ((.4, .5), (.5, .6), (.6, .7))]
    mrF = [MR(a).predict(b.X) for a, b in folds]; yF = [b.Y for _, b in folds]
    log["W"] = []; log["W_sel"] = []; log["selection"] = {}
    for s in C.SEEDS:
        for kind in ("CNN", "LSTM"):
            add(f"{kind}|cal", net(kind, s, p70, se)[0]); add(f"{kind}|test", net(kind, s, p80, te)[0])
        nF = [net("CNN-LSTM", s, a, b)[0] for a, b in folds]
        nc = net("CNN-LSTM", s, p70, se)[0]; nt = net("CNN-LSTM", s, p80, te)[0]
        add("CNN-LSTM|cal", nc); add("CNN-LSTM|test", nt)
        cat = np.concatenate
        # selection block: every rule is fitted on forecasts made before it starts
        y3, n3, r3 = cat(yF), cat(nF), cat(mrF)
        w3 = convex_weight(y3, n3, r3); f3 = free_stack(y3, n3, r3); rc = out["MR|cal"]
        zv, zs, zt = early[s]
        rules = {"Convex fusion": w3 * nc + (1 - w3) * rc, "Equal weights": (nc + rc) / 2, "Free stacking": apply_free(f3, nc, rc),
                 "Recent-block regression": block_refine_apply(block_refine_fit(va.X, zv, va.Y), se.X, zs),
                 "CNN-LSTM only": nc, "MR only": rc}
        for k, v in rules.items(): log["selection"].setdefault(k, []).append(rmse(v, se.Y))
        # test block: the same rules, refitted on every out-of-sample forecast made before it starts
        y4, n4, r4 = cat([y3, se.Y]), cat([n3, nc]), cat([r3, rc]); rt = out["MR|test"]
        w4 = convex_weight(y4, n4, r4); f4 = free_stack(y4, n4, r4)
        add("CNN-LSTM-MR|cal", rules["Convex fusion"]); add("CNN-LSTM-MR|test", w4 * nt + (1 - w4) * rt)
        add("Equal weights|test", (nt + rt) / 2); add("Free stacking|test", apply_free(f4, nt, rt))
        add("Recent-block regression|test", block_refine_apply(block_refine_fit(se.X, zs, se.Y), te.X, zt))
        log["W"].append(w4.tolist()); log["W_sel"].append(w3.tolist()); say("seed", s)
    for k, v in res.items(): out[k] = np.stack(v)
    log["n"] = dict(fit=len(tr.Y), val=len(va.Y), sel=len(se.Y), test=len(te.Y)); log["cut"] = {str(k): v for k, v in q.items()}
    log["seconds"] = time.time() - t0
    np.savez_compressed(f"result_{name}.npz", **out); json.dump(log, open(f"result_{name}.json", "w"), indent=1)
    print(name, {k: round(float(np.mean(v)), 3) for k, v in log["selection"].items()}, np.mean(log["W"], 0).round(2))

if __name__ == "__main__":
    for n in sys.argv[1:] or C.DATASETS: run(n)
