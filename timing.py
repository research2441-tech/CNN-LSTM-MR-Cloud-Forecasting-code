"""Training and inference time on one CPU core -> result_timing.json"""
import os, json, time
for k in ("OMP_NUM_THREADS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"): os.environ[k] = "1"
import numpy as np, config as C, data
from models import fit, MultipleRegression
from sklearn.ensemble import RandomForestRegressor
out = {}
for d in C.DATASETS:
    if not os.path.exists(f"result_{d}.json"): continue
    lg = json.load(open(f"result_{d}.json")); raw, mu, sd, q = data.cuts(d); w = lg["window"]
    b, t = data.block(raw, mu, sd, 0, q[.8], w), data.block(raw, mu, sd, q[.8], q[1.0], w); r = {}
    t0 = time.perf_counter(); m = MultipleRegression(lg["MR"]["alpha"]).fit(b.X, b.Y); r["MR_fit_s"] = time.perf_counter() - t0
    f = lambda g: (lambda s: [g(t.X[i:i + 1]) for i in range(200)] and (time.perf_counter() - s) / 200 * 1e3)(time.perf_counter())
    r["MR_one_ms"] = f(m.predict)
    t0 = time.perf_counter(); n, _, _ = fit("CNN-LSTM", 0, lg["units"], b.X, (b.Y - mu[0]) / sd[0], epochs=lg["epochs_used"]["CNN-LSTM"]); r["NN_fit_s"] = time.perf_counter() - t0
    n(t.X[:1]); r["NN_one_ms"] = f(lambda x: n(x, training=False).numpy()); r["NN_params"] = n.count_params()
    from sklearn.linear_model import Ridge
    r["MR_params"] = int(m.m.coef_.size + m.m.intercept_.size); out[d] = r; print(d, r)
json.dump(out, open("result_timing.json", "w"), indent=1)
