"""Loading, chronological split, train-only standardisation, windowing."""
import numpy as np, pandas as pd
import config as C

def load(name):
    f, target, other, scale = C.DATASETS[name]
    df = pd.read_csv(f)[[target] + other].astype(float)
    n = len(df)
    if scale is None:
        scale = 100.0 / df[target].iloc[:int(C.SPLIT[0] * n)].mean()
    df[target] = df[target] * scale
    return df

class Block:
    """Windows (X) and joint targets (Y) for forecast origins t in [a, b)."""
    def __init__(self, X, Y, origin):
        self.X, self.Y, self.origin = X, Y, origin

def block(raw, mu, sd, a, b, window):
    """All targets lie inside [a, b). The first usable origin is the same for every window length."""
    t = np.arange(max(a, max(C.WINDOWS)), b - C.HORIZON + 1)
    z = (raw - mu) / sd
    return Block(np.stack([z[i - window:i] for i in t]), np.stack([raw[i:i + C.HORIZON, 0] for i in t]), t)

def cuts(name):
    raw = load(name).to_numpy(); n = len(raw)
    mu, sd = raw[:int(C.SPLIT[0] * n)].mean(0), raw[:int(C.SPLIT[0] * n)].std(0)
    return raw, mu, sd, {q: int(q * n) for q in (0.40, 0.50, 0.60, 0.70, 0.80)} | {1.0: n, 0.0: 0}
