"""Neural forecasters and the regression refinement."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np, tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers as L, regularizers as R
from sklearn.linear_model import Ridge
import config as C

def build(kind, window, channels, units):
    reg = R.l2(C.L2)
    i = L.Input((window, channels)); x = i
    if "CNN" in kind:
        x = L.Conv1D(units, 3, padding="causal", activation="relu", kernel_regularizer=reg)(x)
        x = L.Conv1D(units, 3, padding="causal", activation="relu", kernel_regularizer=reg)(x)
        x = L.MaxPooling1D(2)(x)
    if "LSTM" in kind:
        x = L.LSTM(units, kernel_regularizer=reg)(x)
    else:
        x = L.Flatten()(x)
    x = L.Dropout(C.DROPOUT)(x)
    o = L.Dense(C.HORIZON, kernel_regularizer=reg)(x)
    m = keras.Model(i, o); m.compile(keras.optimizers.Adam(C.LR), "mse")
    return m

def fit(kind, seed, units, Xtr, Ytr, Xva=None, Yva=None, epochs=None):
    """Early stopping on the validation block, or a fixed epoch count when epochs is given."""
    keras.backend.clear_session(); keras.utils.set_random_seed(seed)
    m = build(kind, Xtr.shape[1], Xtr.shape[2], units)
    if epochs is None:
        cb = [keras.callbacks.EarlyStopping("val_loss", patience=C.PATIENCE, restore_best_weights=True)]
        h = m.fit(Xtr, Ytr, validation_data=(Xva, Yva), epochs=C.MAX_EPOCHS, batch_size=C.BATCH, verbose=0, callbacks=cb)
        best = int(np.argmin(h.history["val_loss"])) + 1
        return m, best, h.history
    m.fit(Xtr, Ytr, epochs=epochs, batch_size=C.BATCH, verbose=0)
    return m, epochs, None

def flat(X): return X.reshape(len(X), -1)

class MultipleRegression:
    """Ridge-penalised multiple regression on every lag of every channel, one output per horizon."""
    def __init__(self, alpha): self.a = alpha
    def fit(self, X, Y): self.m = Ridge(alpha=self.a).fit(flat(X), Y); return self
    def predict(self, X): return self.m.predict(flat(X))

def convex_weight(y, net, reg):
    """Least-squares weight of the network in w*net + (1-w)*reg, per horizon, clipped to [0, 1]."""
    d = net - reg
    return np.clip((d * (y - reg)).sum(0) / (d ** 2).sum(0), 0, 1)

def free_stack(y, net, reg):
    """Unconstrained alternative: intercept and two free slopes per horizon."""
    return np.stack([np.linalg.lstsq(np.column_stack([np.ones(len(y)), net[:, h], reg[:, h]]), y[:, h], rcond=None)[0]
                     for h in range(y.shape[1])])

def apply_free(c, net, reg): return c[:, 0] + c[:, 1] * net + c[:, 2] * reg

def block_refine_fit(X, net, Y, alpha=1.0):
    """Refinement fitted on one recent block: network output, last value of each channel, window mean."""
    F = lambda h: np.column_stack([net[:, h], X[:, -1, :], X[:, :, 0].mean(1)])
    return [Ridge(alpha=alpha).fit(F(h), Y[:, h]) for h in range(Y.shape[1])]

def block_refine_apply(ms, X, net):
    return np.column_stack([m.predict(np.column_stack([net[:, h], X[:, -1, :], X[:, :, 0].mean(1)])) for h, m in enumerate(ms)])
