"""An older result made to fit a network that sees more: the new inputs start with weight zero, so it answers as before.   .venv/bin/python widen.py OLD.pkl NEW.pkl"""
import pickle, sys
import numpy as np, env as E, common as C


def main(old, new):
    n, policy, value = pickle.load(open(old, "rb")); e = E.Posture(E.config("jax", 128)); size = {k: int(np.prod(v)) for k, v in e.observation_size.items()}
    wide = lambda x, k, v: np.concatenate([np.asarray(x), np.full(size[k] - len(x), v, np.float32)]); count = float(np.asarray(n.count.to_numpy() if hasattr(n.count, "to_numpy") else n.count))
    n = n.replace(mean={k: wide(x, k, 0) for k, x in n.mean.items()}, std={k: wide(x, k, 1) for k, x in n.std.items()}, summed_variance={k: wide(x, k, count) for k, x in n.summed_variance.items()})
    for p, k in ((policy, "state"), (value, "privileged_state")):
        q = p["params"]; L = q.get("MLP_0", q)["hidden_0"]; w = np.asarray(L["kernel"]); L["kernel"] = np.concatenate([w, np.zeros((size[k] - len(w), w.shape[1]), np.float32)]); print(k, w.shape, "->", L["kernel"].shape)
    pickle.dump((n, policy, value), open(new, "wb"))


if __name__ == "__main__": main(*sys.argv[1:3])
