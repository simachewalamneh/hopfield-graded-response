"""Experiment A: two-state (1982/1984) and graded-response (1984) Hopfield nets on MNIST.

Images are binarized to +/-1 (N = 784). Parts (choose with --parts, default 0,1,3):
  0. Diagnostic: are the stored prototypes fixed points? How many pixels have zero weight?
  1. Prototype memory: store one majority-vote prototype per digit (10 patterns);
     classify test images by the attractor the network reaches.
  2. Exemplar capacity: store m real training images and test recall (single seed).
  3. Robustness of prototype memory: random pixel flips and half-image occlusion.
  4. Gain sweep of the continuous model, centered rule (single seed).
Each part uses the plain 1982 Hebbian rule and a centered (covariance) Hebbian rule,
because MNIST images are strongly correlated (background is -1).
Parts 1 and 3 are repeated over --seeds random test subsets (mean +/- std).

Text output only. Usage:
  python experiments/exp6_mnist.py [--source auto|npz|openml|torchvision] [--npz PATH]
        [--n-test 300] [--seeds 3] [--gain 10] [--parts 0,1,3]
"""
import argparse

import numpy as np
import common  # noqa: F401
from hopfield_graded import (ContinuousHopfield, TwoStateHopfield, hebbian_weights,
                             corrupt, load_mnist, binarize)

ap = argparse.ArgumentParser()
ap.add_argument("--source", default="auto")
ap.add_argument("--npz", default=None)
ap.add_argument("--n-test", type=int, default=300)
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--gain", type=float, default=10.0)
ap.add_argument("--parts", default="0,1,3")
args = ap.parse_args()
parts = {int(p) for p in args.parts.split(",")}

xtr, ytr, xte, yte_all = load_mnist(args.source, args.npz)
Btr = binarize(xtr)
Bte_all = binarize(xte)
N = Btr.shape[1]
print(f"MNIST: {len(xtr)} train, up to {len(xte)} test, N={N}, gain={args.gain}, "
      f"n_test={args.n_test}, seeds={args.seeds}, parts={sorted(parts)}")

protos = np.array([np.where(Btr[ytr == c].mean(axis=0) > 0, 1.0, -1.0) for c in range(10)])
C = protos @ protos.T / N
off = C[~np.eye(10, dtype=bool)]
print(f"prototype pairwise overlap: mean {off.mean():.3f}, max {off.max():.3f} (random patterns: about 0)")
RULES = (("plain 1982 Hebbian", False), ("centered Hebbian", True))


def retrieve_two_state(T, x, rng):
    V, conv, _ = TwoStateHopfield(T).run(x, max_sweeps=50, rng=rng)
    return V, conv


def retrieve_continuous(T, x, gain=args.gain, dt=0.1, max_steps=3000):
    net = ContinuousHopfield(T, gain=gain)
    _, V, conv, _ = net.run_from_output(0.9 * x, dt=dt, max_steps=max_steps, tol=1e-4)
    return np.where(V >= 0, 1.0, -1.0), conv, float(np.max(np.abs(V)))


# ---- Part 0: diagnostic ------------------------------------------------------------
if 0 in parts:
    print("\n== Part 0: are the stored prototypes fixed points? ==")
    agree_all = int(np.sum(protos.std(axis=0) == 0))
    print(f"pixels where all 10 prototypes agree: {agree_all} of {N} "
          f"(these get zero weight under the centered rule)")
    r0 = np.random.default_rng(0)
    for rule, center in RULES:
        T = hebbian_weights(protos, center=center)
        net = TwoStateHopfield(T)
        field = np.array([net.local_field(p) for p in protos])
        aligned = np.mean(np.sign(field) == protos)
        zero = np.mean(np.abs(field) < 1e-9)
        wrong = np.mean((np.sign(field) != protos) & (np.abs(field) >= 1e-9))
        stable = sum(net.is_stable(p) for p in protos)
        finals = [retrieve_two_state(T, p, r0)[0] for p in protos]
        self_ov = np.mean([p @ f / N for p, f in zip(protos, finals)])
        changed = np.mean([np.sum(p != f) for p, f in zip(protos, finals)])
        print(f"{rule:<19} field aligned with prototype {aligned:.3f}, zero {zero:.3f}, opposed {wrong:.3f}; "
              f"prototypes stable {stable}/10; overlap after retrieval {self_ov:.3f}; "
              f"mean pixels changed {changed:.1f}")


# ---- Parts 1 and 3: prototype memory over seeds ----------------------------------
def run_condition(T, X, y, rng):
    out = {}
    for name in ("two-state", "continuous"):
        correct = stored = nonconv = 0
        finals = []
        for x, label in zip(X, y):
            if name == "two-state":
                s, conv = retrieve_two_state(T, x, rng)
            else:
                s, conv, _ = retrieve_continuous(T, x)
            ov = protos @ s / N
            correct += int(np.argmax(ov) == label)
            stored += int(np.max(ov) >= 0.99)
            nonconv += int(not conv)
            finals.append(s.tobytes())
        vals, counts = np.unique(np.array(finals, dtype=object), return_counts=True)
        out[name] = (correct / len(y), stored / len(y), nonconv, len(vals), counts.max() / len(y))
    return out


def make_conditions(Bte, rng):
    Xo = Bte.copy().reshape(-1, 28, 28)
    Xo[:, 14:, :] = -1.0
    conds = {"clean test images": Bte}
    for f in (0.10, 0.20, 0.30):
        conds[f"{int(f * 100)}% pixels flipped"] = np.array([corrupt(x, f, rng) for x in Bte])
    conds["bottom half erased"] = Xo.reshape(-1, N)
    return conds


if parts & {1, 3}:
    results = {}  # (rule, cond, model) -> list of tuples over seeds
    base = {}
    for seed in range(args.seeds):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(Bte_all), size=min(args.n_test, len(Bte_all)), replace=False)
        Bte, y = Bte_all[idx], yte_all[idx]
        conds = make_conditions(Bte, rng)
        if 1 not in parts:
            conds = {k: v for k, v in conds.items() if k != "clean test images"}
        if 3 not in parts:
            conds = {k: v for k, v in conds.items() if k == "clean test images"}
        for cname, X in conds.items():
            base.setdefault(cname, []).append(np.mean(np.argmax(X @ protos.T, axis=1) == y))
        for rule, center in RULES:
            T = hebbian_weights(protos, center=center)
            for cname, X in conds.items():
                for model, vals in run_condition(T, X, y, rng).items():
                    results.setdefault((rule, cname, model), []).append(vals)
        print(f"  seed {seed} done", flush=True)
    print("\n== Parts 1 and 3: prototype memory (10 stored patterns), mean +/- std over seeds ==")
    print("accuracy = nearest prototype to the final state; finals = distinct final states; "
          "top = share of the most common final state")
    for rule, _ in RULES:
        print(f"\n-- {rule} --")
        for cname in base:
            b = np.array(base[cname])
            print(f"{cname:<20} baseline(nearest prototype, no dynamics) {b.mean():.3f} +/- {b.std():.3f}")
            for model in ("two-state", "continuous"):
                a = np.array(results[(rule, cname, model)])
                print(f"   {model:<11} accuracy {a[:, 0].mean():.3f} +/- {a[:, 0].std():.3f}   "
                      f"at_stored_prototype {a[:, 1].mean():.3f}   not_converged {int(a[:, 2].sum())}   "
                      f"finals {a[:, 3].mean():.1f}   top {a[:, 4].mean():.2f}")

# ---- Part 2: exemplar capacity (single seed) -------------------------------------
if 2 in parts:
    rng = np.random.default_rng(0)
    print("\n== Part 2: storing m real training images (single seed) ==")
    print("rule      m     cond        two-state overlap  perfect   continuous overlap  perfect")
    for rule, center in (("plain", False), ("centered", True)):
        for m in (5, 10, 20, 50, 100):
            S = Btr[rng.choice(len(Btr), size=m, replace=False)]
            T = hebbian_weights(S, center=center)
            probe = S[: min(m, 40)]
            for cond, flip in (("clean", 0.0), ("10% flips", 0.10)):
                res = {}
                for name in ("two-state", "continuous"):
                    ovs = []
                    for s0 in probe:
                        x = corrupt(s0, flip, rng) if flip > 0 else s0.copy()
                        s = (retrieve_two_state(T, x, rng)[0] if name == "two-state"
                             else retrieve_continuous(T, x)[0])
                        ovs.append(float(s0 @ s / N))
                    ovs = np.array(ovs)
                    res[name] = (ovs.mean(), np.mean(ovs >= 0.99))
                print(f"{rule:<9} {m:<5d} {cond:<10}  {res['two-state'][0]:>10.3f}        {res['two-state'][1]:>5.2f}"
                      f"     {res['continuous'][0]:>10.3f}        {res['continuous'][1]:>5.2f}")

# ---- Part 4: gain sweep (single seed) --------------------------------------------
if 4 in parts:
    rng = np.random.default_rng(0)
    idx = rng.choice(len(Bte_all), size=min(args.n_test, len(Bte_all)), replace=False)
    Bte, y = Bte_all[idx], yte_all[idx]
    Xflip = np.array([corrupt(x, 0.20, rng) for x in Bte])
    print("\n== Part 4: gain sweep, continuous model, centered Hebbian prototype memory (single seed) ==")
    T_c = hebbian_weights(protos, center=True)
    two = [np.argmax(protos @ retrieve_two_state(T_c, x, rng)[0]) == lab for x, lab in zip(Bte, y)]
    print(f"two-state reference (clean): accuracy {np.mean(two):.3f}")
    print("gain    clean_accuracy   flip20_accuracy   not_converged   collapsed_to_zero")
    for g in (10.0, 50.0, 200.0):
        accs, nonconv, coll = [], 0, 0
        for X in (Bte, Xflip):
            ok = 0
            for x, lab in zip(X, y):
                sv, conv, vmax = retrieve_continuous(T_c, x, gain=g, dt=0.05, max_steps=6000)
                ok += int(np.argmax(protos @ sv) == lab)
                nonconv += int(not conv)
                coll += int(vmax < 1e-3)
            accs.append(ok / len(y))
        print(f"{g:6.1f}  {accs[0]:>10.3f}       {accs[1]:>10.3f}        {nonconv:>6d}          {coll:>6d}")
