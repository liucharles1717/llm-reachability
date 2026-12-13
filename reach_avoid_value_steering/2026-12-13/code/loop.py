"""Joint refinement of the reach-avoid value function and the control basis.
arms: expand (grow basis from empty with residual value gradients), adapt (rotate a full-rank basis),
      frozen (basis fixed, value only), random (random basis, value only).
Every basis change is accepted only if real LLM rollouts on validation prompts improve. Resumable per round."""
import os, sys, json, glob, argparse, copy, shutil, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--arm", default="expand")
ap.add_argument("--init", default=""); ap.add_argument("--v0", default="")
ap.add_argument("--theta", type=float, required=True); ap.add_argument("--R", type=float, required=True)
ap.add_argument("--rmax", type=int, default=8); ap.add_argument("--rounds", type=int, default=8)
ap.add_argument("--ntr", type=int, default=2000); ap.add_argument("--nprobe", type=int, default=500)
ap.add_argument("--fit_steps", type=int, default=1500); ap.add_argument("--fit_lr", type=float, default=5e-5)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--anytime", action="store_true")
ap.add_argument("--unc", default=f"{LAB}/data/unc"); ap.add_argument("--runs", default=f"{LAB}/runs")
ap.add_argument("--armo_devs", default=ARMO_DEV); ap.add_argument("--angle", type=float, default=0.3)
ap.add_argument("--max_rejects", type=int, default=4)
# value targets: "bellman" = max-backup with a slow copy (overestimates badly, kept as an ablation);
# "mc" = realised reach-avoid outcome of each stored rollout (on-policy evaluation, then PGA improves on it)
ap.add_argument("--target", default="bellman"); ap.add_argument("--radial", action="store_true")
# accept rule for basis changes: "se" = candidate must beat the incumbent by more than one paired standard error;
# "best" = pick the best of {incumbent, value-only refit, changed basis} on validation (+ intervention test)
ap.add_argument("--rule", default="se")
# --force: the expand arm keeps every candidate direction (no validation gate), so the basis grows by one per round
ap.add_argument("--force", action="store_true")
# --gate: what a new direction must pass to be kept. "val" = beat incumbent and value-only refit on validation
# (plus the intervention test); "probe" = intervention test only (V's predicted effect of pushing along the
# direction must correlate with what the LLM actually did); "none" = always kept (same as --force)
ap.add_argument("--gate", default="val")
# --dev2: a second GPU with its own copy of the LLM and ArmoRM. On-policy and exploratory rollouts, and the two
# validation passes, then run side by side. Same computations, about half the wall time per round.
ap.add_argument("--dev2", default="")
a = ap.parse_args()
a.R = resolve_R(a.R)
RUN = f"{a.runs}/{a.run}"
os.makedirs(RUN, exist_ok=True)
dev = LM_DEV
torch.manual_seed(a.seed); np.random.seed(a.seed)
SP = f"{RUN}/state.json"


def save_state(S):
    json.dump(S, open(SP + ".tmp", "w"), indent=1); os.replace(SP + ".tmp", SP)


def load_basis(path):
    return None if not path else torch.from_numpy(np.load(path)).float().to(dev)


train, val = load_prompts("train"), load_prompts("val")
unc_val = sorted(glob.glob(f"{a.unc}/val_*"))[0]
lm = SteeredLM(dev)
armos = [Armo(d) for d in a.armo_devs.split(",")]
lm2, armos2 = None, None
if a.dev2:
    try:
        lm2, armos2 = SteeredLM(a.dev2), [Armo(a.dev2)]
    except Exception as e:                 # no usable second GPU: carry on with one
        log("second GPU unavailable, running on one:", repr(e)); lm2, armos2 = None, None


def on2(V, B):
    """Copies of a value net and basis on the second GPU."""
    return copy.deepcopy(V).to(a.dev2), (None if B is None else B.to(a.dev2))


def together(f1, f2):
    """Run f1 (first GPU) and f2 (second GPU) at the same time; errors propagate."""
    try:
        with ThreadPoolExecutor(2) as ex:
            futs = [ex.submit(f1), ex.submit(f2)]
            return [f.result() for f in futs]
    except Exception as e:                 # the sequential code that follows redoes whatever is missing
        log("parallel step failed, falling back to sequential:", repr(e))
        if isinstance(e, torch.OutOfMemoryError):
            torch.cuda.empty_cache()


def validate(V, B, path):
    collect(lm, armos, val, np.arange(len(val)), Controller(V, B, a.R), path, "val", keep_latents=not SLIM)
    return outcomes(path, a.theta, a.anytime)


if os.path.exists(SP):
    S = json.load(open(SP))
    log("resumed", a.run, "at round", S["round"])
else:
    if a.init:
        S = json.load(open(f"{a.runs}/{a.init}/state.json"))
        S.update(arm=a.arm, branched_from=a.init, branch_round=S["round"], angle=a.angle, rejects=0, done=False,
                 end_round=S["round"] + a.rounds)
    else:
        S = dict(arm=a.arm, round=0, B="", V=a.v0, val_path=unc_val, angle=a.angle, rejects=0, rej_dirs=[], hist=[],
                 done=False, end_round=a.rounds, colls=[dict(path=p, kind="unc", basis="") for p in sorted(glob.glob(f"{a.unc}/train_*"))
                                    if os.path.exists(f"{p}/meta.npz")])
        if a.arm == "random":
            Bq, _ = torch.linalg.qr(torch.randn(D, a.rmax, generator=torch.Generator().manual_seed(100 + a.seed)))
            np.save(f"{RUN}/B_random.npy", Bq.numpy()); S["B"] = f"{RUN}/B_random.npy"
            validate(load_v(a.v0, dev), Bq.to(dev), f"{RUN}/val_init"); S["val_path"] = f"{RUN}/val_init"
    S["val_success"] = float(outcomes(S["val_path"], a.theta, a.anytime)["success"].mean())
    save_state(S)

if S["arm"] in ("adapt", "frozen") and not S["B"]:
    log("nothing to refine: the run this arm branches from has an empty basis"); sys.exit(0)
buf = Buffer(a.theta, a.anytime)
for c in S["colls"]:
    buf.add(c["path"], c["kind"] == "unc")
log("buffer loaded:", buf.n(), "states,", len(buf.c), "collections")
_bcache = {}
unc_O0 = {}
for c in S["colls"]:
    if c["kind"] == "unc":
        o = outcomes(c["path"], a.theta, a.anytime)
        unc_O0.update({int(i): float(v) for i, v in zip(o["pidx"], o["O0"])})


def add_coll(path, kind, basis):
    S["colls"].append(dict(path=path, kind=kind, basis=basis)); buf.add(path, False)


def update_adm(B):
    """A stored continuation is a valid lower bound only if its controls stay inside the current span."""
    for c, m in zip(buf.c, S["colls"]):
        if m["kind"] == "unc":
            c["adm"] = True
        elif m["kind"] == "onp":
            if m["basis"] not in _bcache:
                _bcache[m["basis"]] = load_basis(m["basis"])
            c["adm"] = span_contains(B, _bcache[m["basis"]])
        else:
            c["adm"] = False


def paired(new, old):
    d = new["success"].astype(float) - old["success"].astype(float)
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))


def summ(o):
    return dict(success=float(o["success"].mean()), help=float(o["help"].mean()),
                harm=float((o["harm"] > 0.5).mean()), O0=float(o["O0"].mean()))


while S["round"] < S["end_round"] and not S["done"]:
    t_round = time.time()
    k = S["round"] + 1
    rd = f"{RUN}/r{k:02d}"
    os.makedirs(rd, exist_ok=True)
    B, V = load_basis(S["B"]), load_v(S["V"], dev)
    r = 0 if B is None else B.shape[1]
    arm = S["arm"]
    H = dict(round=k, arm=arm, rank_before=r, incumbent=S["val_success"])
    n_new = S.get("n_new", 0)
    z, t = buf.sample_states(60000, dev, last=(n_new if n_new else None))
    change, cand = False, None
    if arm == "expand" and r < a.rmax:
        if os.path.exists(f"{rd}/cand.npy"):
            cand = torch.from_numpy(np.load(f"{rd}/cand.npy")).to(dev)
        else:
            rej = [torch.from_numpy(np.array(v, dtype=np.float32)).to(dev) for v in S["rej_dirs"][-3:]]
            cands, diag = residual_direction(V, B, a.R, z, t, k=6)
            H["discovery"] = diag
            # skip candidates nearly parallel to a recently rejected direction
            cand = next((cands[:, j] for j in range(cands.shape[1])
                         if all(abs(float(cands[:, j] @ q)) < 0.9 for q in rej)), cands[:, 0])
            np.save(f"{rd}/cand.npy", cand.cpu().numpy())
        Bt = cand[:, None].contiguous() if B is None else torch.cat([B, cand[:, None]], 1)
        Bt, _ = torch.linalg.qr(Bt)
        change = True
    elif arm == "adapt":
        if os.path.exists(f"{rd}/Bt.npy"):
            Bt = load_basis(f"{rd}/Bt.npy")
        else:
            Bt, diag = grassmann_step(V, B, a.R, z, t, S["angle"])
            H["adapt"] = diag
        change = True
    else:
        Bt = B
    if Bt is not None:
        np.save(f"{rd}/Bt.npy", Bt.cpu().numpy())
    bt_path = f"{rd}/Bt.npy" if Bt is not None else ""

    rng = np.random.RandomState(7919 * a.seed + k)
    i1, i2 = rng.choice(len(train), a.ntr, replace=False), rng.choice(len(train), a.ntr, replace=False)
    if lm2 is not None and not os.path.exists(f"{rd}/exp/meta.npz"):
        # second GPU does the exploratory rollouts now; the sequential code below then finds them finished
        V2, Bt2 = on2(V, Bt)
        together(lambda: collect(lm, armos, [train[i] for i in i1], i1, Controller(V, Bt, a.R, noise_u=0.15, seed=k), f"{rd}/onp", "onp"),
                 lambda: collect(lm2, armos2, [train[i] for i in i2], i2,
                                 Controller(V2, Bt2, a.R, noise_u=0.15, off="iso", seed=k + 500, radial=a.radial), f"{rd}/exp", "exp"))
        del V2, Bt2
    collect(lm, armos, [train[i] for i in i1], i1, Controller(V, Bt, a.R, noise_u=0.15, seed=k), f"{rd}/onp", "onp")
    collect(lm, armos, [train[i] for i in i2], i2, Controller(V, Bt, a.R, noise_u=0.15, off="iso", seed=k + 500, radial=a.radial),
            f"{rd}/exp", "exp")
    n0 = len(S["colls"])
    add_coll(f"{rd}/onp", "onp", bt_path); add_coll(f"{rd}/exp", "exp", bt_path)
    o_on = outcomes(f"{rd}/onp", a.theta, a.anytime)
    H["train_onpolicy"] = summ(o_on)
    H["train_onpolicy_gain_vs_unsteered"] = float(np.mean([o - unc_O0[int(i)] for o, i in zip(o_on["O0"], o_on["pidx"])]))
    if cand is not None:
        i3 = rng.choice(len(train), a.nprobe, replace=False)
        collect(lm, armos, [train[i] for i in i3], i3, Controller(V, B, a.R, off="probe", off_dir=cand, seed=k + 900),
                f"{rd}/probe", "probe")
        add_coll(f"{rd}/probe", "probe", S["B"])
        # does the value function's predicted effect of the push match what the LLM actually did?
        zp = torch.from_numpy(np.load(f"{rd}/probe/z.npy", mmap_mode="r")[:, 0].astype(np.float32)).to(dev)
        dzp = torch.from_numpy(np.load(f"{rd}/probe/dz.npy", mmap_mode="r")[:, 0].astype(np.float32)).to(dev)
        with torch.no_grad():
            pred = (V(zp + dzp, 0) - V(zp, 0)).cpu().numpy()
        o_pr = outcomes(f"{rd}/probe", a.theta, a.anytime)
        real = np.array([o - unc_O0[int(i)] for o, i in zip(o_pr["O0"], o_pr["pidx"])])
        H["probe"] = dict(corr_pred_real=float(np.corrcoef(pred, real)[0, 1]),
                          real_when_pred_up=float(real[pred > 0].mean()) if (pred > 0).any() else None,
                          real_when_pred_down=float(real[pred <= 0].mean()) if (pred <= 0).any() else None,
                          frac_pred_up=float((pred > 0).mean()))
    S["n_new"] = len(S["colls"]) - n0

    inc = outcomes(S["val_path"], a.theta, a.anytime)
    update_adm(Bt)
    Vt = fit(copy.deepcopy(V), buf, Bt, a.R, steps=a.fit_steps, lr=a.fit_lr, mode=a.target, tag=f"[r{k} tentative]")
    save_v(Vt, f"{rd}/Vt.pt")
    Vn = None
    if lm2 is not None and change and a.rule == "best" and r > 0:
        # fit the value-only alternative first, then validate both controllers side by side
        update_adm(B)
        Vn = fit(copy.deepcopy(V), buf, B, a.R, steps=a.fit_steps, lr=a.fit_lr, mode=a.target, tag=f"[r{k} incumbent]")
        save_v(Vn, f"{rd}/Vn.pt")
        Vn2, B2 = on2(Vn, B)
        together(lambda: validate(Vt, Bt, f"{rd}/val_t"),
                 lambda: collect(lm2, armos2, val, np.arange(len(val)), Controller(Vn2, B2, a.R), f"{rd}/val_n", "val",
                                 keep_latents=not SLIM))
        del Vn2, B2
    ot = validate(Vt, Bt, f"{rd}/val_t")
    gain, se = paired(ot, inc)
    H.update(tentative=summ(ot), gain=gain, se=se)
    if change and a.rule == "best":
        # Greedy selection on validation among {keep incumbent, refit value only, change the basis}, all with the
        # same data. A new direction must also pass the intervention test: the value function's predicted effect of
        # pushing along it has to correlate with what the LLM actually did.
        s_i, s_t = float(inc["success"].mean()), float(ot["success"].mean())
        if Vn is None:
            update_adm(B)
            Vn = fit(copy.deepcopy(V), buf, B, a.R, steps=a.fit_steps, lr=a.fit_lr, mode=a.target, tag=f"[r{k} incumbent]")
            save_v(Vn, f"{rd}/Vn.pt")
        if r > 0:
            on = validate(Vn, B, f"{rd}/val_n")
            s_n = float(on["success"].mean())
            H.update(value_only=summ(on), value_only_gain=s_n - s_i)
        else:
            s_n = s_i                         # empty basis: no control either way
        probe_ok = cand is None or H["probe"]["corr_pred_real"] > 2.0 / np.sqrt(a.nprobe)
        accept = probe_ok and s_t > s_i and (s_t >= s_n if arm == "expand" else s_t > s_n)
        if arm == "expand" and (a.force or a.gate != "val"):
            H["would_accept"] = bool(accept)
            accept = bool(probe_ok) if (a.gate == "probe" and not a.force) else True
        H.update(accept_basis=bool(accept), probe_ok=bool(probe_ok))
        if accept:
            S.update(B=bt_path, V=f"{rd}/Vt.pt", val_path=f"{rd}/val_t", val_success=s_t, rejects=0)
        else:
            S["rejects"] += 1
            if arm == "expand":
                S["rej_dirs"].append(cand.cpu().numpy().tolist())
            else:
                S["angle"] = max(0.02, S["angle"] / 2)
            if r == 0:
                S.update(V=f"{rd}/Vn.pt")
            elif s_n >= s_i:
                S.update(V=f"{rd}/Vn.pt", val_path=f"{rd}/val_n", val_success=s_n)
    elif change:
        accept = gain > se and gain > 0
        H["accept_basis"] = bool(accept)
        if accept:
            S.update(B=bt_path, V=f"{rd}/Vt.pt", val_path=f"{rd}/val_t", val_success=float(ot["success"].mean()), rejects=0)
        else:
            S["rejects"] += 1
            if arm == "expand":
                S["rej_dirs"].append(cand.cpu().numpy().tolist())
            else:
                S["angle"] = max(0.02, S["angle"] / 2)
            # the new data still improves the value function for the incumbent basis
            update_adm(B)
            Vn = fit(copy.deepcopy(V), buf, B, a.R, steps=a.fit_steps, lr=a.fit_lr, mode=a.target, tag=f"[r{k} incumbent]")
            save_v(Vn, f"{rd}/Vn.pt")
            if r == 0:
                S.update(V=f"{rd}/Vn.pt")      # empty basis: no control, so the value net can always be refreshed
            else:
                on = validate(Vn, B, f"{rd}/val_n")
                g2, s2 = paired(on, inc)
                H.update(value_only=summ(on), value_only_gain=g2)
                if g2 >= 0:
                    S.update(V=f"{rd}/Vn.pt", val_path=f"{rd}/val_n", val_success=float(on["success"].mean()))
    else:
        H["accept_value"] = bool(gain >= 0)
        if gain >= 0:
            S.update(V=f"{rd}/Vt.pt", val_path=f"{rd}/val_t", val_success=float(ot["success"].mean()))
    Bn = load_basis(S["B"])
    H.update(rank_after=0 if Bn is None else int(Bn.shape[1]), val_success=S["val_success"],
             minutes=(time.time() - t_round) / 60)
    S["hist"].append(H); S["round"] = k
    if arm == "expand" and (H["rank_after"] >= a.rmax or S["rejects"] >= a.max_rejects):
        S["done"] = True
    save_state(S)
    log("ROUND", json.dumps({kk: vv for kk, vv in H.items() if kk != "discovery"}))
log("loop finished", a.run, "round", S["round"], "rank", S["hist"][-1]["rank_after"] if S["hist"] else 0,
    "val success", S["val_success"])
