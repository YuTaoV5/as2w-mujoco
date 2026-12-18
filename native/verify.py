"""AS2-W native MJB diagnostic only. No hardware interfaces."""

import argparse
import csv
import hashlib
import json
import lzma
import sys
import tempfile
from pathlib import Path

import core as C
import mujoco as mj
import numpy as np
import onnxruntime as ort

base = Path(__file__).resolve().parent
clip = "Q2Q_jump"
files = [
    base / f
    for f in [
        "assets/scene.mjb.xz",
        "assets/policy.onnx",
        "policy_spec.json",
        "cpu_eval.json",
        "assets/Q2Q_jump.bin",
    ]
]
manifest = json.loads((base / "hashes.json").read_text())
parts = {}
for f in files:
    if f in files[:2]:
        chunks = sorted(f.parent.glob(f.name + ".part*"))
        raw = b"".join(chunk.read_bytes() for chunk in chunks)
        parts[f] = raw
    else:
        raw = f.read_bytes()
    if f.suffix == ".json":
        raw = raw.replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != manifest[f.name]:
        raise ValueError(f)
if mj.__version__ != "3.11.0" or ort.__version__ != "1.23.2":
    raise RuntimeError("Use native/requirements.txt in an isolated environment")
with tempfile.TemporaryDirectory() as temp:
    path = Path(temp) / "scene.mjb"
    blob = lzma.decompress(parts.pop(files[0]))
    if hashlib.sha256(blob).hexdigest() != manifest["scene.mjb"]:
        raise ValueError("MJB")
    path.write_bytes(blob)
    del blob
    m = mj.MjModel.from_binary_path(str(path))
meta = C.load_meta(base, files[2])
r = C.clip_rows(files[4], meta["spec"])
gold = json.loads(files[3].read_text())["clips"][clip]
op = ort.SessionOptions()
op.intra_op_num_threads = op.inter_op_num_threads = 1
net = ort.InferenceSession(parts.pop(files[1]), op, providers=["CPUExecutionProvider"])
a = meta["spec"]["action"]
kp, kd, limit = [np.array(a[k]) for k in ["kp", "kd", "effort_limit"]]
vel = meta["vel"]
qi, vi, ai = [meta[k] for k in ["qadr", "dadr", "aidx"]]
N = len(r["rp"])
if not (
    meta["pmsm_clip"]
    and meta["dec"] == 4
    and m.opt.timestep == 0.005
    and meta["rq"] == meta["rd"] == 0
):
    raise ValueError()


def trial(obs, cmd, seed):
    rng = np.random.default_rng(seed)
    d = mj.MjData(m)
    d.qpos[:3], d.qpos[3:7] = r["rp"][0], r["rquat"][0]
    d.qvel[:3], d.qvel[3:6] = r["rv"][0], r["rR"][0].T @ r["rw"][0]
    d.qpos[qi] = np.where(vel, 0, r["rq"][0])
    d.qvel[vi] = r["rqd"][0]
    d.ctrl[ai] = d.qpos[qi]
    mj.mj_forward(m, d)
    prev = np.zeros(16)
    bias = rng.uniform(-0.01, 0.01, 16) * (~vel) if seed else np.zeros(16)
    poses = []
    signals = []
    actions = [prev]
    speeds = []
    taus = []
    hist = None

    def sample():
        return d.qpos[qi], d.qvel[vi], d.qvel[3:6].copy(), C.quat_to_mat(d.qpos[3:7])

    signals.append(sample())
    for f in range(N - 1):
        poses.append(d.qpos.copy())
        q, v, w, R = signals[max(0, len(signals) - 1 - obs)]
        ob = np.r_[
            np.where(vel, 0, q - bias) - meta["q0"],
            v,
            w,
            -R[2],
            prev,
            (R.T @ r["rR"][f])[:, :2].flatten(),
        ]
        if seed:
            ob += (
                rng.uniform(-1, 1, 60)
                * np.r_[
                    0.01 * (~vel),
                    [0.5] * 16,
                    [0.2] * 3,
                    [0.05] * 3,
                    [0] * 16,
                    [0.05] * 6,
                ]
            )
        hist = (
            np.tile(ob, (meta["H"], 1)) if hist is None else np.vstack([hist[1:], ob])
        )
        prev = net.run(
            ["action"],
            dict(obs_hist=hist[None].astype("f"), goal=r["goal"][None, f].astype("f")),
        )[0][0].astype(float)
        for _ in range(meta["dec"]):
            actions.append(prev)
            raw = meta["alpha"] * actions[max(0, len(actions) - 1 - cmd)]
            u = np.where(
                vel, np.clip(raw, -meta["vlim"], meta["vlim"]), meta["q0"] + bias + raw
            )
            speeds.append(d.qvel[vi])
            d.ctrl[ai] = C._pmsm_clip_ctrl(
                u,
                d.qpos[qi],
                speeds[-1],
                kp,
                kd,
                vel,
                limit,
                meta["w_max"],
                meta["knee"],
            )
            mj.mj_step(m, d)
            taus.append(d.actuator_force[ai])
            signals.append(sample())
        R = signals[-1][-1]
        goal = r["rR"][f + 1]
        fail = (
            abs(d.qpos[2] - r["rp"][f + 1, 2]) > meta["th_h"]
            or abs(R[2, 2] - goal[2, 2]) > meta["th_t"]
            or np.arccos(np.clip((np.trace(goal.T @ R) - 1) / 2, -1, 1)) > meta["th_o"]
        )
        if fail:
            break
    x = np.array(poses)
    t = len(x)
    stats = C.clip_metrics(
        x[:, :3],
        x[:, 3:7],
        x[:, qi],
        r["rp"][:t],
        r["rR"][:t],
        r["rq"][:t],
        np.where(~vel)[0],
        N,
        not fail,
        meta["init_height"],
    )
    stats.update(C.pmsm_audit(taus, speeds, limit, meta["w_max"], meta["knee"]))
    return dict(obs_ms=obs * 5, cmd_ms=cmd * 5, seed=seed, steps=t, **stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--matrix", action="store_true", help="Run 156 trials and compare with P3"
    )
    parser.add_argument("--output", type=Path, help="New JSON evidence file")
    args = parser.parse_args()
    baseline = trial(0, 0, 0)
    for key in ["z_max", "xy_end", "ori_end", "q_mean"]:
        if not np.isclose(baseline[key], gold[key], rtol=0, atol=1e-5):
            raise ValueError((key, gold[key], baseline[key]))
    if not baseline["task_success"]:
        raise ValueError("baseline failed")
    print(json.dumps(baseline, allow_nan=False), file=sys.stderr)
    rows = [baseline]
    if args.matrix:
        rows = []
        with (base / "p3.csv").open(encoding="ascii") as f:
            reader = csv.reader(f)
            print(",".join(next(reader)))
            expected = list(reader)
        pairs = ["00", "01", "02", "04", "10", "20", "40", "80", "11", "22", "42", "44"]
        if len(expected) != len(pairs):
            raise ValueError("incomplete P3 evidence")
        match = True
        for pair, ref in zip(pairs, expected):
            o, c = map(int, pair)
            group = [trial(o, c, s) for s in range(13)]
            rows.extend(group)
            metrics = [
                5 * o,
                5 * c,
                int(group[0]["task_success"]),
                sum(r["task_success"] for r in group[1:]),
                min(r["steps"] for r in group),
            ]
            metrics.extend(
                round(max(r[k] for r in group), 4)
                for k in ("z_max", "xy_end", "ori_max", "max_tau_ratio", "max_pmsm_env")
            )
            print(*metrics, sep=",", flush=True)
            match &= metrics == list(map(float, ref))
    record = dict(
        assets=manifest,
        mujoco=mj.__version__,
        ort=ort.__version__,
        numpy=np.__version__,
        promotable=False,
        continue_training=False,
        rows=rows,
    )
    encoded = json.dumps(record, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf8") as f:
            f.write(encoded)
    if args.matrix and not match:
        raise SystemExit("Results differ from P3 at reported precision")


if __name__ == "__main__":
    main()
