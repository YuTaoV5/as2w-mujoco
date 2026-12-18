"""Native metrics and action mapping extracted from AS2-W FSM anymotion_core.py."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# maths / metrics
# ---------------------------------------------------------------------------
def quat_to_mat(q):
    w, x, y, z = np.moveaxis(np.asarray(q, np.float64), -1, 0)
    return np.stack(
        [
            np.stack(
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1
            ),
            np.stack(
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1
            ),
            np.stack(
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1
            ),
        ],
        -2,
    )


def _rotvec(R):
    th = np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1))
    v = np.stack(
        [
            R[..., 2, 1] - R[..., 1, 2],
            R[..., 0, 2] - R[..., 2, 0],
            R[..., 1, 0] - R[..., 0, 1],
        ],
        -1,
    )
    s = np.sin(th)
    return v * np.where(s > 1e-6, th / (2 * np.maximum(s, 1e-12)), 0.5)[..., None]


def _cum_rot(R):
    return _rotvec(R[1:] @ np.swapaxes(R[:-1], -1, -2)).sum(0)


def _geo(Ra, Rb):
    return np.degrees(
        np.arccos(
            np.clip(
                (np.trace(np.swapaxes(Ra, -1, -2) @ Rb, axis1=-2, axis2=-1) - 1) / 2,
                -1,
                1,
            )
        )
    )


MAX_DROT, MAX_ORI_END, MAX_DZ = 30.0, 30.0, 0.10


def clip_metrics(
    root_p,
    root_quat,
    q,
    ref_p,
    ref_R,
    ref_q,
    legs,
    clip_len,
    never_failed=True,
    init_height=None,
):
    T, Rr = len(root_p), quat_to_mat(root_quat)
    cr, cf = _cum_rot(Rr), _cum_rot(ref_R)
    axis, ref_turn = (
        cf / max(np.linalg.norm(cf), 1e-9),
        float(np.degrees(np.linalg.norm(cf))),
    )
    drot = float(
        np.degrees(
            np.linalg.norm(cr - cf) if ref_turn < 30 else (cr @ axis - cf @ axis)
        )
    )
    ori, dz = _geo(Rr, ref_R), np.abs(root_p[:, 2] - ref_p[:, 2])
    dxy = np.linalg.norm(root_p[-1, :2] - ref_p[-1, :2])
    dq, full = (
        np.degrees(np.abs(q[:, legs] - ref_q[:, legs]).mean()),
        T >= clip_len - 1 and never_failed,
    )
    h0 = float(init_height) if init_height is not None else None
    max_dz = min(MAX_DZ, 0.25 * h0) if h0 is not None else MAX_DZ
    max_xy = (
        max(0.35, 0.75 * h0) if h0 is not None else max(0.35, 0.75 * float(ref_p[0, 2]))
    )
    ok = (
        full
        and abs(drot) < MAX_DROT
        and ori[-1] < MAX_ORI_END
        and dz.max() < max_dz
        and dxy < max_xy
    )
    return dict(
        ref_turn=ref_turn,
        drot=drot,
        ori_max=float(ori.max()),
        ori_end=float(ori[-1]),
        z_max=float(dz.max()),
        xy_end=float(dxy),
        q_mean=float(dq),
        max_dz_m=float(max_dz),
        max_xy_m=float(max_xy),
        full=bool(full),
        task_success=bool(ok),
    )


def pmsm_audit(tau, qd, tau_max, w_max, knee=0.70):
    tau_a = np.asarray(tau, np.float64)
    qd_a = np.asarray(qd, np.float64)
    tmax = np.maximum(np.asarray(tau_max, np.float64), 1e-6)
    wmax = np.asarray(w_max, np.float64)
    if tau_a.size == 0:
        return dict(max_tau_ratio=0.0, max_pmsm_env=0.0, pct_env_over_1=0.0)
    u = tau_a / tmax
    fin = np.isfinite(wmax) & (wmax > 0.0)
    w = np.where(fin, qd_a / np.where(fin, wmax, 1.0), 0.0)
    env = np.abs((1.0 - knee) * u + w)
    return dict(
        max_tau_ratio=round(float(np.abs(u).max()), 4),
        max_pmsm_env=round(float(env.max()), 4),
        pct_env_over_1=round(float(100.0 * (env > 1.0).mean()), 3),
    )


# ---------------------------------------------------------------------------
# contract metadata / reference
# ---------------------------------------------------------------------------
def load_meta(root, spec_path=None):
    root = Path(root)
    spec_path = (
        Path(spec_path)
        if spec_path
        else (root / "assets" / "anymotion" / "policy_spec.json")
    )
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    j = spec["joints"]
    a = spec["action"]
    jn = list(j["names"])
    J = len(jn)
    q0 = np.asarray(a["default_q"], np.float64)
    alpha = np.asarray(a["action_scale"], np.float64)
    vel = np.zeros(J, bool)
    for w in j["velocity_joints"]:
        vel[jn.index(w)] = True
    # The AS2-W export stores one entry per joint, with null on position axes.
    vlim = np.asarray([np.inf if x is None else x for x in a["velocity_limit"]])
    w_max = np.asarray(a["joint_velocity_limit"], np.float64)
    if not np.array_equal(np.isfinite(vlim), vel) or w_max.shape != (J,):
        raise ValueError("Invalid joint velocity contract")
    return dict(
        spec=spec,
        jn=jn,
        J=J,
        q0=q0,
        alpha=alpha,
        vel=vel,
        vlim=vlim,
        w_max=w_max,
        qadr=list(j["qpos_adr"]),
        dadr=list(j["dof_adr"]),
        aidx=list(j["actuator"]),
        rq=int(j["root_qpos_adr"]),
        rd=int(j["root_dof_adr"]),
        H=int(spec["history"]["length"]),
        G=int(spec["goal"]["dim"]),
        dec=int(spec["timing"]["decimation"]),
        dt=float(spec["timing"]["physics_dt"]),
        th_h=float(spec["termination"]["height_m"]),
        th_t=float(spec["termination"]["tilt"]),
        th_o=float(spec["termination"]["ori_rad"]),
        init_height=float(spec["init_height_m"]),
        knee=float(a["motor_knee"]),
        pmsm_clip=bool(a["pmsm_clip"]),
        clips=spec["reference"]["clips"],
    )


def clip_rows(bin_path, spec):
    """Read reference/<clip>.bin -> goal, rp, rquat, rR, rv, rw, rq, rqd."""
    cols = spec["reference"]["columns"]
    row_size = int(spec["reference"]["row_size"])
    raw = (
        np.fromfile(str(bin_path), dtype="<f4").reshape(-1, row_size).astype(np.float64)
    )
    out, o = {}, 0
    for c in cols:
        n, sz = c["name"], int(c["size"])
        out[n] = raw[:, o : o + sz].copy()
        o += sz
    qt = out["ref_root_quat_wxyz"]
    qt = qt / np.maximum(np.linalg.norm(qt, axis=1, keepdims=True), 1e-12)
    rR = quat_to_mat(qt)
    return dict(
        goal=out["goal"],
        rp=out["ref_root_pos"],
        rquat=qt,
        rR=rR,
        rv=out["ref_root_v_world"],
        rw=out["ref_root_w_world"],
        rq=out["ref_q"],
        rqd=out["ref_qd"],
    )


def _pmsm_clip_ctrl(u_des, q, qd, kp, kd, vel, tau_max, w_max, knee):
    k_m = 1.0 - knee
    fin = np.isfinite(w_max) & (w_max > 0.0)
    w_r = np.where(fin, qd / np.where(fin, w_max, 1.0), 0.0)
    tau_lo = tau_max * np.clip((-1.0 - w_r) / k_m, -1.0, 1.0)
    tau_hi = tau_max * np.clip((1.0 - w_r) / k_m, -1.0, 1.0)
    u_lo = np.where(
        vel,
        qd + tau_lo / np.maximum(kd, 1e-6),
        q + (tau_lo + kd * qd) / np.maximum(kp, 1e-6),
    )
    u_hi = np.where(
        vel,
        qd + tau_hi / np.maximum(kd, 1e-6),
        q + (tau_hi + kd * qd) / np.maximum(kp, 1e-6),
    )
    return np.clip(u_des, u_lo, u_hi)
