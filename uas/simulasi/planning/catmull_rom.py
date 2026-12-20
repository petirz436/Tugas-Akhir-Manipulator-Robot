"""
Modul Fase 4: Task-Space Trajectory Planning (Catmull-Rom Spline + Time-Scaling)
- Interpolasi lintasan 3D mulus melewati banyak via-points (knots) di Task Space
- Time-Scaling otomatis untuk menjamin kecepatan (v_max) dan akselerasi (a_max)
  tidak melampaui batas fisik manipulator, dengan kecepatan & akselerasi awal/akhir nol.
  Referensi: Kim et al. (2020), "Task Space Trajectory Planning for Robot Manipulators
  to Follow 3-D Curved Contours", Electronics 9(9), 1424.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence
import numpy as np


@dataclass
class TrajectorySample:
    t: np.ndarray        # (N,) timestamp dalam detik
    pos: np.ndarray      # (N, 3) posisi Task Space [x, y, z] (m)
    vel: np.ndarray      # (N, 3) kecepatan linear [vx, vy, vz] (m/s)
    acc: np.ndarray      # (N, 3) akselerasi linear [ax, ay, az] (m/s^2)
    duration: float      # total durasi hasil time-scaling (detik)
    max_speed: float     # puncak kecepatan (m/s)
    max_accel: float     # puncak akselerasi (m/s^2)


def _eval_catmull_rom_segment(
    p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, s: float
) -> np.ndarray:
    """Evaluasi titik pada segmen Catmull-Rom standar untuk s in [0, 1]."""
    s2 = s * s
    s3 = s2 * s
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * s
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * s2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * s3
    )


def _sample_spline_by_u(knots: np.ndarray, u_arr: np.ndarray) -> np.ndarray:
    """
    Evaluasi kurva Catmull-Rom komposit yang diparameterisasi panjang tali (chord-length)
    untuk array parameter u in [0, 1].
    """
    m = len(knots) - 1
    if m == 0:
        return np.repeat(knots[:1], len(u_arr), axis=0)

    # Parameterisasi berbasis jarak antar-knot agar kecepatan spasial merata
    seg_lens = np.linalg.norm(np.diff(knots, axis=0), axis=1)
    seg_lens = np.maximum(seg_lens, 1e-6)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    cum /= cum[-1]

    # Padding phantom endpoints agar kurva mulus di awal & akhir
    p_start = 2.0 * knots[0] - knots[1]
    p_end = 2.0 * knots[-1] - knots[-2]
    ext = np.vstack([p_start, knots, p_end])

    pts = np.zeros((len(u_arr), 3), dtype=float)
    for idx, u in enumerate(u_arr):
        u_c = float(np.clip(u, 0.0, 1.0))
        seg = int(np.searchsorted(cum, u_c, side="right")) - 1
        seg = int(np.clip(seg, 0, m - 1))
        denom = max(cum[seg + 1] - cum[seg], 1e-9)
        s = (u_c - cum[seg]) / denom
        pts[idx] = _eval_catmull_rom_segment(ext[seg], ext[seg + 1], ext[seg + 2], ext[seg + 3], s)
    return pts


def plan_catmull_rom_trajectory(
    waypoints: Sequence[np.ndarray],
    dt: float = 0.01,
    v_max: float = 0.30,
    a_max: float = 0.80,
    min_duration: float = 0.35,
) -> TrajectorySample:
    """
    Hasilkan lintasan Task-Space Catmull-Rom Spline melewati daftar waypoints
    dengan profil waktu quintic (v=0, a=0 di awal & akhir) serta Time-Scaling
    otomatis agar ||v|| <= v_max dan ||a|| <= a_max.
    """
    pts_raw: List[np.ndarray] = [np.asarray(w, dtype=float) for w in waypoints]
    # Hapus waypoint duplikat yang berdekatan (< 0.5 mm)
    filtered = [pts_raw[0]]
    for p in pts_raw[1:]:
        if float(np.linalg.norm(p - filtered[-1])) > 5e-4:
            filtered.append(p)
    knots = np.array(filtered, dtype=float)

    if len(knots) == 1:
        t = np.arange(0.0, min_duration + 0.5 * dt, dt)
        pos = np.repeat(knots, len(t), axis=0)
        zeros = np.zeros_like(pos)
        return TrajectorySample(t=t, pos=pos, vel=zeros, acc=zeros, duration=float(t[-1]), max_speed=0.0, max_accel=0.0)

    # Tahap 1: Evaluasi profil unscaled pada tau in [0, 1] (T_unit = 1.0 s)
    n_probe = 200
    tau_probe = np.linspace(0.0, 1.0, n_probe)
    # Quintic time-law: u(tau) = 10 tau^3 - 15 tau^4 + 6 tau^5  (u'(0)=u'(1)=u''(0)=u''(1)=0)
    u_probe = 10.0 * tau_probe**3 - 15.0 * tau_probe**4 + 6.0 * tau_probe**5
    pos_probe = _sample_spline_by_u(knots, u_probe)

    dtau = 1.0 / (n_probe - 1)
    vel_unit = np.gradient(pos_probe, dtau, axis=0)
    acc_unit = np.gradient(vel_unit, dtau, axis=0)

    v_peak_unit = float(np.max(np.linalg.norm(vel_unit, axis=1)))
    a_peak_unit = float(np.max(np.linalg.norm(acc_unit, axis=1)))

    # Tahap 2: Time-Scaling sesuai batas fisik (v_max, a_max)
    t_v = v_peak_unit / max(v_max, 1e-6)
    t_a = np.sqrt(a_peak_unit / max(a_max, 1e-6))
    duration = float(max(min_duration, t_v, t_a))

    # Tahap 3: Resample pada interval kontrol dt
    n_steps = max(2, int(np.ceil(duration / dt)) + 1)
    t = np.linspace(0.0, duration, n_steps)
    tau = t / duration
    u = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5
    pos = _sample_spline_by_u(knots, u)

    dt_actual = duration / (n_steps - 1)
    vel = np.gradient(pos, dt_actual, axis=0)
    acc = np.gradient(vel, dt_actual, axis=0)

    return TrajectorySample(
        t=t,
        pos=pos,
        vel=vel,
        acc=acc,
        duration=duration,
        max_speed=float(np.max(np.linalg.norm(vel, axis=1))),
        max_accel=float(np.max(np.linalg.norm(acc, axis=1))),
    )

