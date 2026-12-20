"""
Modul Fase 3: Task-Space Kinematics (FK, Jacobian 6x6, & DLS Numerical IK 6-DOF)
- Forward Kinematics site 'tcp'
- Jacobian Geometri 6x6 (posisi + orientasi)
- Damped Least-Squares (DLS / Levenberg-Marquardt) Numerical IK dengan joint-limit clamping
  Referensi:
    - Buss (2004), "Introduction to Inverse Kinematics with Jacobian Transpose,
      Pseudoinverse and Damped Least Squares Methods"
    - Siciliano et al. (2009), "Robotics: Modelling, Planning and Control"
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple
import mujoco
import numpy as np


def top_down_rotation(yaw: float = 0.0) -> np.ndarray:
    """
    Matriks rotasi 3x3 target untuk orientasi gripper tegak lurus ke bawah (top-down grasp).
    Sumbu +Z lokal TCP sejajar dengan [0, 0, -1] (mengarah ke bawah) di frame dunia.
    """
    c = float(np.cos(yaw))
    s = float(np.sin(yaw))
    return np.array([
        [c,  s,  0.0],
        [s, -c,  0.0],
        [0.0, 0.0, -1.0],
    ], dtype=float)


def rotation_error_vec(rot_des: np.ndarray, rot_cur: np.ndarray) -> np.ndarray:
    """
    Hitung vektor error orientasi 3D (axis-angle dalam rad) di world frame
    dari rot_cur menuju rot_des menggunakan formula kuaternion MuJoCo.
    """
    q_des = np.zeros(4, dtype=float)
    q_cur = np.zeros(4, dtype=float)
    mujoco.mju_mat2Quat(q_des, rot_des.reshape(-1))
    mujoco.mju_mat2Quat(q_cur, rot_cur.reshape(-1))

    # mju_subQuat(res, qa, qb) mengembalikan kecepatan rotasi di frame qb;
    # kita ubah ke world frame dengan rot_cur @ err_local
    err_local = np.zeros(3, dtype=float)
    mujoco.mju_subQuat(err_local, q_des, q_cur)
    return rot_cur @ err_local


@dataclass
class IKResult:
    q: np.ndarray          # solusi 6 sudut sendi [j1..j6] (rad)
    pos_err: float         # error posisi Euclidean (meter)
    rot_err: float         # error orientasi (radian)
    iterations: int
    converged: bool


class TaskSpaceIKSolver:
    """Solver Damped Least-Squares (DLS) Numerical IK 6-DOF untuk manipulator di MuJoCo."""

    def __init__(
        self,
        model: mujoco.MjModel,
        joint_names: Sequence[str] = ("j1", "j2", "j3", "j4", "j5", "j6"),
        tcp_site_name: str = "tcp",
    ) -> None:
        self.model = model
        self.ik_data = mujoco.MjData(model)
        self.joint_names = list(joint_names)

        self.tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, tcp_site_name)
        if self.tcp_id < 0:
            raise ValueError(f"Site '{tcp_site_name}' tidak ditemukan di model MJCF.")

        self.qpos_idx = []
        self.dof_idx = []
        self.q_min = []
        self.q_max = []
        for jname in self.joint_names:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid < 0:
                raise ValueError(f"Joint '{jname}' tidak ditemukan di model MJCF.")
            self.qpos_idx.append(int(model.jnt_qposadr[jid]))
            self.dof_idx.append(int(model.jnt_dofadr[jid]))
            self.q_min.append(float(model.jnt_range[jid, 0]))
            self.q_max.append(float(model.jnt_range[jid, 1]))

        self.qpos_idx = np.array(self.qpos_idx, dtype=int)
        self.dof_idx = np.array(self.dof_idx, dtype=int)
        self.q_min = np.array(self.q_min, dtype=float)
        self.q_max = np.array(self.q_max, dtype=float)

        self._jacp = np.zeros((3, model.nv), dtype=float)
        self._jacr = np.zeros((3, model.nv), dtype=float)

    def forward_kinematics(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Hitung Forward Kinematics (pos 3D, rot 3x3) untuk konfigurasi sendi q."""
        self.ik_data.qpos[self.qpos_idx] = q
        mujoco.mj_kinematics(self.model, self.ik_data)
        pos = self.ik_data.site_xpos[self.tcp_id].copy()
        rot = self.ik_data.site_xmat[self.tcp_id].reshape(3, 3).copy()
        return pos, rot

    def jacobian(self, q: np.ndarray) -> np.ndarray:
        """Hitung Jacobian Geometri 6x6 [Jp; Jr] pada site TCP untuk konfigurasi q."""
        self.ik_data.qpos[self.qpos_idx] = q
        mujoco.mj_kinematics(self.model, self.ik_data)
        mujoco.mj_comPos(self.model, self.ik_data)
        mujoco.mj_jacSite(self.model, self.ik_data, self._jacp, self._jacr, self.tcp_id)
        return np.vstack([self._jacp[:, self.dof_idx], self._jacr[:, self.dof_idx]])

    def _solve_from_seed(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        q_seed: np.ndarray,
        max_iter: int,
        pos_tol: float,
        rot_tol: float,
        damping: float,
        step_scale: float,
        max_dq: float,
        rot_weight: float,
    ) -> IKResult:
        q = np.clip(np.array(q_seed, dtype=float), self.q_min, self.q_max)
        eye6 = np.eye(6, dtype=float)
        w = np.array([1.0, 1.0, 1.0, rot_weight, rot_weight, rot_weight], dtype=float)

        pos_err = float("inf")
        rot_err = float("inf")

        for it in range(1, max_iter + 1):
            cur_pos, cur_rot = self.forward_kinematics(q)
            e_pos = target_pos - cur_pos
            e_rot = rotation_error_vec(target_rot, cur_rot)

            pos_err = float(np.linalg.norm(e_pos))
            rot_err = float(np.linalg.norm(e_rot))

            if pos_err <= pos_tol and rot_err <= rot_tol:
                return IKResult(q=q, pos_err=pos_err, rot_err=rot_err, iterations=it, converged=True)

            J = self.jacobian(q)
            Jw = w[:, None] * J
            ew = w * np.concatenate([e_pos, e_rot])

            # Damped Least-Squares: dq = Jw^T (Jw Jw^T + lambda^2 I)^-1 ew
            A = Jw @ Jw.T + (damping ** 2) * eye6
            dq = Jw.T @ np.linalg.solve(A, ew)

            dq_norm = float(np.linalg.norm(dq))
            if dq_norm > max_dq:
                dq = dq * (max_dq / dq_norm)

            q = np.clip(q + step_scale * dq, self.q_min, self.q_max)

        cur_pos, cur_rot = self.forward_kinematics(q)
        pos_err = float(np.linalg.norm(target_pos - cur_pos))
        rot_err = float(np.linalg.norm(rotation_error_vec(target_rot, cur_rot)))
        return IKResult(
            q=q,
            pos_err=pos_err,
            rot_err=rot_err,
            iterations=max_iter,
            converged=(pos_err <= pos_tol and rot_err <= rot_tol),
        )

    def solve(
        self,
        target_pos: np.ndarray,
        target_rot: Optional[np.ndarray] = None,
        q_init: Optional[np.ndarray] = None,
        max_iter: int = 120,
        pos_tol: float = 1e-3,
        rot_tol: float = 2e-2,
        damping: float = 0.03,
        step_scale: float = 0.8,
        max_dq: float = 0.25,
        rot_weight: float = 0.35,
        use_multistart: bool = True,
    ) -> IKResult:
        """
        Selesaikan 6-DOF DLS Numerical IK menuju (target_pos, target_rot).
        Jika target_rot=None, default memakai orientasi top-down (gripper tegak lurus ke bawah).
        """
        target_pos = np.asarray(target_pos, dtype=float)
        if target_rot is None:
            target_rot = top_down_rotation(0.0)

        if q_init is None:
            yaw_hint = float(np.arctan2(target_pos[1], target_pos[0]))
            q_init = np.array([yaw_hint, -0.5, -0.8, -0.3, 0.0, 0.0], dtype=float)

        best = self._solve_from_seed(
            target_pos, target_rot, q_init,
            max_iter, pos_tol, rot_tol, damping, step_scale, max_dq, rot_weight
        )
        if best.converged or not use_multistart:
            return best

        # Multi-start fallback jika seed awal terjebak local minimum / batas sendi
        yaw_hint = float(np.arctan2(target_pos[1], target_pos[0]))
        candidate_seeds = [
            np.array([yaw_hint, -0.4, -0.9, -0.3, 0.0, 0.0]),
            np.array([yaw_hint,  0.4,  0.9,  0.3, 0.0, 0.0]),
            np.array([yaw_hint - 1.57, -0.5, -0.7, -0.4, 0.0, 0.0]),
            np.array([yaw_hint + 1.57, -0.5, -0.7, -0.4, 0.0, 0.0]),
            np.array([0.0, -0.6, -0.9, -0.5, 0.0, 0.0]),
        ]
        for seed in candidate_seeds:
            res = self._solve_from_seed(
                target_pos, target_rot, seed,
                max_iter, pos_tol, rot_tol, damping, step_scale, max_dq, rot_weight
            )
            if (res.pos_err + 0.1 * res.rot_err) < (best.pos_err + 0.1 * best.rot_err):
                best = res
            if best.converged:
                break
        return best

