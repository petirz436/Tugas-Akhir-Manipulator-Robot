"""
Modul Fase 5 (v2): Industrial Continuous Conveyor Tracking & 20-Cube RGBY Sorting FSM
- Konveyor berjalan NONSTOP (continuous moving belt) seperti lini sortir industri nyata
- 20 kotak 5x5x5 cm (5 Red, 5 Green, 5 Blue, 5 Yellow) di-randomize tiap mulai sesi
- Kotak Kuning (YELLOW) diloskan oleh robot sehingga jatuh ke bak ujung konveyor (bin_yellow)
- Dynamic Conveyor Tracking (Predictive Intercept): saat turun & menjepit, TCP bergerak
  mengikuti kecepatan sabuk konveyor (v_relatif = 0) lalu transfer cepat via Catmull-Rom Spline
  ke 5 slot penempatan rapi di dalam keranjang R/G/B (ukuran 2x lebih besar).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import mujoco
import numpy as np

from vision import DetectedObject, OverheadColorDetector
from kinematics import TaskSpaceIKSolver, top_down_rotation
from planning import TaskSpacePathPlanner, TrajectorySample, plan_catmull_rom_trajectory


BIN_DROP_XY: Dict[str, Tuple[float, float]] = {
    "RED": (0.36, 0.04),
    "GREEN": (0.26, -0.22),
    "BLUE": (0.00, -0.35),
    "YELLOW": (0.57, 0.30),
}

# 10 slot penempatan rapi (2 lapis x 5 slot) di dalam keranjang 20x20 cm
BASKET_SLOTS: List[Tuple[float, float, float]] = [
    (-0.044, -0.044, 0.090),
    ( 0.044, -0.044, 0.090),
    (-0.044,  0.044, 0.090),
    ( 0.044,  0.044, 0.090),
    ( 0.000,  0.000, 0.090),
    (-0.044, -0.044, 0.142),
    ( 0.044, -0.044, 0.142),
    (-0.044,  0.044, 0.142),
    ( 0.044,  0.044, 0.142),
    ( 0.000,  0.000, 0.142),
]


@dataclass
class SimulationLog:
    t: List[float] = field(default_factory=list)
    state: List[str] = field(default_factory=list)
    tcp_target: List[np.ndarray] = field(default_factory=list)
    tcp_actual: List[np.ndarray] = field(default_factory=list)
    ik_pos_err: List[float] = field(default_factory=list)
    gripper_cmd: List[float] = field(default_factory=list)
    events: List[str] = field(default_factory=list)


class SortingFSM:
    """Kontroler FSM Konveyor Nonstop + Dynamic Tracking untuk 20 kotak RGBY."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        control_dt: float = 0.01,
        belt_speed: float = 0.0900,
        spawn_interval: float = 5.5,
        seed: Optional[int] = None,
        verbose: bool = True,
    ) -> None:
        self.model = model
        self.data = data
        self.control_dt = control_dt
        self.belt_speed = belt_speed
        self.spawn_interval = spawn_interval
        self.verbose = verbose

        # Resolusi 320x240 (4x lebih ringan di CPU/GPU) + area tangkap luas (-0.24 .. +0.18 m)
        self.detector = OverheadColorDetector(
            model, camera_name="overhead_cam", width=320, height=240, pick_x_range=(-0.24, 0.18)
        )
        self.ik = TaskSpaceIKSolver(model)
        self.planner = TaskSpacePathPlanner(model, data, obstacle_geom_name="obstacle_wall", safety_margin=0.052)

        self.tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
        self.r_down = top_down_rotation(0.0)
        self.ready_pos = np.array([0.00, 0.22, 0.30], dtype=float)

        # Kumpulkan semua kotak (10 per warna = 40 kotak RGBY) dan acak urutannya tiap sesi
        self.all_cubes: List[Tuple[str, str, int, int, int]] = []
        for color in ("RED", "GREEN", "BLUE", "YELLOW"):
            prefix = f"cube_{color.lower()}_"
            for i in range(10):
                bname = f"{prefix}{i}"
                bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
                if bid >= 0:
                    jid = model.body_jntadr[bid]
                    qpos_adr = int(model.jnt_qposadr[jid])
                    dof_adr = int(model.jnt_dofadr[jid])
                    self.all_cubes.append((bname, color, bid, qpos_adr, dof_adr))

        # Randomizer anti-kuning-berurutan: tidak boleh ada YELLOW setelah YELLOW (minimal jeda 1 warna RGB)
        rng = np.random.default_rng(seed)
        rgb_cubes = [c for c in self.all_cubes if c[1] != "YELLOW"]
        yel_cubes = [c for c in self.all_cubes if c[1] == "YELLOW"]
        rgb_cubes = [rgb_cubes[i] for i in rng.permutation(len(rgb_cubes))]
        yel_cubes = [yel_cubes[i] for i in rng.permutation(len(yel_cubes))]

        # Sisipkan tiap kotak YELLOW ke celah (gap) berbeda di antara 30 kotak RGB (dijamin bebas 'YY')
        gaps = sorted(rng.choice(len(rgb_cubes) + 1, size=len(yel_cubes), replace=False).tolist())
        self.spawn_queue = []
        y_ptr = 0
        for g_idx in range(len(rgb_cubes) + 1):
            if y_ptr < len(gaps) and gaps[y_ptr] == g_idx:
                self.spawn_queue.append(yel_cubes[y_ptr])
                y_ptr += 1
            if g_idx < len(rgb_cubes):
                self.spawn_queue.append(rgb_cubes[g_idx])
        self.spawned_count = 0
        self.last_spawn_time = -999.0

        # Parameter gripper (0.0 = terbuka 6.8cm, 0.019 = firm compliant PD force-closure 5cm)
        self.grip_open = 0.0
        self.grip_close = 0.019
        self.gripper_cmd = self.grip_open

        # State internal FSM & Dynamic Tracking
        self.state = "SCAN_CONVEYOR"
        self.on_belt_count = 0
        self.current_traj: Optional[TrajectorySample] = None
        self.traj_idx = 0
        self.next_state_after_traj = "SCAN_CONVEYOR"
        self.phase_t = 0.0
        self.phase_dur = 0.0

        self.track_color = ""
        self.track_x0 = 0.0
        self.track_y = 0.30
        self.track_z = 0.105
        self.track_t0 = 0.0
        self.track_start_tcp = self.ready_pos.copy()
        self.active_drop_xyz = (0.36, 0.04, 0.090)

        self.sorted_counts: Dict[str, int] = {"RED": 0, "GREEN": 0, "BLUE": 0}
        self.yellow_seen_times: List[float] = []
        self.last_vision_poll = -1.0
        self.vision_callback = None
        self.vision_shot_idx = 0

        self.q_target = np.zeros(6, dtype=float)
        self.last_tcp_target = self.ready_pos.copy()
        self.last_ik_err = 0.0
        self.log = SimulationLog()

        # Inisialisasi pose awal robot di ready_pos dengan seed elbow-up dari grasp_pick
        seed_grasp = self.ik.solve(np.array([0.00, 0.30, 0.105]), target_rot=self.r_down).q
        res = self.ik.solve(self.ready_pos, target_rot=self.r_down, q_init=seed_grasp, use_multistart=False)
        self.q_target = res.q.copy()
        self.data.qpos[self.ik.qpos_idx] = self.q_target
        self.data.ctrl[:6] = self.q_target
        self.data.ctrl[6:8] = self.grip_open
        mujoco.mj_forward(self.model, self.data)

        seq_str = "".join(c[1][0] for c in self.spawn_queue)
        self._log_event(f"Urutan acak {len(self.spawn_queue)} kotak sesi ini (v_belt={self.belt_speed:.3f}m/s): {seq_str}")

    def close(self) -> None:
        self.detector.close()

    def _log_event(self, msg: str) -> None:
        line = f"[t={self.data.time:6.2f}s | {self.state}] {msg}"
        self.log.events.append(line)
        if self.verbose:
            print(line)

    def _start_trajectory(self, traj: TrajectorySample, next_state: str) -> None:
        self.current_traj = traj
        self.traj_idx = 0
        self.next_state_after_traj = next_state
        self.state = "FOLLOW_TRAJ"

    def spawn_next_if_ready(self) -> None:
        """Spawn kotak berikutnya dari antrean acak ke ujung kiri konveyor (-0.36, 0.30, 0.106)."""
        if self.spawn_queue and (self.data.time - self.last_spawn_time) >= self.spawn_interval:
            entry_clear = True
            # Cek apakah zona masuk sabuk kosong untuk spawn kotak berikutnya
            for _, _, bid, _, _ in self.all_cubes:
                pos = self.data.xpos[bid]
                if abs(pos[1] - 0.30) < 0.08 and -0.45 < pos[0] < -0.22 and pos[2] > 0.07:
                    entry_clear = False
                    break
            if entry_clear:
                bname, color, bid, qpos_adr, dof_adr = self.spawn_queue.pop(0)
                self.data.qpos[qpos_adr : qpos_adr + 3] = [-0.36, 0.30, 0.106]
                self.data.qpos[qpos_adr + 3 : qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
                self.data.qvel[dof_adr : dof_adr + 6] = [self.belt_speed, 0.0, 0.0, 0.0, 0.0, 0.0]
                self.spawned_count += 1
                self.last_spawn_time = float(self.data.time)

    def apply_conveyor_velocity(self) -> None:
        """
        Dipanggil pada SETIAP physics substep (2 ms) agar kecepatan kotak di sabuk
        tepat sebesar belt_speed (0 mm drift terhadap prediksi dynamic intercept),
        kecuali kotak yang sedang dijepit oleh 2-Finger Gripper.
        """
        cur_tcp = self.data.site_xpos[self.tcp_id]
        on_belt = 0
        for _, _, bid, _, dof_adr in self.all_cubes:
            pos = self.data.xpos[bid]
            if abs(pos[1] - 0.30) < 0.075 and 0.085 < pos[2] < 0.122 and -0.42 <= pos[0] <= 0.445:
                on_belt += 1
                being_grasped = (self.gripper_cmd > 0.01) and (float(np.linalg.norm(pos - cur_tcp)) < 0.045)
                if being_grasped:
                    continue
                if pos[0] < 0.405:
                    self.data.qvel[dof_adr] = self.belt_speed
                    self.data.qvel[dof_adr + 1] = 0.0
                    self.data.qvel[dof_adr + 3 : dof_adr + 6] = 0.0
                else:
                    self.data.qvel[dof_adr] = max(self.data.qvel[dof_adr], 0.24)
        self.on_belt_count = on_belt

    def _track_tcp(self, target_pos: np.ndarray) -> None:
        res = self.ik.solve(
            target_pos,
            target_rot=self.r_down,
            q_init=self.q_target,
            max_iter=40,
            pos_tol=1e-3,
            rot_tol=2e-2,
            use_multistart=False,
        )
        self.q_target = res.q
        self.last_tcp_target = target_pos.copy()
        self.last_ik_err = res.pos_err

    def _predicted_cube_x(self) -> float:
        return self.track_x0 + self.belt_speed * (float(self.data.time) - self.track_t0)

    def step_control(self) -> bool:
        """
        Eksekusi 1 siklus kontrol (control_dt = 0.01 s).
        Konveyor berjalan NONSTOP pada setiap substep fisika.
        """
        self.spawn_next_if_ready()
        on_belt_count = self.on_belt_count
        cur_tcp = self.data.site_xpos[self.tcp_id].copy()

        if self.state == "FOLLOW_TRAJ":
            assert self.current_traj is not None
            if self.traj_idx < len(self.current_traj.pos):
                self._track_tcp(self.current_traj.pos[self.traj_idx])
                self.traj_idx += 1
            else:
                self.state = self.next_state_after_traj

        elif self.state == "SCAN_CONVEYOR":
            self.gripper_cmd = self.grip_open
            # Cek kondisi selesai: semua kotak sudah di-spawn dan tidak ada lagi di sabuk
            if not self.spawn_queue and on_belt_count == 0:
                self._log_event(f"Seluruh {len(self.all_cubes)} kotak selesai diproses!")
                self.state = "DONE"
            elif (self.data.time - self.last_vision_poll) >= 0.09:
                self.last_vision_poll = float(self.data.time)
                detections, rgb_img = self.detector.detect(self.data)

                pickables = [d for d in detections if d.in_pick_zone and d.color in ("RED", "GREEN", "BLUE")]
                yellows = [d for d in detections if d.in_pick_zone and d.color == "YELLOW"]

                if yellows and (not self.yellow_seen_times or (self.data.time - self.yellow_seen_times[-1]) > 2.0):
                    self.yellow_seen_times.append(float(self.data.time))
                    self._log_event(
                        f"Vision deteksi [YELLOW] di x={yellows[0].world_pos[0]:.3f}m -> DI-LOSKAN ke bak ujung konveyor!"
                    )
                    if self.vision_callback is not None:
                        self.vision_shot_idx += 1
                        self.vision_callback(rgb_img, detections, self.detector.get_conveyor_roi_px(self.data), self.vision_shot_idx)

                if pickables:
                    target = pickables[0]
                    self.track_color = target.color
                    self.track_x0 = float(target.world_pos[0])
                    self.track_y = float(target.world_pos[1])
                    self.track_z = float(target.world_pos[2])
                    self.track_t0 = float(self.data.time)
                    self.track_start_tcp = cur_tcp.copy()

                    # Pilih slot drop ke-i (2 lapis x 5 slot = 10 slot rapi) di dalam keranjang
                    slot_idx = min(self.sorted_counts[self.track_color], len(BASKET_SLOTS) - 1)
                    bx, by = BIN_DROP_XY[self.track_color]
                    dx, dy, dz = BASKET_SLOTS[slot_idx]
                    self.active_drop_xyz = (bx + dx, by + dy, dz)

                    self._log_event(
                        f"Vision INTERCEPT [{self.track_color} #{slot_idx+1}] x0={self.track_x0:.3f}m -> bin_{self.track_color.lower()}"
                    )
                    if self.vision_callback is not None:
                        self.vision_shot_idx += 1
                        self.vision_callback(rgb_img, detections, self.detector.get_conveyor_roi_px(self.data), self.vision_shot_idx)

                    self.phase_t = 0.0
                    self.phase_dur = 0.34
                    self.state = "TRACK_PRE_GRASP"

        elif self.state == "TRACK_PRE_GRASP":
            self.phase_t += self.control_dt
            tau = min(1.0, self.phase_t / self.phase_dur)
            s = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5
            x_now = self._predicted_cube_x()
            p_goal = np.array([x_now, self.track_y, self.track_z + 0.085], dtype=float)
            p_des = (1.0 - s) * self.track_start_tcp + s * p_goal
            self._track_tcp(p_des)
            if tau >= 1.0:
                self.phase_t = 0.0
                self.phase_dur = 0.30
                self.state = "TRACK_DESCEND"

        elif self.state == "TRACK_DESCEND":
            self.phase_t += self.control_dt
            tau = min(1.0, self.phase_t / self.phase_dur)
            s = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5
            x_now = self._predicted_cube_x()
            z_now = (1.0 - s) * (self.track_z + 0.085) + s * self.track_z
            self._track_tcp(np.array([x_now, self.track_y, z_now], dtype=float))
            if tau >= 1.0:
                self.gripper_cmd = self.grip_close
                self.phase_t = 0.0
                self.phase_dur = 0.20
                self.state = "TRACK_CLOSE"

        elif self.state == "TRACK_CLOSE":
            self.phase_t += self.control_dt
            x_now = self._predicted_cube_x()
            self._track_tcp(np.array([x_now, self.track_y, self.track_z], dtype=float))
            if self.phase_t >= self.phase_dur:
                self.state = "MOVE_LIFT"

        elif self.state == "MOVE_LIFT":
            lift_pos = cur_tcp + np.array([0.0, 0.0, 0.105])
            traj = plan_catmull_rom_trajectory([cur_tcp, lift_pos], dt=self.control_dt, v_max=0.95, a_max=4.20, min_duration=0.14)
            self._start_trajectory(traj, "MOVE_TRANSFER")

        elif self.state == "MOVE_TRANSFER":
            dx_bin, dy_bin, dz_bin = self.active_drop_xyz
            bin_pre = np.array([dx_bin, dy_bin, max(0.22, dz_bin + 0.08)], dtype=float)
            traj_transfer, wpts, is_free = self.planner.plan_transfer(
                cur_tcp, bin_pre, dt=self.control_dt, v_max=1.25, a_max=5.40
            )
            self._start_trajectory(traj_transfer, "MOVE_PLACE")

        elif self.state == "MOVE_PLACE":
            dx_bin, dy_bin, dz_bin = self.active_drop_xyz
            drop_pos = np.array([dx_bin, dy_bin, dz_bin], dtype=float)
            traj = plan_catmull_rom_trajectory([cur_tcp, drop_pos], dt=self.control_dt, v_max=0.95, a_max=4.20, min_duration=0.14)
            self._start_trajectory(traj, "OPEN_GRIPPER")

        elif self.state == "OPEN_GRIPPER":
            self.gripper_cmd = self.grip_open
            self.sorted_counts[self.track_color] += 1
            self.phase_t = 0.0
            self.phase_dur = 0.12
            self.state = "WAIT_RELEASE"

        elif self.state == "WAIT_RELEASE":
            self.phase_t += self.control_dt
            if self.phase_t >= self.phase_dur:
                self.state = "RETREAT_UP"

        elif self.state == "RETREAT_UP":
            dx_bin, dy_bin, dz_bin = self.active_drop_xyz
            retreat_up = np.array([dx_bin, dy_bin, max(0.24, dz_bin + 0.10)], dtype=float)
            traj = plan_catmull_rom_trajectory([cur_tcp, retreat_up], dt=self.control_dt, v_max=1.10, a_max=4.80, min_duration=0.12)
            self._start_trajectory(traj, "RETREAT_READY")

        elif self.state == "RETREAT_READY":
            traj_ret, _, _ = self.planner.plan_transfer(cur_tcp, self.ready_pos, dt=self.control_dt, v_max=1.35, a_max=6.00)
            self._start_trajectory(traj_ret, "SCAN_CONVEYOR")

        # Terapkan kontrol aktuator (6 sendi lengan + 2 jari gripper)
        self.data.ctrl[:6] = self.q_target
        self.data.ctrl[6] = self.gripper_cmd
        self.data.ctrl[7] = self.gripper_cmd

        # Catat log evaluasi
        self.log.t.append(float(self.data.time))
        self.log.state.append(self.state)
        self.log.tcp_target.append(self.last_tcp_target.copy())
        self.log.tcp_actual.append(cur_tcp)
        self.log.ik_pos_err.append(float(self.last_ik_err))
        self.log.gripper_cmd.append(float(self.gripper_cmd))

        return self.state == "DONE"
