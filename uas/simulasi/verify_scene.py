#!/usr/bin/env python3
"""
Verifikasi Scene MuJoCo (Fase 1):
- Memastikan scene.xml (robot_gripper.xml + workcell.xml) termuat tanpa error
- Mencetak daftar joint, actuator, camera, dan posisi awal TCP & item RGB
- Merender preview kamera overview & overhead_cam ke uas/simulasi/outputs/
"""
import os
import mujoco
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCENE_PATH = os.path.join(os.path.dirname(__file__), "models", "scene.xml")
OUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    model = mujoco.MjModel.from_xml_path(SCENE_PATH)
    data = mujoco.MjData(model)

    # Set pose awal yang rapi agar tidak menabrak konveyor
    q_init = np.array([0.0, -0.35, 0.70, -0.35, 0.0, 0.0, 0.0, 0.0])
    data.ctrl[:] = q_init
    for i in range(6):
        data.qpos[i] = q_init[i]
    mujoco.mj_forward(model, data)

    # Jalankan 250 step (0.5 detik) untuk cek stabilitas fisika (kotak di konveyor)
    for _ in range(250):
        mujoco.mj_step(model, data)

    print(f"Model loaded OK: nq={model.nq}, nv={model.nv}, nu={model.nu}, ncam={model.ncam}")
    tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
    print("TCP initial pos:", np.round(data.site_xpos[tcp_id], 4))
    for name in ["cube_red", "cube_green", "cube_blue"]:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        print(f"  {name} pos: {np.round(data.xpos[bid], 4)}")

    # Render preview kamera overview & overhead_cam
    try:
        renderer = mujoco.Renderer(model, height=480, width=640)
        for cam in ["overview_cam", "overhead_cam"]:
            renderer.update_scene(data, camera=cam)
            img = renderer.render()
            out_path = os.path.join(OUT_DIR, f"preview_{cam}.png")
            plt.imsave(out_path, img)
            print(f"Saved preview: {out_path}")
        renderer.close()
    except Exception as e:
        print(f"Offscreen render skipped/failed: {e}")


if __name__ == "__main__":
    main()

