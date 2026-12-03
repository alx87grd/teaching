"""UR5 end-effector impedance with gravity compensation."""

import numpy as np

from minilink.blocks.sources import Step
from minilink.control.robotic import TaskImpedance
from minilink.dynamics.catalog.manipulators import UR5Manipulator

STEP_TIME = 1.0
TF = 6.0

p0 = np.array([-0.5, -0.0, 0.5])
p1 = np.array([0.0, 0.5, 0.5])
q_guess = np.array([0.0, -1.0, 1.2, -1.4, 0.0, 0.0])

plant = UR5Manipulator()
q0 = plant.inverse_kinematics(p0, q_guess=q_guess)
plant.x0 = plant.q2x(q0, np.zeros(6))

ref = Step(initial_value=p0, final_value=p1, step_time=STEP_TIME)

ctl = TaskImpedance(plant, gravity_comp=True, show_task_force=True)
ctl.params["Kp"] = np.array([200.0, 200.0, 200.0])
ctl.params["Kd"] = np.array([40.0, 40.0, 40.0])
ctl.task_force_scale = 0.005

closed_loop = ref >> ctl @ plant
closed_loop.plot_diagram()
closed_loop.compute_trajectory(tf=TF, n_samples=180, backend="jax")
# closed_loop.plot_trajectory()
closed_loop.plot_trajectory(signals=((ref, "y"), (plant, "p")))

closed_loop.animate(renderer="meshcat")
# closed_loop.animate(is_3d=True)
