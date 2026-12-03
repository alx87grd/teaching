"""UR5 joint impedance with gravity compensation."""

import numpy as np

from minilink.blocks.sources import Step
from minilink.control.robotic import JointImpedance
from minilink.dynamics.catalog.manipulators import UR5Manipulator

STEP_TIME = 1.0
TF = 8.0

q0 = np.array([0.0, -np.pi / 2, 0.0, -np.pi / 2, 0.0, 0.0])
q1 = np.array([1.35, -1.2, 1.55, -1.4, 0.35, 0.25])

plant = UR5Manipulator()
plant.x0 = plant.q2x(q0, np.zeros(6))
ref = Step(initial_value=q0, final_value=q1, step_time=STEP_TIME)

ctl = JointImpedance(plant, gravity_comp=True)
ctl.params["Kp"] = np.array([10.0, 60.0, 20.0, 0.5, 0.1, 0.003])
ctl.params["Kd"] = np.array([3.0, 25.0, 8.0, 0.2, 0.05, 0.003])

closed_loop = ref >> ctl @ plant  # the arm's y is its state [q; dq]
closed_loop.plot_diagram()
closed_loop.compute_trajectory(tf=TF, n_samples=240, backend="jax")
closed_loop.plot_trajectory()
closed_loop.animate(renderer="meshcat", is_3d=True)
