"""Two-link arm tracking a reference by computed torque."""

import numpy as np

from minilink import ComputedTorque, Step, TwoLinkManipulator

p0 = np.array([0.5, 0.5])
p1 = np.array([-0.5, 0.5])
STEP_TIME = 4.0
TF = 12.0

plant = TwoLinkManipulator()
plant.x0 = np.zeros(4)

q0 = plant.inverse_kinematics(p0)
q1 = plant.inverse_kinematics(p1)

ref = Step(initial_value=q0, final_value=q1, step_time=STEP_TIME)

ctl = ComputedTorque(plant, tracking_ref=False, Kp=[20.0, 20.0], Kd=[10.0, 10.0])
ctl.plot_control_law()  # τ1 over (q0, dq0)

closed_loop = ref >> ctl @ plant

closed_loop.plot_diagram()
closed_loop.compute_trajectory(tf=TF)
closed_loop.plot_trajectory()
closed_loop.plot_trajectory(signals=((ref, "y"), (plant, "p")))
closed_loop.animate()
