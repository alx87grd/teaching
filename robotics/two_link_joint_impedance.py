"""Two-link arm driven by a joint-space impedance."""

import numpy as np

from minilink import JointImpedance, Step, TwoLinkManipulator

p0 = np.array([0.5, 0.5])
p1 = np.array([-0.5, 0.5])
STEP_TIME = 4.0
TF = 12.0

plant = TwoLinkManipulator()
plant.x0 = np.zeros(4)

q0 = plant.inverse_kinematics(p0)
q1 = plant.inverse_kinematics(p1)

ref = Step(initial_value=q0, final_value=q1, step_time=STEP_TIME)

ctl = JointImpedance(plant, gravity_comp=False, Kp=[20.0, 20.0], Kd=[5.0, 5.0])
ctl.plot_control_law()  # Kp·e + Kd·de plane (first joint)

closed_loop = ref >> ctl @ plant  # the arm's y is its state [q; dq]

closed_loop.plot_diagram()
closed_loop.compute_trajectory(tf=TF)
closed_loop.plot_trajectory()
closed_loop.plot_trajectory(signals=((ref, "y"), (plant, "p")))
closed_loop.animate()
