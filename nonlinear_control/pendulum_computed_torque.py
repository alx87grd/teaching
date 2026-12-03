"""Pendulum regulation by computed torque."""

import numpy as np

from minilink import ComputedTorque, Pendulum, Step

plant = Pendulum()
plant.x0 = np.array([np.pi + 0.25, 0.0])

ref = Step(
    initial_value=np.array([0.0, 0.0]),
    final_value=np.array([np.pi, 0.0]),
    step_time=0.0,
)

ctl = ComputedTorque(plant, Kp=[25.0], Kd=[8.0])
ctl.plot_control_law()  # τ over (q, dq)

closed_loop = ref >> ctl @ plant

closed_loop.plot_diagram()
closed_loop.compute_trajectory(tf=8.0)
closed_loop.plot_trajectory()
closed_loop.animate()
