"""Pendulum regulation by sliding-mode control, closed in continuous time."""

import numpy as np

from minilink import Pendulum, SlidingMode, Step

plant = Pendulum(length=1.0, mass=1.0)
model = Pendulum(length=1.0, mass=0.5)
plant.x0 = np.array([1.0, 0.0])

ref = Step(
    initial_value=np.array([np.pi, 0.0]),
    final_value=np.array([0.0, 0.0]),
    step_time=0.5,
)

ctl = SlidingMode(model, lam=20.0, gain=8.0, nab=0.15)
ctl.plot_control_law()  # switching surface over (q, dq)

closed_loop = ref >> ctl @ plant  # the plant's y is its state [q; dq]

closed_loop.plot_diagram()
# discontinuous loop: the automatic grid uses Euler with a small dt (see DESIGN)
traj = closed_loop.compute_trajectory(tf=10.0)
# traj = closed_loop.compute_trajectory(tf=10.0, dt=0.01, solver="euler")
closed_loop.plot_trajectory()
closed_loop.animate()
