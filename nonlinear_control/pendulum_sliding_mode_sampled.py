"""Pendulum regulation by a sliding-mode law sampled on its own clock."""

import numpy as np

from minilink import Pendulum, SlidingMode

TF = 5.0  # [s]
TS = 0.05  # [s] the law's sample period

plant = Pendulum(length=1.0, mass=1.0)
plant.x0 = np.array([np.pi + 0.25, 0.0])

smc_params = {"lam": 2.0, "gain": 8.0, "nab": 0.15}
x_ref = np.array([0.0, 0.0])  # hanging, at rest

ctl = SlidingMode(plant, **smc_params)
ctl.inputs["r"].nominal_value = x_ref

# The law on its clock, the plant integrated in substeps between samples
closed_loop = (ctl % TS) @ plant
closed_loop.plot_diagram()
closed_loop.compute_trajectory(tf=TF, dt=0.001)  # [s] the plant's substep

closed_loop.plot_trajectory(signals=("plant:u",))
closed_loop.animate()
