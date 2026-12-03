"""Two-link arm: kinematic control of the end effector."""

import numpy as np

from minilink import KinematicManipulator, Source, TwoLinkManipulator
from minilink.control import TaskKinematic

p_d = np.array([0.5, 0.5])

plant = KinematicManipulator.from_manipulator(TwoLinkManipulator())
plant.x0 = np.array([-0.5, 0.2])

ref = Source(2)
ref.params["value"] = p_d

ctl = TaskKinematic(plant, Kp=[1.0, 1.0])

closed_loop = ref >> ctl @ plant

closed_loop.plot_diagram()
closed_loop.compute_trajectory(tf=8.0)
closed_loop.plot_trajectory()
closed_loop.plot_trajectory(signals=((ref, "y"), (plant, "p")))
closed_loop.animate()
