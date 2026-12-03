"""Discrete unity-feedback step diagram: P controller + accumulator plant."""

import numpy as np

from minilink import P, StepDiagramSystem, StepSystem
from minilink.core import array_module


class DiscreteAccumulator(StepSystem):
    def __init__(self):
        super().__init__(state_dim=1, input_dim=1, output_dim=1, y_dependencies=())
        self.name = "DiscreteAccumulator"
        self.x0 = np.zeros(1)

    def step(self, x, u, k=0, params=None):
        xp = array_module(x, u)
        x = xp.asarray(x, dtype=float).reshape(1)
        u = xp.asarray(u, dtype=float).reshape(1)
        return xp.array([x[0] + u[0]])

    def h(self, x, u, k=0, params=None):
        xp = array_module(x)
        return xp.asarray(x, dtype=float).reshape(1).copy()


closed_loop = StepDiagramSystem()
closed_loop.add_subsystem(P(0.3, ports="reference"), "controller")
closed_loop.add_subsystem(DiscreteAccumulator(), "plant")
closed_loop.add_input_port("r")
closed_loop.connect("input", "r", "controller", "r")
closed_loop.connect("plant", "y", "controller", "y")
closed_loop.connect("controller", "u", "plant", "u")
closed_loop.connect_new_output_port("plant", "y", "y")

closed_loop.plot_diagram()

closed_loop.compute_rollout(n_steps=40, u=np.array([1.0]))
closed_loop.plot_rollout()
