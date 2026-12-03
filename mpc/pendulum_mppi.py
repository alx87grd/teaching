"""MPPI swings the pendulum up: the path-integral planner closed in the loop by the MPC block."""

import jax.numpy as jnp
import numpy as np

from minilink import CostFunction, Pendulum, PlanningProblem
from minilink.control import ModelPredictiveController
from minilink.planning import MPPIPlanner
from minilink.planning.trajectory_optimization.mpc import plot_sampled_futures

HORIZON = 2.0  # MPPI horizon, s (40 periods)
K = 1024  # sampled input sequences per tick
LAMBDA = 0.1  # temperature of the softmin
TORQUE = 4.0  # Nm, below m g l: the pendulum must pump energy

plant = Pendulum()
plant.inputs["u"].lower = np.array([-TORQUE])
plant.inputs["u"].upper = np.array([TORQUE])


# The wrapped angle to upright: 1 + cos(theta) gives the sampler no signal at the bottom
class SwingUpCost(CostFunction):
    def g(self, x, u, t=0.0, params=None):
        theta, dtheta = x
        e = jnp.arctan2(jnp.sin(theta - jnp.pi), jnp.cos(theta - jnp.pi))
        return e**2 + 0.1 * dtheta**2 + 0.001 * u[0] ** 2

    def h(self, x, t=0.0, params=None):
        return 0.0


problem = PlanningProblem(
    plant, cost=SwingUpCost(), horizon=HORIZON, x0=[0.0, 0.0], U=plant.input_box
)
dt = 0.05  # control period, s
sigma = 3.0  # std of the input noise, Nm

planner = MPPIPlanner(problem, dt=dt, n_rollouts=K, temperature=LAMBDA, noise=sigma**2)
print(planner.solve().record)

mpc = ModelPredictiveController(planner, delay=False, verbose=True)
closed_loop = (mpc % dt) @ plant
tf_sim = 6.0  # closed-loop run, s

traj = closed_loop.compute_trajectory(tf=tf_sim, dt=dt)
closed_loop.plot_trajectory()

# The fan of sampled futures at three ticks: the angle against time, the plan in black
fan_ticks = (0, 24, 48)  # ticks whose sampled futures the figure shows
fan_samples = 64  # samples drawn in each fan

plot_sampled_futures(
    traj,
    mpc,
    loop=closed_loop,
    ticks=fan_ticks,
    x_axis="t",
    y_axis=0,
    n_shown=fan_samples,
)
closed_loop.animate(traj)
