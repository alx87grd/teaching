"""Dual-rate MPC on the bicycle: the plan solved every MPC_DT, followed every DT_BROADCAST."""

import numpy as np

from minilink import BicycleDynRate
from minilink.control import ModelPredictiveController, PlanFollower
from minilink.core.backends import configure_jax
from minilink.core.costs import QuadraticCost
from minilink.planning.problems import PlanningProblem
from minilink.planning.trajectory_optimization.mpc import mpc_animation_overlays
from minilink.planning.trajectory_optimization.planner import (
    TrajectoryOptimizationPlanner,
)

configure_jax(enable_x64=True)

TF_SIM = 5.0
MPC_DT = 1.0
DT_BROADCAST = 0.1

plant = BicycleDynRate()
r_r = plant.params["r_r"]
u_target = 4.0

x_ref = np.array([0.0, 0.0, 0.0, u_target, 0.0, 0.0, u_target / r_r, 0.0])
x0 = np.array([0.0, 3.0, 0.0, u_target * 0.8, 0.0, 0.0, (u_target * 0.8) / r_r, 0.0])
plant.x0 = x0.copy()

tf_mpc = 2.0

planner = TrajectoryOptimizationPlanner(
    PlanningProblem(
        sys=plant,
        horizon=tf_mpc,
        x0=x0,
        cost=QuadraticCost.from_system(
            plant,
            Q=np.diag([0.0, 12.0, 18.0, 0.5, 4.0, 6.0, 0.1, 100.0]),
            R=np.diag([1.0, 25.0]),
            S=np.diag([0.0, 30.0, 40.0, 2.0, 12.0, 18.0, 0.1, 100.0]),
            x_bar=x_ref,
            u_bar=np.zeros(2),
        ),
    ),
    n_steps=10,
    transcription="direct_collocation",
    backend="jax",
    method="slsqp",
    options={"maxiter": 50, "ftol": 1.0},
)

# The zero-delay MPC hands the plan solved at one slow tick to the follower at that tick;
# the delayed one (the default) hands it at the next, as on a real computer
mpc = ModelPredictiveController(planner, delay=False)
computer = (mpc % MPC_DT) >> (PlanFollower(planner) % DT_BROADCAST)
closed_loop = computer @ plant

closed_loop.plot_diagram()

dt_sim = 0.01

traj = closed_loop.compute_trajectory(tf=TF_SIM, dt=dt_sim)

closed_loop.plot_trajectory()
ref_x_pad = 20.0

closed_loop.animate(
    overlays=mpc_animation_overlays(
        traj,
        mpc,
        loop=closed_loop,
        reference_pad=ref_x_pad,
    )
)
