"""Rocket landing: gimballed thrust, ground termination with a crash cost, learned by the RL planner."""

import numpy as np

from minilink import (
    CostFunction,
    Gaussian,
    PlanningProblem,
    ReinforcementLearningPlanner,
    Rocket,
)

TRAINING_TIMESTEPS = 4_000_000  # about 80 s on a laptop CPU
GIMBAL = 0.05  # rad
THRUST_TO_WEIGHT = 2.0

# Plant: catalog planar rocket (y up, ground at y = 0, c.g. above the
# nozzle) with a rocket-like inertia; one-sided thrust and a gimbal angle.
plant = Rocket()
plant.params["inertia"] = 1000.0  # catalog: 100, which tumbles at a 0.05 rad gimbal
weight = plant.params["mass"] * plant.params["gravity"]
plant.inputs["u"].lower = np.array([0.0, -GIMBAL])
plant.inputs["u"].upper = np.array([THRUST_TO_WEIGHT * weight, GIMBAL])
plant.state.lower = np.array([-100.0, 0.0, -1.0, -50.0, -50.0, -5.0])
plant.state.upper = np.array([100.0, 200.0, 1.0, 50.0, 50.0, 5.0])

x_landed = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])  # upright on the pad, at rest


# Cost: quadratic about the landed state, scaled to keep returns moderate;
# h = 0 at the horizon. The crash is the problem's exit rule below.
class LandingCost(CostFunction):
    Q = 0.1 * np.diag([1.0, 1.0, 10.0, 0.1, 0.1, 1.0])
    R = 0.1 * np.diag([1e-8, 1.0])

    def g(self, x, u, t=0.0, params=None):
        Q, R = self.Q, self.R
        dx = x - x_landed
        return dx @ Q @ dx + u @ R @ u

    def h(self, x, t=0.0, params=None):
        return 0.0


# The problem: starts in the air; touching the ground (y < 0) terminates
# the episode at a cost above a gentle landing's.
tf = 15.0  # a finite horizon: the episode ends at tf with the terminal cost h

problem = PlanningProblem(
    plant,
    cost=LandingCost(),
    horizon=tf,
    x0=Gaussian([0.0, 20.0, 0.0, 0.0, 0.0, 0.0], [10.0, 8.0, 0.3, 2.0, 2.0, 0.3]),
    penalize_failure=True,
    failure_cost=100.0,
    X=plant.state.box,
    U=plant.input_box,
)

# Policy features: the error to the landed state, metres scaled down
feature_scale = np.array([0.25, 0.25, 1.0, 0.25, 0.25, 1.0])

dt = 0.05

planner = ReinforcementLearningPlanner(
    problem,
    dt=dt,
    features=lambda x: (x - x_landed) * feature_scale,
    hidden=(64, 64),
    method="ppo",
    n_rollouts=64,
    n_steps_per_update=32,
    batch_size=256,
    learning_rate=1e-3,
    gamma=0.995,
    log_std_init=-1.0,  # gentle exploration: a twitchy attitude loop
)
solution = planner.solve(n_timesteps=TRAINING_TIMESTEPS)
print(solution.record)
planner.plot_learning_curve()

ctl = planner.controller
ctl.plot_control_law(x_axis=1, y_axis=4, u_axis=0)  # thrust vs (altitude, vy)

report = problem.evaluate(ctl, dt=dt, n_trials=100, key=1)
print(report)

plant.x0 = np.array([10.0, 30.0, 0.0, 0.0, 0.0, 0.0])
closed_loop = ctl @ plant
closed_loop.name = "Rocket with the learned law"
traj = closed_loop.compute_trajectory(tf=tf, dt=0.01)
closed_loop.plot_trajectory(traj)
closed_loop.animate(traj)
