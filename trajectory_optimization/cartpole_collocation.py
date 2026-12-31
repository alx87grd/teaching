"""Cart-pole swing-up with JAX-backed direct collocation."""

import importlib.util

import numpy as np

from minilink import (
    CartPole,
    PlanningProblem,
    QuadraticCost,
    SingletonSet,
    Trajectory,
    TrajectoryOptimizationPlanner,
)

PRINT_SOLVE_REPORT = True  # Minilink's pre/post solve report
LIVE_PLOT = False  # redraw the iterate trajectory during the solve
OPTIMIZER = "ipopt" if importlib.util.find_spec("cyipopt") else "slsqp"

cartpole = CartPole()
cartpole.inputs["u"].lower[0] = -10.0
cartpole.inputs["u"].upper[0] = 10.0

x0 = np.array([-2.0, 1.0, 0.0, 0.0])
x_goal = np.array([0.0, np.pi, 0.0, 0.0])

cost = QuadraticCost.from_system(
    cartpole,
    Q=np.diag([1.0, 1.0, 0.0, 0.0]),
    R=np.diag([0.01]),
    x_bar=x_goal,
)
problem = PlanningProblem(
    sys=cartpole,
    horizon=4.0,
    x0=x0,
    Xf=SingletonSet(x_goal),
    cost=cost,
    X=cartpole.state.box,
    U=cartpole.input_box,
)

# Initial guess: a straight line from x0 to the goal, plus a swing of the pole
A = 1.0  # [rad]
t = np.linspace(0.0, problem.horizon, 41)
s = t / problem.horizon
q = x0[:2, None] + np.outer(x_goal[:2] - x0[:2], s)
q[1] -= A * np.sin(3.0 * np.pi * s)
dq = np.gradient(q, t, axis=1)
guess = Trajectory(t=t, x=np.vstack([q, dq]), u=np.zeros((1, t.size)))

planner = TrajectoryOptimizationPlanner(
    problem,
    n_steps=40,
    transcription="direct_collocation",
    backend="jax",
    method=OPTIMIZER,
    # method="slsqp",
    # options={"maxiter": 500, "ftol": 1e-2},
)

planner.solve(guess=guess, verbose=PRINT_SOLVE_REPORT, live_plot=LIVE_PLOT)
planner.plot_trajectory()
planner.animate()

# traj2 = traj.resample(n_samples=200)
# planner.problem.sys.animate(traj2)
