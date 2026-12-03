"""Pendulum swing-up planned by a kinodynamic RRT."""

import numpy as np

from minilink import BallSet, Pendulum, PlanningProblem, RRTPlanner
from minilink.planning.search.extenders import KinodynamicExtender

pendulum = Pendulum()  # state [theta, dtheta]; theta=0 hangs down, theta=pi inverted
pendulum.state.lower = np.array([-2.0 * np.pi, -12.0])
pendulum.state.upper = np.array([2.0 * np.pi, 12.0])
pendulum.inputs["u"].lower = np.array([-5.0])
pendulum.inputs["u"].upper = np.array([5.0])

x0 = np.array([0.0, 0.0])  # hanging down, at rest
x_goal = np.array([np.pi, 0.0])  # inverted, at rest
problem = PlanningProblem(
    sys=pendulum,
    x0=x0,
    Xf=BallSet(x_goal, 0.2),
    X=pendulum.state.box,
    U=pendulum.input_box,
)

torques = [np.array([tau]) for tau in (-5.0, -2.0, 0.0, 2.0, 5.0)]
planner = RRTPlanner(
    problem,
    extender=KinodynamicExtender(controls=torques, horizon=0.3, n_steps=6),
    seed=0,
    goal_bias=0.05,
    max_iterations=20000,
)
solution = planner.solve()
print(solution.record)

planner.plot_tree(x_axis=0, y_axis=1)
planner.animate_search(x_axis=0, y_axis=1)
planner.plot_trajectory(signals=("x", "u"))
planner.animate()
