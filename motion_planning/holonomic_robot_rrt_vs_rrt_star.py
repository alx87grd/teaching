"""Holonomic obstacle avoidance — scene, RRT vs RRT*, and extenders."""

import numpy as np

from minilink import (
    BallSet,
    HolonomicMobileRobot,
    PlanningProblem,
    RRTPlanner,
    RRTStarPlanner,
)
from minilink.core.geometry import Sphere
from minilink.planning.search.extenders import KinodynamicExtender, SteeringExtender
from minilink.planning.search.steering import StraightLineSteering
from minilink.planning.spatial.collision import disc, mount, point_probe
from minilink.planning.spatial.scene import Scene
from minilink.planning.spatial.workspace_fields import GaussianField

RUN_SCENE_INTRO = False  # clearance / cost fields for point_probe vs disc bodies
RUN_EXTENDER_COMPARISON = False  # section B: steering vs kinodynamic extenders

seed = 0
goal_tolerance = 0.1
MAX_NODES = 10000
convergence_patience = 800
cost_tol = 0.01
steering_max_distance = 1.0
steering_resolution = 0.05
extender_goal_tolerance = 0.4
extender_max_nodes = 5000

x_start = np.array([-4.0, -4.0])
x_goal = np.array([4.0, 4.0])
plot_bounds = ((-6, 6), (-6, 6))

obstacles = (
    Sphere([0.0, 0.0], 1.0),
    Sphere([2.0, -1.5], 0.8),
    Sphere([-2.0, -1.0], 0.75),
    Sphere([-1.0, 1.5], 0.7),
    Sphere([1.0, 2.0], 0.65),
    Sphere([3.0, 0.5], 0.7),
    Sphere([0.5, -2.5], 0.75),
    Sphere([-3.0, 1.0], 0.6),
    Sphere([-0.5, -3.5], 0.65),
    Sphere([2.5, 2.5], 0.6),
    Sphere([-2.5, 2.0], 0.65),
    Sphere([1.5, -0.5], 0.55),
    Sphere([-1.5, -2.5], 0.7),
    Sphere([4.0, -1.0], 0.65),
    Sphere([-4.0, 0.0], 0.6),
    Sphere([0.0, 3.5], 0.55),
    Sphere([3.5, -2.5], 0.6),
    Sphere([-3.5, -2.0], 0.55),
)


def make_holonomic_problem(*, robot_radius=0.25):
    """18-sphere holonomic obstacle scene shared by sections A and B."""
    robot = HolonomicMobileRobot()
    robot.state.lower = np.array([-6.0, -6.0])
    robot.state.upper = np.array([6.0, 6.0])
    robot.inputs["u"].lower = np.array([-1.0, -1.0])
    robot.inputs["u"].upper = np.array([1.0, 1.0])

    scene = Scene(obstacles=obstacles)
    body = mount(disc(robot_radius), on=robot)
    X = robot.state.box & scene.clearance_field(body).as_set()
    problem = PlanningProblem(sys=robot, x0=x_start, X=X, U=robot.input_box)
    return robot, scene, body, problem


def make_steering_extender(*, max_distance=1.0, resolution=0.05, speed=1.0):
    return SteeringExtender(
        StraightLineSteering(speed=speed),
        max_distance=max_distance,
        resolution=resolution,
    )


def make_kinodynamic_extender(*, horizon=0.6, n_steps=6, n_primitives=8):
    primitives = [
        np.array([np.cos(a), np.sin(a)])
        for a in np.linspace(0.0, 2.0 * np.pi, n_primitives, endpoint=False)
    ]
    return KinodynamicExtender(controls=primitives, horizon=horizon, n_steps=n_steps)


def run_scene_intro():
    """Hard obstacle + soft workspace field — point vs disc clearance."""
    robot = HolonomicMobileRobot()
    scene = Scene(
        obstacles=(Sphere((4.0, 0.0), 0.5),),
        workspace_fields=(GaussianField((2.0, 1.5), 2.0, 1.0),),
    )
    robot_disc = mount(disc(0.25), on=robot)
    robot_point = mount(point_probe(), on=robot)
    sample = np.array([3.5, 0.0])
    point_clearance = float(scene.clearance_field(robot_point).value(sample))
    disc_clearance = float(scene.clearance_field(robot_disc).value(sample))
    print("Scene intro: hard obstacle + Gaussian workspace patch")
    print(f"  sample x=({sample[0]:.1f}, {sample[1]:.1f})")
    print(f"  point robot clearance = {point_clearance:.3f}")
    print(f"  disc robot clearance  = {disc_clearance:.3f}  (subtracts R=0.25)")
    scene.plot(
        bounds=((-1.0, 7.0), (-3.0, 3.0)),
        title="Scene: clearance (point vs disc robot at sample pose)",
        show_clearance_contour=True,
        body=robot_disc,
        x=sample,
    )


def path_cost(planner) -> float:
    return float(planner.solution_node.cost_to_come)


def path_hops(planner) -> int:
    hops = 0
    node = planner.solution_node
    while node is not None and node.parent is not None:
        hops += 1
        node = node.parent
    return hops


def run_rrt_vs_rrt_star():
    """Compare baseline RRT with post-goal RRT* on the holonomic fixture."""
    import matplotlib.pyplot as plt

    _, scene, _, problem = make_holonomic_problem()
    problem = problem.replace(Xf=BallSet(x_goal, goal_tolerance))  # the goal region
    extender = make_steering_extender(
        max_distance=steering_max_distance,
        resolution=steering_resolution,
    )

    rrt = RRTPlanner(
        problem,
        extender,
        seed=seed,
        max_iterations=MAX_NODES,
    )
    sol_rrt = rrt.solve()
    rrt_star = RRTStarPlanner(
        problem,
        extender,
        seed=seed,
        max_iterations=MAX_NODES,
        optimize_after_goal=True,
        cost_tol=cost_tol,
        convergence_patience=convergence_patience,
    )
    sol_rrt_star = rrt_star.solve()
    sols = {"RRT": sol_rrt, "RRT*": sol_rrt_star}
    dt = sol_rrt.dt
    run_length = dt * np.ceil(max(sol.trajectory.t[-1] for sol in sols.values()) / dt)
    print(problem.compare(sols, dt=dt, episode_length=run_length))

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.5), sharex=True, sharey=True)
    planners = (("RRT", rrt), ("RRT*", rrt_star))
    for ax, (title, planner) in zip(axes, planners):
        extra = ""
        if title == "RRT*" and sol_rrt_star.record.reached_goal:
            extra = f", converged={sol_rrt_star.record.converged}"
        scene.plot(
            bounds=plot_bounds,
            show_clearance_contour=True,
            show=False,
            ax=ax,
            title=(
                f"{title} seed={seed} "
                f"({path_hops(planner)} hops, cost={path_cost(planner):.2f}{extra})"
            ),
        )
        planner.plot_tree(ax=ax, path_style="waypoints")

    fig.suptitle("RRT (first goal) vs RRT* (post-goal convergence)")
    plt.tight_layout()
    plt.show()


def run_extender_comparison():
    """Steering vs kinodynamic extenders on the holonomic fixture."""
    import matplotlib.pyplot as plt

    _, scene, _, problem = make_holonomic_problem()
    problem = problem.replace(Xf=BallSet(x_goal, extender_goal_tolerance))
    extenders = {
        "steering": make_steering_extender(max_distance=0.6, resolution=0.05),
        "kinodynamic": make_kinodynamic_extender(horizon=0.6, n_steps=6),
    }

    planners = {}
    for label, extender in extenders.items():
        planner = RRTPlanner(
            problem,
            extender,
            seed=seed,
            max_iterations=extender_max_nodes,
        )
        traj = planner.solve().trajectory
        goal_error = float(np.linalg.norm(traj.x[:, -1] - x_goal))
        planners[label] = planner
        print(
            f"{label:12s}: {len(planner.tree.nodes)} nodes, "
            f"goal err={goal_error:.2f} m, "
            f"success={goal_error <= extender_goal_tolerance}"
        )

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.5), sharex=True, sharey=True)
    for ax, label in zip(axes, extenders):
        planner = planners[label]
        scene.plot(
            bounds=plot_bounds,
            show_clearance_contour=True,
            show=False,
            ax=ax,
            title=f"{label} seed={seed} ({len(planner.tree.nodes)} nodes)",
        )
        planner.plot_tree(ax=ax)

    fig.suptitle("RRT extenders on the same holonomic obstacle scene")
    plt.tight_layout()
    plt.show()


if RUN_SCENE_INTRO:
    run_scene_intro()

run_rrt_vs_rrt_star()

if RUN_EXTENDER_COMPARISON:
    run_extender_comparison()
