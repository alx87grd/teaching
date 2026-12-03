"""Boat parking learned by PPO: the stochastic parking problem solved by the reinforcement learning planner."""

import numpy as np
from minilink.core.backends import array_module

from minilink import (
    Boat2DWithCurrent,
    CostFunction,
    PlanningProblem,
    ReinforcementLearningPlanner,
    Uniform,
)

CURRENT = np.array([-1.0, -0.0])  # [m/s] world-frame current, flowing to the south-west
X_START = np.array(
    [-25.0, -10.0, 0.0, 0.0, 0.0, 0.0]
)  # downstream of the dock, at rest, bow along +x
TRAINING_TIMESTEPS = 2_000_000  # about six minutes on a laptop CPU

thrust_bound = np.array([10000.0, 1000.0])  # [N] surge and sway thrust limits
xy_range = 40.0  # [m] half-width of the state box round the dock
# The dock: the origin, bow into the current. A thrust vector l_t aft of the c.g. can
# hold any point, but only with the relative flow near the bow or stern axis: every
# other heading asks for a sway force whose yaw moment the boat cannot cancel.
x_goal = np.array([0.0, 0.0, np.arctan2(-CURRENT[1], -CURRENT[0]), 0.0, 0.0, 0.0])
# The cost shared by every planner: position error at a 10 m scale, heading error on
# the circle, the body velocities and the normalized thrust, scaled so a parking run
# costs of the order of a hundred. Heading and velocities weigh more than position:
# a learned law with light weights there wanders round the dock instead of settling.
Q = np.diag([0.01, 0.01, 1.0, 0.1, 0.1, 0.5])
R = np.diag([0.1, 0.1])


class ParkingBoat(Boat2DWithCurrent):
    """The catalog boat with thrusts normalized to [-1, 1] and a parking-sized state box."""

    def __init__(self, current=CURRENT):
        super().__init__()
        self.name = "Parking Boat"
        self.params["current_velocity"] = np.asarray(current, dtype=float)
        self.params["thrust_max"] = thrust_bound
        self.inputs["u"].lower = np.array([-1.0, -1.0])
        self.inputs["u"].upper = np.array([+1.0, +1.0])
        self.inputs["u"].units = ["-", "-"]
        self.state.lower = np.array([-xy_range, -xy_range, -4 * np.pi, -5, -5, -2])
        self.state.upper = -self.state.lower
        self.x0 = X_START.copy()
        self.camera_follow_frame = None
        self.camera_scale = xy_range

    def generalized_force(self, q, v, u, t=0.0, params=None):
        params = self.params if params is None else params
        thrust_max = params["thrust_max"]
        B = self.B(q, params)

        # the normalized command scaled to newtons, then placed by the thrust geometry
        tau = B @ (thrust_max * u)

        return tau

    def get_dynamic_geometry(self, x, u, t=0, params=None):
        return super().get_dynamic_geometry(x, self.params["thrust_max"] * u, t, params)


def dock_thrust(plant, x_dock=x_goal):
    """The normalized thrust that holds the dock against the current, by least squares."""
    q, v = plant.x2qv(x_dock)
    thrust_max = plant.params["thrust_max"]
    B = plant.B(q)
    d = plant.d(q, v)

    # B diag(T_max) u = d(q, 0): the current's drag at rest, balanced by the thrusters
    u_dock = np.linalg.lstsq(B * thrust_max, d, rcond=None)[0]

    return u_dock


def wrap_angle(theta, xp):
    """The angle brought back to [-π, π)."""
    return (theta + xp.pi) % (2.0 * xp.pi) - xp.pi


class ParkingCost(CostFunction):
    """Quadratic cost about the dock, with the heading error measured on the circle.

    ``g = eᵀ Q e + (u − u_dock)ᵀ R (u − u_dock) + w (1 − exp(−|e_p|² / 2 ρ²))`` for the
    pose error ``e = x − x_dock`` with its heading component wrapped to ``[−π, π)``:
    periodic, so a law that reads the heading as a point on the circle sees the same
    cost, and with a slope everywhere but at the wrap, so a boat parked stern first
    is not at a stationary point. The last term is a docking well of weight ``w``
    and radius ``ρ`` [m], a bounded reward for the last metres that a learned law
    needs and a planner does not (``well=0`` by default). The terminal cost ``h`` is
    ``terminal`` times the state part of ``g``.
    """

    def __init__(self, x_dock, u_dock, Q=Q, R=R, terminal=0.0, well=0.0, radius=2.0):
        self.params = {
            "Q": np.asarray(Q, dtype=float),
            "R": np.asarray(R, dtype=float),
            "x_dock": np.asarray(x_dock, dtype=float),
            "u_dock": np.asarray(u_dock, dtype=float),
            "terminal": float(terminal),
            "well": float(well),
            "radius": float(radius),
        }

    def g(self, x, u, t=0.0, params=None):
        params = self.params if params is None else params
        Q, R, x_dock, u_dock = (
            params["Q"],
            params["R"],
            params["x_dock"],
            params["u_dock"],
        )
        w, rho = params["well"], params["radius"]
        xp = array_module(x)
        e = x - x_dock
        e = xp.array([e[0], e[1], wrap_angle(e[2], xp), e[3], e[4], e[5]])
        du = u - u_dock

        g = (
            e @ Q @ e
            + du @ R @ du
            + w * (1.0 - xp.exp(-(e[:2] @ e[:2]) / (2.0 * rho**2)))
        )

        return g

    def h(self, x, t=0.0, params=None):
        params = self.params if params is None else params
        Q, x_dock, terminal = params["Q"], params["x_dock"], params["terminal"]
        xp = array_module(x)
        e = x - x_dock
        e = xp.array([e[0], e[1], wrap_angle(e[2], xp), e[3], e[4], e[5]])

        h = terminal * (e @ Q @ e)

        return h


def parking_cost(plant, x_dock=x_goal, terminal=0.0, well=0.0):
    """The parking cost about the dock and the thrust that holds it."""
    return ParkingCost(x_dock, dock_thrust(plant, x_dock), terminal=terminal, well=well)


def dock_features(x):
    """Policy features: the dock-relative position in hull lengths, the heading error
    as a point on the circle, the body velocities in units of 2 m/s."""
    xp = array_module(x)
    e = x - x_goal
    scale, speed = 10.0 / xy_range, 2.0  # [1/m], [m/s]

    z = xp.array(
        [
            scale * e[0],
            scale * e[1],
            xp.cos(e[2]),
            xp.sin(e[2]),
            x[3] / speed,
            x[4] / speed,
            x[5],
        ]
    )

    return z


plant = ParkingBoat(CURRENT)

tf = 40.0  # [s] a finite horizon: the episode ends at tf with the terminal pose cost
start_radius = 25.0  # [m] training starts anywhere in this box round the dock
dock_well = 1.0  # a bounded reward for the last metres, where the quadratic is flat
terminal_weight = 10.0  # the pose error at the end of the episode, in units of g
infeasible_cost = 50.0  # leaving the box: more than any run that stays in it

problem = PlanningProblem(
    plant,
    cost=parking_cost(plant, terminal=terminal_weight, well=dock_well),
    horizon=tf,
    x0=Uniform(
        [-start_radius, -start_radius, -np.pi, -0.5, -0.5, -0.2],
        [start_radius, start_radius, np.pi, 0.5, 0.5, 0.2],
    ),
    X=plant.state.box,
    failure_cost=infeasible_cost,
    U=plant.input_box,
)

hidden_layers = (64, 64)  # the learned law's network
dt = 0.1  # [s] control period
gamma = 0.99  # a 10 s discount horizon at the control period

planner = ReinforcementLearningPlanner(
    problem,
    dt=dt,
    features=dock_features,
    hidden=hidden_layers,
    method="ppo",
    n_rollouts=64,
    n_steps_per_update=32,
    batch_size=256,
    learning_rate=1e-3,
    gamma=gamma,
    log_std_init=-1.5,  # gentle exploration: a 10 t hull answers slowly
)
solution = planner.solve(n_timesteps=TRAINING_TIMESTEPS)
print(solution.record)
planner.plot_learning_curve()

ctl = planner.controller
ctl.plot_control_law(x_axis=0, y_axis=1, u_axis=0)  # surge thrust vs (x, y)

report = problem.evaluate(ctl, dt=dt, n_trials=100, key=1)
print(report)

plant.x0 = X_START.copy()
closed_loop = ctl @ plant
closed_loop.name = "Boat with the learned parking law"
traj = closed_loop.compute_trajectory(tf=60.0, dt=0.05)
closed_loop.plot_trajectory(traj)
closed_loop.animate(traj)
