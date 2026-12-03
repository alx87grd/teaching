"""Boat parking by model predictive control: receding-horizon trajectory optimization on the parking cost."""

import numpy as np
from minilink.control import ModelPredictiveController
from minilink.core.backends import array_module
from minilink.planning.trajectory_optimization.mpc import mpc_animation_overlays

from minilink import (
    Boat2DWithCurrent,
    CostFunction,
    PlanningProblem,
    TrajectoryOptimizationPlanner,
)

CURRENT = np.array([-1.0, -0.0])  # [m/s] world-frame current, flowing to the south-west
X_START = np.array(
    [-25.0, -10.0, 0.0, 0.0, 0.0, 0.0]
)  # downstream of the dock, at rest, bow along +x
TF_SIM = 60.0  # [s]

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


plant = ParkingBoat(CURRENT)

horizon = 15.0  # [s] a boat this heavy needs the dock in sight to slow down for it
n_steps = 15  # knots, 1 s apart
terminal_weight = 10.0  # weight of the state cost at the end of the horizon
maxiter = 40
ftol = 1e-3

planner = TrajectoryOptimizationPlanner(
    PlanningProblem(
        sys=plant,
        x0=X_START,
        cost=parking_cost(plant, terminal=terminal_weight),
        horizon=horizon,
        X=plant.state.box,
        U=plant.input_box,
    ),
    n_steps=n_steps,
    transcription="direct_collocation",
    backend="jax",
    method="slsqp",
    options={"maxiter": maxiter, "ftol": ftol},
)
mpc = ModelPredictiveController(planner)

plant.x0 = X_START
dt_mpc = 0.5  # [s] between two solves

closed_loop = (mpc % dt_mpc) @ plant
dt_sim = 0.05  # [s] inner plant step

traj = closed_loop.compute_trajectory(tf=TF_SIM, dt=dt_sim)
closed_loop.plot_trajectory()
n_frames = 300

closed_loop.animate(
    traj.resample(n_samples=n_frames),
    overlays=mpc_animation_overlays(traj, mpc, loop=closed_loop),
)
