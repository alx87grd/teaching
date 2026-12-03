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

THRUST_MAX = np.array([10000.0, 1000.0])  # [N] surge and sway thrust limits
CURRENT = np.array([-1.0, -0.0])  # [m/s] world-frame current, flowing to the south-west
XY_RANGE = 40.0  # [m] half-width of the state box round the dock
# The start: downstream of the dock, at rest, bow along +x
X_START = np.array([-25.0, -10.0, 0.0, 0.0, 0.0, 0.0])
# The dock: the origin, bow into the current. A thrust vector l_t aft of the c.g. can
# hold any point, but only with the relative flow near the bow or stern axis: every
# other heading asks for a sway force whose yaw moment the boat cannot cancel.
X_DOCK = np.array([0.0, 0.0, np.arctan2(-CURRENT[1], -CURRENT[0]), 0.0, 0.0, 0.0])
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
        self.params["thrust_max"] = THRUST_MAX
        self.inputs["u"].lower = np.array([-1.0, -1.0])
        self.inputs["u"].upper = np.array([+1.0, +1.0])
        self.inputs["u"].units = ["-", "-"]
        self.state.lower = np.array([-XY_RANGE, -XY_RANGE, -4 * np.pi, -5, -5, -2])
        self.state.upper = -self.state.lower
        self.x0 = X_START.copy()
        self.camera_follow_frame = None
        self.camera_scale = XY_RANGE

    def generalized_force(self, q, v, u, t=0.0, params=None):
        params = self.params if params is None else params
        thrust_max = params["thrust_max"]
        B = self.B(q, params)

        # the normalized command scaled to newtons, then placed by the thrust geometry
        tau = B @ (thrust_max * u)

        return tau

    def get_dynamic_geometry(self, x, u, t=0, params=None):
        return super().get_dynamic_geometry(x, self.params["thrust_max"] * u, t, params)


def dock_thrust(boat, x_dock=X_DOCK):
    """The normalized thrust that holds the dock against the current, by least squares."""
    q, v = boat.x2qv(x_dock)
    thrust_max = boat.params["thrust_max"]
    B = boat.B(q)
    d = boat.d(q, v)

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


def parking_cost(boat, x_dock=X_DOCK, terminal=0.0, well=0.0):
    """The parking cost about the dock and the thrust that holds it."""
    return ParkingCost(x_dock, dock_thrust(boat, x_dock), terminal=terminal, well=well)


POLICY_HIDDEN = (64, 64)  # the learned law's network


def dock_features(x):
    """Policy features: the dock-relative position in hull lengths, the heading error
    as a point on the circle, the body velocities in units of 2 m/s."""
    xp = array_module(x)
    e = x - X_DOCK
    scale, speed = 10.0 / XY_RANGE, 2.0  # [1/m], [m/s]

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


TRAINING_TIMESTEPS = 2_000_000  # about six minutes on a laptop CPU
DT = 0.1  # [s] control period
TF = 40.0  # [s] a finite horizon: the episode ends at tf with the terminal pose cost
START_RADIUS = 25.0  # [m] training starts anywhere in this box round the dock
DOCK_WELL = 1.0  # a bounded reward for the last metres, where the quadratic is flat
TERMINAL = 10.0  # the pose error at the end of the episode, in units of g
INFEASIBLE_COST = 50.0  # leaving the box: more than any run that stays in it
GAMMA = 0.99  # a 10 s discount horizon at DT

boat = ParkingBoat(CURRENT)

problem = PlanningProblem(
    boat,
    cost=parking_cost(boat, terminal=TERMINAL, well=DOCK_WELL),
    horizon=TF,
    x0=Uniform(
        [-START_RADIUS, -START_RADIUS, -np.pi, -0.5, -0.5, -0.2],
        [START_RADIUS, START_RADIUS, np.pi, 0.5, 0.5, 0.2],
    ),
    X=boat.state.box,
    failure_cost=INFEASIBLE_COST,
    U=boat.input_box,
)

planner = ReinforcementLearningPlanner(
    problem,
    dt=DT,
    features=dock_features,
    hidden=POLICY_HIDDEN,
    method="ppo",
    n_rollouts=64,
    n_steps_per_update=32,
    batch_size=256,
    learning_rate=1e-3,
    gamma=GAMMA,
    log_std_init=-1.5,  # gentle exploration: a 10 t hull answers slowly
)
solution = planner.solve(n_timesteps=TRAINING_TIMESTEPS)
print(solution.record)
planner.plot_learning_curve()

ppo_ctl = planner.controller
ppo_ctl.plot_control_law(x_axis=0, y_axis=1, u_axis=0)  # surge thrust vs (x, y)

report = problem.evaluate(ppo_ctl, dt=DT, n_trials=100, key=1)
print(report)

boat.x0 = X_START.copy()
cl = ppo_ctl @ boat
cl.name = "Boat with the learned parking law"
traj = cl.compute_trajectory(tf=60.0, dt=0.05)
cl.plot_trajectory(traj)
cl.animate(traj)
