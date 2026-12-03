"""Boat parking by the cascade law: a position loop over an LQR velocity loop, with and without current."""

import numpy as np
from minilink.core.backends import array_module
from minilink.core.system import System

from minilink import Boat2DWithCurrent, lqr_gain

CURRENT = np.array([-1.0, -0.0])  # [m/s] world-frame current, flowing to the south-west
X_START = np.array(
    [-25.0, -10.0, 0.0, 0.0, 0.0, 0.0]
)  # downstream of the dock, at rest, bow along +x
TF = 60.0  # [s]

thrust_bound = np.array([10000.0, 1000.0])  # [N] surge and sway thrust limits
xy_range = 40.0  # [m] half-width of the state box round the dock
# The dock: the origin, bow into the current. A thrust vector l_t aft of the c.g. can
# hold any point, but only with the relative flow near the bow or stern axis: every
# other heading asks for a sway force whose yaw moment the boat cannot cancel.
x_goal = np.array([0.0, 0.0, np.arctan2(-CURRENT[1], -CURRENT[0]), 0.0, 0.0, 0.0])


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


class CascadeParkingController(System):
    """Cascade parking law: a position loop over an LQR velocity loop.

    The outer loop turns the world-frame pose error into a body-frame velocity
    reference, ``v_ref = N(q)ᵀ K_p e``, saturated at ``v_max``. Far from the dock
    (beyond ``d_switch``) the heading error is the bearing of the dock minus the
    course over ground, heading plus sideslip, with the sideslip faded out below
    the speed ``v_blend``; the sway reference is dropped there, so the boat closes
    in bow first. Within ``d_switch`` the reference is the dock pose, its heading
    biased by ``K_lat`` [rad/m] toward the lateral offset, up to ``bias_max``. The inner
    loop is the LQR gain of the velocity subsystem linearized at the dock,
    ``u = K (v_ref − v)``, with no weight on sway (``Q_v[1] = 0``): a stern thruster
    cannot push sideways without yawing, and a sway loop only fights the yaw loop.
    Ports: the plant state ``y`` (dimension 6) in, the normalized thrust ``u`` out.
    """

    def __init__(
        self,
        plant,
        x_dock=x_goal,
        K_p=(0.2, 0.2, 1.0),
        d_switch=5.0,
        v_max=(2.0, 0.5, 0.5),
        Q_v=(1.0, 0.0, 5.0),
        R_v=(1.0, 0.1),
        v_blend=0.5,
        K_lat=0.5,
        bias_max=1.0,
    ):
        super().__init__()
        self.name = "Cascade Parking Controller"

        # Inner loop: LQR on the velocity rows of the dock linearization
        lin = plant.linearize(x_dock, dock_thrust(plant, x_dock))
        A_v, B_v = lin.A()[3:, 3:], lin.B()[3:, :]
        K = lqr_gain(A_v, B_v, np.diag(Q_v), np.diag(R_v))

        self.params = {
            "K": K,
            "K_p": np.diag(np.asarray(K_p, dtype=float)),
            "x_dock": np.asarray(x_dock, dtype=float),
            "d_switch": float(d_switch),
            "v_max": np.asarray(v_max, dtype=float),
            "v_blend": float(v_blend),
            "K_lat": float(K_lat),
            "bias_max": float(bias_max),
        }
        self.add_input_port("y", dim=6)
        self.add_output_port("u", dim=2, function=self.ctl, dependencies=("y",))

    def ctl(self, x, u, t=0.0, params=None):
        params = self.params if params is None else params
        K, K_p, x_dock = params["K"], params["K_p"], params["x_dock"]
        d_switch, v_max, v_blend = (
            params["d_switch"],
            params["v_max"],
            params["v_blend"],
        )
        K_lat, bias_max = params["K_lat"], params["bias_max"]
        xp = array_module(u)
        q, v = u[:3], u[3:]
        q_dock = x_dock[:3]

        # Pose error: when far, the course over ground (heading plus sideslip) steered
        # onto the dock's bearing, since a hull that slides sideways can point at the dock
        # and still orbit it; the sideslip fades out below ``v_blend``, where the course
        # of a boat is noise and its heading is what the thruster steers. When close,
        # the heading steered onto the dock's, biased toward the lateral offset (a line
        # of sight), the bias reversed when the dock lies astern
        e_xy = q_dock[:2] - q[:2]
        distance = xp.hypot(e_xy[0], e_xy[1])
        far = distance > d_switch
        course = q[2] + xp.arctan2(v[1], v[0] + v_blend)
        e_course = wrap_angle(xp.arctan2(e_xy[1], e_xy[0]) - course, xp)
        c_d, s_d = xp.cos(q_dock[2]), xp.sin(q_dock[2])
        e_along, e_lateral = (
            c_d * e_xy[0] + s_d * e_xy[1],
            -s_d * e_xy[0] + c_d * e_xy[1],
        )
        astern = xp.tanh(2.0 * e_along + 1.0)  # −1 when the dock is well behind
        bias = xp.clip(K_lat * e_lateral * astern, -bias_max, bias_max)
        e_theta = xp.where(far, e_course, wrap_angle(q_dock[2] + bias - q[2], xp))
        e = xp.array([e_xy[0], e_xy[1], e_theta])

        # Outer loop: a world-frame rate, mapped to a saturated body-frame velocity
        # reference. Far from the dock the sway reference is dropped: the stern thruster
        # cannot push sideways without yawing, so the boat closes in like a car, bow first.
        c, s = xp.cos(q[2]), xp.sin(q[2])
        # fmt: off
        N = xp.array([
            [  c,  -s, 0.0],
            [  s,   c, 0.0],
            [0.0, 0.0, 1.0],
        ])
        # fmt: on
        v_ref = N.T @ (K_p @ e)
        v_ref = xp.array([v_ref[0], xp.where(far, 0.0, v_ref[1]), v_ref[2]])
        v_ref = xp.clip(v_ref, -v_max, v_max)

        # Inner loop: LQR on the velocity error, inside the thrust limits
        u_cmd = xp.clip(K @ (v_ref - v), -1.0, 1.0)

        return u_cmd


current = CURRENT

plant = ParkingBoat(current)
ctl = CascadeParkingController(plant)
closed_loop = ctl @ plant
closed_loop.plot_diagram()
closed_loop.name = f"Cascade parking, current {current} m/s"
dt = 0.05  # [s]

traj = closed_loop.compute_trajectory(tf=TF, dt=dt)
closed_loop.plot_trajectory(traj)
closed_loop.animate(traj)
