"""MPPI laps the UdeS racecar circuit around a cone: the path-integral planner in the MPC loop."""

import numpy as np

from minilink import PlanningProblem, QuadraticCost, UdeSRacecar
from minilink.control import ModelPredictiveController
from minilink.graphical.catalog.racecar_skin import racecar_skin_3d
from minilink.planning import (
    MPPIPlanner,
    ReferenceTrack,
    Scene,
    Sphere,
    circuit_waypoints,
    from_waypoints,
    mount,
    point_probe,
    quadratic_hinge,
)
from minilink.planning.trajectory_optimization.mpc import (
    mpc_animation_overlays,
)

V_REF = 3.5  # [m/s]
HORIZON = 1.0  # MPPI horizon, s (10 periods)
K = 1024  # sampled input sequences per tick
LAMBDA = 0.05  # temperature of the softmin
fan_ticks = (5, 20, 40, 60)  # ticks whose sampled futures the track figure shows
fan_samples = 48  # samples drawn in each fan of the figure

path = circuit_waypoints(length=6.0, width=4.0, radius=1.0)
track = ReferenceTrack(from_waypoints(path), half_width=0.6)
scene = Scene(obstacles=[Sphere((0.0, 2.0), 0.15)])

plant = UdeSRacecar()
plant.camera_follow_frame = None
plant.camera_scale = 4.0
plant.inputs["u"].lower = np.array([0.0, -0.52])
plant.inputs["u"].upper = np.array([5.0, 0.52])
plant.inputs["u"].nominal_value = np.array([V_REF, 0.0])  # the plan starts at speed
start = path[0]
heading = np.arctan2(path[1, 1] - start[1], path[1, 0] - start[0])
plant.x0 = np.array(
    [start[0] - 0.1 * np.sin(heading), start[1] + 0.1 * np.cos(heading), heading]
)

# The cost: speed and steering near the reference, the corridor, the cone
probe = mount(point_probe(), on=plant)
quad = QuadraticCost.from_system(
    plant, Q=np.zeros((3, 3)), R=np.diag([2.0, 1.0]), u_bar=np.array([V_REF, 0.0])
)
corridor = track.corridor_field(probe).as_cost(weight=20.0, shaping=quadratic_hinge())
cone = scene.clearance_field(probe).as_cost(
    weight=40.0, shaping=quadratic_hinge(threshold=0.2)
)
problem = PlanningProblem(
    sys=plant,
    x0=plant.x0,
    cost=quad + corridor + cone,
    horizon=HORIZON,
    U=plant.input_box,
)

dt = 0.1  # control period, s
sigma = (0.5, 0.2)  # std of the input noise: speed [m/s], steer [rad]
alpha = 1.0  # 1 turns the information-theoretic control term off

planner = MPPIPlanner(
    problem,
    dt=dt,
    n_rollouts=K,
    temperature=LAMBDA,
    noise=np.square(sigma),
    control_cost=alpha,
)
mpc = ModelPredictiveController(planner, delay=False, verbose=True)
closed_loop = (mpc % dt) @ plant
tf = 10.0  # closed-loop run, s
dt_sim = 0.01  # plant integration step inside one control period

traj = closed_loop.compute_trajectory(tf=tf, dt=dt_sim)
closed_loop.plot_trajectory()
# closed_loop.animate()

# The animation: at each tick, the sampled futures shaded by weight and the plan
animation_samples = 32  # sampled futures drawn at every tick of the animation

overlays = mpc_animation_overlays(
    traj, mpc, loop=closed_loop, scene=scene, track=track, samples=animation_samples
)
closed_loop.animate(traj, overlays=overlays)

# The 3-D look: the racecar skin, the camera on the body
plant.camera_follow_frame = "body"
plant.skin = racecar_skin_3d
closed_loop.animate(traj, overlays=overlays, renderer="meshcat")
