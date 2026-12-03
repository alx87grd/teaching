"""Autotune PID gains with the native planning pipeline and live trajectory plot."""

import numpy as np

from minilink import (
    DiagramSystem,
    IntegralImpedance,
    Optimizer,
    Pendulum,
    PlanningProblem,
    QuadraticCost,
)
from minilink.planning import live_plot

# Rollout horizon and live-plot rate
TF = 10.0
DT = 0.05
PLOT_EVERY = 1

# Gradient descent on PID gains
n_steps = int(TF / DT)
n_learn_steps = 100
lr = 1.0
plot_pause = 0.01

# The tuning cost: the mean over the run of the squared tracking error and of the
# effort above the torque that holds the setpoint,
#   J = (1/T) ∫₀ᵀ ((r − θ)² + ρ (u − u_ss)²) dt,   u_ss = m g l sin r
r_ref = 1.0  # setpoint, rad
rho = 0.01  # effort weight

plant = Pendulum()
ctl = IntegralImpedance(Kp=1.0, Ki=0.0, Kd=1.0)
u_ss = plant.params["m"] * plant.params["gravity"] * plant.params["l"] * np.sin(r_ref)

closed_loop = DiagramSystem()
closed_loop.add_subsystem(plant, "plant")
closed_loop.add_subsystem(ctl, "controller")
closed_loop.add_input_port("r", dim=1)
closed_loop.connect("input", "r", "controller", "r")
closed_loop.connect("plant", "y", "controller", "y")
closed_loop.connect("controller", "u", "plant", "u")
closed_loop.inputs["r"].nominal_value = np.array([r_ref])

# The task: the cost as a quadratic on the plant, Q on θ − r, R on u − u_ss
cost = QuadraticCost.from_system(
    plant,
    Q=np.diag([1.0 / TF, 0.0]),
    R=rho / TF * np.eye(1),
    x_bar=np.array([r_ref, 0.0]),
    u_bar=np.array([u_ss]),
)
problem = PlanningProblem(plant, cost=cost, horizon=n_steps * DT)

# The run compiled once, and its program: z = (Kp, Ki, Kd), J(z) the run's cost
pe = problem.compile(closed_loop, DT)
wrt = ["controller.Kp", "controller.Ki", "controller.Kd"]
start = pe.params
program = pe.program(wrt, params=start)

# 1. Native gradient descent with live closed-loop trajectory plot
descent = Optimizer(
    program,
    method="gd",
    max_iterations=n_learn_steps,
    learning_rate=lr,
).solve(callback=live_plot(pe, program, every=PLOT_EVERY, pause=plot_pause))
print(descent)

# 2. The class default (L-BFGS) finishes the tuning in a few steps
best = Optimizer(program, method="auto").solve()
print(best)

# The tuned loop, judged and drawn by the problem's evaluator
tuned = program.unpack(best.z)
print(pe.evaluate(tuned))
# plant.plot_trajectory(pe.trajectory(tuned).of("plant"))

closed_loop.params["controller"]["Kp"] = tuned["controller"]["Kp"]
closed_loop.params["controller"]["Kd"] = tuned["controller"]["Kd"]
closed_loop.params["controller"]["Ki"] = tuned["controller"]["Ki"]

closed_loop.compute_trajectory()
closed_loop.plot_trajectory()
closed_loop.animate()
