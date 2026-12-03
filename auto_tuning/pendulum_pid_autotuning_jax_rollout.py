"""Autotune PID gains by differentiating a closed-loop JAX rollout."""

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from minilink import (
    DiagramSystem,
    IntegralImpedance,
    Pendulum,
    PlanningProblem,
    QuadraticCost,
)
from minilink.planning import live_plot

TF = 10.0  # [s] the rollout's horizon, for the loss and the plot alike
N_LEARN_STEPS = 1000  # gradient-descent steps on the PID gains
LR = 1.0  # learning rate

plant = Pendulum()
ctl = IntegralImpedance(Kp=1.0, Ki=0.0, Kd=1.0)
eye1 = jnp.eye(1)  # the gains are 1×1 matrices, the integral gain a 1-vector

closed_loop = DiagramSystem()
closed_loop.add_subsystem(plant, "plant")
closed_loop.add_subsystem(ctl, "controller")
closed_loop.add_input_port("r", dim=1)
closed_loop.connect("input", "r", "controller", "r")
closed_loop.connect("plant", "y", "controller", "y")
closed_loop.connect("controller", "u", "plant", "u")
closed_loop.inputs["r"].nominal_value = np.array([1.0])

evaluator = closed_loop.compile(backend="jax")
theta_idx = closed_loop.state_index["plant"][0]
x0 = jnp.array(closed_loop.x0)
u_ref = jnp.array([1.0])
plant_params = plant.params
dt = 0.05
n_steps = 200

t_span = jnp.arange(n_steps) * dt

# The live plot: the closed loop at the current gains, run by the problem's evaluator
# (its cost the tracking error, Q on θ − r, as the loss below)
cost = QuadraticCost.from_system(
    plant, Q=np.diag([1.0, 0.0]), R=np.zeros((1, 1)), x_bar=np.array([1.0, 0.0])
)
pe = PlanningProblem(plant, cost=cost, horizon=TF).compile(closed_loop, dt)
program = pe.program(["controller.Kp", "controller.Ki", "controller.Kd"])
plot_every = 5
plot_pause = 0.05
plot_backend = "matplotlib"  # use "plotly" if matplotlib live updates stall

redraw = live_plot(
    pe, program, every=plot_every, pause=plot_pause, renderer=plot_backend
)


def rollout_loss(pid):
    params = {
        "controller": {
            **ctl.params,
            "Kp": pid[0] * eye1,
            "Ki": pid[1:2],
            "Kd": pid[2] * eye1,
        },
        "plant": plant_params,
    }

    def step(x, t):
        x_next = evaluator.step(x, u_ref, t, params, dt=dt)
        err = u_ref[0] - x_next[theta_idx]
        return x_next, err**2 + 1e-4 * jnp.sum(pid**2)

    _, costs = jax.lax.scan(step, x0, t_span)
    return jnp.mean(costs)


loss_and_grad = jax.jit(jax.value_and_grad(rollout_loss))
pid_params = jnp.array([1.0, 0.0, 1.0])

if plot_backend == "matplotlib":
    plt.ion()

print(f"{'iter':>5} {'loss':>12} {'Kp':>8} {'Ki':>8} {'Kd':>8}")
for i in range(N_LEARN_STEPS):
    loss, grad = loss_and_grad(pid_params)
    if i % 20 == 0:
        print(
            f"{i:>5} {float(loss):>12.4f} {float(pid_params[0]):>8.3f} "
            f"{float(pid_params[1]):>8.3f} {float(pid_params[2]):>8.3f}"
        )

    redraw(np.asarray(pid_params), loss, None)

    pid_params = pid_params - LR * grad

print(
    f"\nFinal PID: Kp={float(pid_params[0]):.3f}, "
    f"Ki={float(pid_params[1]):.3f}, Kd={float(pid_params[2]):.3f}, "
    f"loss={float(loss):.4f}"
)
if plot_backend == "matplotlib":
    plt.ioff()
    plt.show()
