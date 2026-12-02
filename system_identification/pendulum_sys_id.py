"""Identify a pendulum's gravity and damping: the gradient of the closed-loop equation error."""

import copy

import jax
import jax.numpy as jnp

from minilink import Impedance, MathematicalProgram, Optimizer, Pendulum

# The pendulum and a spring-damper on its measured angle and rate
plant = Pendulum()
plant.params["d"] = 0.2
controller = Impedance(12.0, 4.0)
loop = controller @ plant
evaluator = loop.compile(backend="jax")

# The run under a sinusoidal reference, and the true state derivative
dt = 0.02
n_samples = 400
t = dt * jnp.arange(n_samples)
r = 1.2 * jnp.sin(0.8 * t).reshape(-1, 1)
x0 = jnp.array([0.5, 0.0])
x = evaluator.rollout(x0, r, 0.0, dt, hold="linear")
dx = jax.vmap(evaluator.f, in_axes=(0, 0, 0))(x, r, t)

# J(p) = mean |f(x, u, t; p) − dx|², over gravity and damping
f = evaluator.f
compiled = evaluator.params


def loss(parameter):
    p = copy.deepcopy(compiled)
    p["plant"]["gravity"] = parameter[0]
    p["plant"]["d"] = parameter[1]
    dx_hat = jax.vmap(f, in_axes=(0, 0, 0, None))(x, r, t, p)

    return jnp.mean((dx_hat - dx) ** 2)


def report(z, cost, t):
    """One line of the solve: the gravity and damping tried, and the equation error."""
    print(
        f"step {report.step:<2}  gravity {float(z[0]):8.4f}   "
        f"damping {float(z[1]):8.4f}   equation error {float(cost):.6g}"
    )
    report.step += 1


z0 = jnp.array([7.0, 1.0])
program = MathematicalProgram(n_z=2, J=loss, backend="jax")

# Gravity and damping from the guess through the solve
print(
    f"start     gravity {float(z0[0]):8.4f}   "
    f"damping {float(z0[1]):8.4f}   equation error {float(loss(z0)):.6g}"
)
report.step = 1
result = Optimizer(program, z0=z0, method="l-bfgs").solve(callback=report)
print(
    f"solution  gravity {float(result.z[0]):8.4f}   "
    f"damping {float(result.z[1]):8.4f}   equation error {float(result.J):.6g}"
)
