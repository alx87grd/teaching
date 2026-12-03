"""PID step tracking with and without anti-windup, the classical loop closed with @."""

from minilink import PID, DoubleIntegrator, Saturation, Step, feedback

step = Step(final_value=4.0, step_time=3.0)
plant = DoubleIntegrator()

# With anti-windup: the PID clips its own command and stops integrating.
pid_anti_windup = PID(Kp=5.0, Ki=1.0, Kd=3.0, tau=0.1, u_min=-5.0, u_max=5.0)

closed_loop_anti_windup = step >> pid_anti_windup @ plant  # r - y -> PID -> plant, the junction is inserted by @
closed_loop_anti_windup.plot_diagram()
closed_loop_anti_windup.compute_trajectory(tf=20)
closed_loop_anti_windup.plot_trajectory()

# Without anti-windup: an external saturation clips u; the integrator keeps growing.
pid_saturated = PID(Kp=5.0, Ki=1.0, Kd=3.0, tau=0.1)
sat = Saturation(-0.5, 0.5)

closed_loop_saturated = step >> feedback(pid_saturated >> sat >> plant)  # the same loop, closed on the open loop
closed_loop_saturated.plot_diagram()
closed_loop_saturated.compute_trajectory(tf=20)
closed_loop_saturated.plot_trajectory()
