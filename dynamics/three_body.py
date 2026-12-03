"""Three-body gravitational dynamics — nonlinear open-loop simulation."""

from minilink import ThreeBody

TF = 30.0
N_SAMPLES = 30000

three_body = ThreeBody(preset="figure_eight")

three_body.x0[0] = 0.9

traj = three_body.compute_trajectory(tf=TF, n_samples=N_SAMPLES)

# three_body.plot_trajectory()
three_body.animate(renderer="meshcat")
