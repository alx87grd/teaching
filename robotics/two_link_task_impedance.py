"""Two-link arm driven by an end-effector impedance."""

import numpy as np

from minilink import Step, TaskImpedance, TwoLinkManipulator

p0 = np.array([0.5, 0.5])
p1 = np.array([-0.5, 0.5])
STEP_TIME = 4.0
TF = 12.0

plant = TwoLinkManipulator()
plant.x0 = np.zeros(4)

ref = Step(initial_value=p0, final_value=p1, step_time=STEP_TIME)

ctl = TaskImpedance(
    plant,
    gravity_comp=False,
    Kp=[120.0, 120.0],
    Kd=[12.0, 12.0],
    show_task_force=True,
    task_force_scale=0.005,
)

closed_loop = ref >> ctl @ plant

closed_loop.plot_diagram()
closed_loop.compute_trajectory(tf=TF)
closed_loop.plot_trajectory()
closed_loop.plot_trajectory(signals=((ref, "y"), (plant, "p")))
closed_loop.animate()
