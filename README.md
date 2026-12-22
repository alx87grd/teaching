# teaching

Notebooks to learn control, optimal control and reinforcement learning by running them: a
pendulum that swings up, a cart-pole that balances, a racecar that follows a track, a drone that
learns to fly. Each one explains a method, then runs it on a small system with
[minilink](https://github.com/alx87grd/minilink), a Python toolbox for dynamic systems and
control.

## Open a notebook

Click a notebook's **Open in Colab** badge below. It opens in Google Colab, in your browser:
nothing to install, a Google account is enough. Run the cells from the top; the first one
installs what the notebook needs. To keep your changes, save a copy in your Drive
(*File → Save a copy in Drive*).

## Following a course?

Your course's page lists its notebooks in the order of the course notes:

- [GRO860](courses/gro860.md), reinforcement learning and optimal control (Université de Sherbrooke)
- [GRO501](courses/gro501.md), classical control (Université de Sherbrooke)
- [GMC714](courses/gmc714.md), robotics: modelling, control and planning (Université de Sherbrooke)

## The notebooks, by topic

### Python basics

The tools every other notebook uses.

| Notebook | What it shows | |
| --- | --- | --- |
| [numpy_basics](python/numpy_basics.ipynb) | NumPy arrays and linear algebra | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/python/numpy_basics.ipynb) |
| [matplotlib_basics](python/matplotlib_basics.ipynb) | Plotting with Matplotlib | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/python/matplotlib_basics.ipynb) |
| [jax_basics](python/jax_basics.ipynb) | JAX: NumPy with automatic gradients | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/python/jax_basics.ipynb) |
| [numpy_vectorization_speed](python/numpy_vectorization_speed.ipynb) | The same multiplication with a Python loop, NumPy, JAX and PyTorch | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/python/numpy_vectorization_speed.ipynb) |

### Dynamics and simulation

| Notebook | What it shows | |
| --- | --- | --- |
| [ode_simulation](dynamics/ode_simulation.ipynb) | Simulating a nonlinear system, in open loop and in closed loop | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/dynamics/ode_simulation.ipynb) |
| [phase_plane_analysis](dynamics/phase_plane_analysis.ipynb) | Reading the behavior of a system, in open loop and in closed loop, on its phase plane | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/dynamics/phase_plane_analysis.ipynb) |

### Classical control

| Notebook | What it shows | |
| --- | --- | --- |
| [transfer_function_analysis](classical_control/transfer_function_analysis.ipynb) | Analysis of a transfer function, with NumPy and SciPy, python-control and minilink | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/classical_control/transfer_function_analysis.ipynb) |
| [frequency_response](classical_control/frequency_response.ipynb) | Bode, margins, Nyquist, root locus and step response | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/classical_control/frequency_response.ipynb) |
| [sensitivity_functions](classical_control/sensitivity_functions.ipynb) | Sensitivity functions, and the loop under disturbance and noise | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/classical_control/sensitivity_functions.ipynb) |

### State-space control

| Notebook | What it shows | |
| --- | --- | --- |
| [numpy_linear_systems](state_space_control/numpy_linear_systems.ipynb) | Linear multivariable systems with NumPy (in French) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/state_space_control/numpy_linear_systems.ipynb) |
| [cartpole_static_controller](state_space_control/cartpole_static_controller.ipynb) | Cart-pole balanced by a state feedback you write | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/state_space_control/cartpole_static_controller.ipynb) |
| [cartpole_dynamic_controller](state_space_control/cartpole_dynamic_controller.ipynb) | Cart-pole balanced by a controller with its own state | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/state_space_control/cartpole_dynamic_controller.ipynb) |
| [cartpole_lqr](state_space_control/cartpole_lqr.ipynb) | LQR on an infinite horizon, on a finite horizon, and along a trajectory | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/state_space_control/cartpole_lqr.ipynb) |
| [pole_placement_lqr_observers](state_space_control/pole_placement_lqr_observers.ipynb) | Pole placement, LQR, observers and LQG | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/state_space_control/pole_placement_lqr_observers.ipynb) |

### Robot arms

| Notebook | What it shows | |
| --- | --- | --- |
| [manipulator_equation](robotics/manipulator_equation.ipynb) | The matrices of a robot arm model, and the effect of each parameter | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/robotics/manipulator_equation.ipynb) |
| [two_link_task_kinematic](robotics/two_link_task_kinematic.ipynb) | Driving the end effector of a two-link arm with joint velocities | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/robotics/two_link_task_kinematic.ipynb) |
| [five_link_task_kinematic_nullspace](robotics/five_link_task_kinematic_nullspace.ipynb) | A redundant arm, and a second objective in the null space of its Jacobian | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/robotics/five_link_task_kinematic_nullspace.ipynb) |
| [two_link_joint_to_task_impedance](robotics/two_link_joint_to_task_impedance.ipynb) | Virtual springs on the joints, then on the end effector | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/robotics/two_link_joint_to_task_impedance.ipynb) |
| [two_link_joint_pid](robotics/two_link_joint_pid.ipynb) | Independent joint PIDs on a two-link arm | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/robotics/two_link_joint_pid.ipynb) |
| [two_link_custom_controller](robotics/two_link_custom_controller.ipynb) | A template to write and test your own feedback law | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/robotics/two_link_custom_controller.ipynb) |
| [drilling_robot_custom_controller](robotics/drilling_robot_custom_controller.ipynb) | A drilling robot and its contact forces, with a template to write your own law (in French) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/robotics/drilling_robot_custom_controller.ipynb) |
| [two_link_computed_torque](nonlinear_control/two_link_computed_torque.ipynb) | Computed torque: cancelling the dynamics of the arm with its model | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/nonlinear_control/two_link_computed_torque.ipynb) |
| [two_link_sliding_mode](nonlinear_control/two_link_sliding_mode.ipynb) | Sliding mode: a discontinuous torque that drives the arm onto a surface | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/nonlinear_control/two_link_sliding_mode.ipynb) |
| [pendulum_adaptive_control](nonlinear_control/pendulum_adaptive_control.ipynb) | Adaptive control: a pendulum's parameters estimated while it is controlled | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/nonlinear_control/pendulum_adaptive_control.ipynb) |

### Vehicles

| Notebook | What it shows | |
| --- | --- | --- |
| [kinematic_bicycle_lateral_custom_controller](vehicles/kinematic_bicycle_lateral_custom_controller.ipynb) | A template to write and test a lateral control law: phase planes, simulation, animation | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/vehicles/kinematic_bicycle_lateral_custom_controller.ipynb) |
| [dynamic_bicycle_oversteer_vs_understeer](vehicles/dynamic_bicycle_oversteer_vs_understeer.ipynb) | The same maneuver with an oversteering and an understeering car | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/vehicles/dynamic_bicycle_oversteer_vs_understeer.ipynb) |
| [plane_open_loop_flight](vehicles/plane_open_loop_flight.ipynb) | A planar plane: the lift curve of its wing and an open-loop flight | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/vehicles/plane_open_loop_flight.ipynb) |

### Optimization

| Notebook | What it shows | |
| --- | --- | --- |
| [line_sgd](optimization/line_sgd.ipynb) | Stochastic gradient descent on a line fit | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/optimization/line_sgd.ipynb) |
| [least_squares_vs_sgd](optimization/least_squares_vs_sgd.ipynb) | Fitting a function from samples: least squares and stochastic gradient descent | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/optimization/least_squares_vs_sgd.ipynb) |

### Trajectory optimization and MPC

| Notebook | What it shows | |
| --- | --- | --- |
| [cartpole_single_shooting](trajectory_optimization/cartpole_single_shooting.ipynb) | Single shooting: a cart-pole swing-up through the gradient of a rollout | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/trajectory_optimization/cartpole_single_shooting.ipynb) |
| [cartpole_collocation](trajectory_optimization/cartpole_collocation.ipynb) | Direct collocation: a cart-pole swing-up as a constrained optimization | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/trajectory_optimization/cartpole_collocation.ipynb) |
| [pendulum_collocation_trajectory_lqr](trajectory_optimization/pendulum_collocation_trajectory_lqr.ipynb) | Pendulum swing-up: a planned trajectory, then LQR feedback along it | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/trajectory_optimization/pendulum_collocation_trajectory_lqr.ipynb) |
| [pendulum_optimal_control_overview](trajectory_optimization/pendulum_optimal_control_overview.ipynb) | Five controllers for one pendulum swing-up: PD, LQR, value iteration, and a trajectory planned then followed | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/trajectory_optimization/pendulum_optimal_control_overview.ipynb) |
| [rotating_cartpole_rrt_to_collocation](trajectory_optimization/rotating_cartpole_rrt_to_collocation.ipynb) | A coarse plan from an RRT, then refined by direct collocation | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/trajectory_optimization/rotating_cartpole_rrt_to_collocation.ipynb) |
| [racecar_lqr_to_mpc](mpc/racecar_lqr_to_mpc.ipynb) | A racecar, from LQR to MPC | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/mpc/racecar_lqr_to_mpc.ipynb) |

### Dynamic programming

| Notebook | What it shows | |
| --- | --- | --- |
| [grid_world_value_iteration](dynamic_programming/grid_world_value_iteration.ipynb) | Exact dynamic programming on a grid world | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/dynamic_programming/grid_world_value_iteration.ipynb) |
| [pendulum_value_iteration](dynamic_programming/pendulum_value_iteration.ipynb) | Pendulum swing-up: the cost function and value iteration | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/dynamic_programming/pendulum_value_iteration.ipynb) |
| [pendulum_value_iteration_vs_lqr](dynamic_programming/pendulum_value_iteration_vs_lqr.ipynb) | Pendulum swing-up: value iteration against LQR | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/dynamic_programming/pendulum_value_iteration_vs_lqr.ipynb) |
| [double_integrator_minimum_time_value_iteration](dynamic_programming/double_integrator_minimum_time_value_iteration.ipynb) | Minimum-time positioning of a mass | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/dynamic_programming/double_integrator_minimum_time_value_iteration.ipynb) |
| [double_integrator_policy_evaluation](dynamic_programming/double_integrator_policy_evaluation.ipynb) | Evaluating a control law written by hand | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/dynamic_programming/double_integrator_policy_evaluation.ipynb) |
| [pendulum_cost_to_go_approximation](dynamic_programming/pendulum_cost_to_go_approximation.ipynb) | Approximating a cost-to-go with a function | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/dynamic_programming/pendulum_cost_to_go_approximation.ipynb) |

### Reinforcement learning

| Notebook | What it shows | |
| --- | --- | --- |
| [drone_ppo](reinforcement_learning/drone_ppo.ipynb) | A drone that learns to fly with PPO | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/reinforcement_learning/drone_ppo.ipynb) |
| [gymnasium_interface](reinforcement_learning/gymnasium_interface.ipynb) | A control problem seen through the Gymnasium interface | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/reinforcement_learning/gymnasium_interface.ipynb) |
| [particle_gymnasium_environment](reinforcement_learning/particle_gymnasium_environment.ipynb) | Lab: from a `step` function to a trained agent (in French) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/reinforcement_learning/particle_gymnasium_environment.ipynb) |
| [pendulum_value_iteration_vs_lqr_vs_ppo](reinforcement_learning/pendulum_value_iteration_vs_lqr_vs_ppo.ipynb) | Pendulum swing-up: value iteration, LQR and PPO compared | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/reinforcement_learning/pendulum_value_iteration_vs_lqr_vs_ppo.ipynb) |
| [pendulum_value_iteration_vs_lqr_vs_ppo_sb3](reinforcement_learning/pendulum_value_iteration_vs_lqr_vs_ppo_sb3.ipynb) | The same comparison, with Stable-Baselines3 | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alx87grd/teaching/blob/main/reinforcement_learning/pendulum_value_iteration_vs_lqr_vs_ppo_sb3.ipynb) |

## Python scripts

Some topics hold Python scripts rather than notebooks: short demos to run on your computer, that
open figures and animations.

| Folder | Topic |
| --- | --- |
| [discrete_time/](discrete_time) | Step diagrams, sampled and multi-rate loops |
| [nonlinear_control/](nonlinear_control) | Computed torque, sliding mode |
| [robotics/](robotics) | Manipulator kinematics and impedance control |
| [vehicles/](vehicles) | Vehicle models, guidance and path tracking |
| [auto_tuning/](auto_tuning) | Gains and weights tuned by the gradient of a closed-loop cost |
| [identification/](identification) | A model's parameters fitted to data |
| [mpc/](mpc) | MPC and MPPI |
| [motion_planning/](motion_planning) | RRT and RRT* |

## Run on your computer

With Python 3.10 or newer:

```bash
git clone https://github.com/alx87grd/teaching.git
cd teaching
pip install -r requirements.txt
python vehicles/racecar_pure_pursuit.py
```

Open a notebook with Jupyter or VS Code. minilink's
[README](https://github.com/alx87grd/minilink#readme) gives the full install, Graphviz
included, which draws the block diagrams.

## Found a mistake?

Open an [issue](https://github.com/alx87grd/teaching/issues), or tell your instructor. A bug
in the toolbox itself goes to [minilink](https://github.com/alx87grd/minilink/issues).

## For maintainers

How the branches follow minilink's releases and how the notebooks are checked:
[MAINTAINING.md](MAINTAINING.md). How notebooks and scripts are named and written:
[STYLE.md](STYLE.md).
