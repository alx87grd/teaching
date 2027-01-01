# To do

The course work that follows minilink's releases. minilink's own workboard plans library
features only; what a course does with them, and when, is here.

- [ ] **GMC714's names**: once minilink's v0.4 surface is settled, list every minilink name
  the GMC714 labs import or call, so minilink's teaching-surface test pins them; a lab needs
  no deep import. The labs still on pyro and what each needs are in minilink's
  `docs/plans/pyro-port-remaining.md` §6.
- [ ] **The Stable-Baselines3 notebook**, at the end of the GRO860 term: retire
  `reinforcement_learning/pendulum_value_iteration_vs_lqr_vs_ppo_sb3.ipynb` (and its entries
  in `tests/notebooks.json` and `courses/gro860.md`) once the course notes point only at the
  native twin; then decide `particle_gymnasium_environment.ipynb` and
  `gymnasium_interface.ipynb`.
- [ ] **The GRO860 notebooks' wording on `solve_steps`**
  (`dynamic_programming/grid_world_value_iteration.ipynb`,
  `dynamic_programming/double_integrator_minimum_time_value_iteration.ipynb` §4), when the
  course is next taught: the time-varying finite-horizon law is `solve()` on `horizon = N dt`;
  the cells and plots are unchanged.
- [ ] **Course-neutral labs**: the topic folders grow to 10–15 labs (objectives,
  prerequisites, time, starter and solution), classical control and robotics first, and a
  "For instructors" page (pin a version, open in Colab, adapt a lab, report a bug).
- [ ] **GMC714 lesson ideas**: toward the end of the course, maybe a class on how optimization
  addresses planning, control and estimation problems; and maybe a little more content on
  estimation.

## Following minilink's `core-simplification`

What minilink's branch `core-simplification` changed that a file here calls. The branch of the
same name here holds the fixes; the two merge into `dev` together.

- [x] **MPPI's input-change weight is `alpha`** (was `control_cost`), and **the grid world's
  loop engine is `method="loop"`** (was `backend="loop"`).
- [x] **`plant_run(trajectory, loop)` is gone**: the plant's part of a loop's trajectory is
  `trajectory.of("plant")` (`mpc/racecar_lqr_to_mpc.ipynb`).
- [ ] **A time constant is the number a plant states when it is built**: a notebook that
  changes a pendulum's mass or length afterwards and simulates without `dt` steps as for the
  catalog pendulum (`reinforcement_learning/pendulum_value_iteration_vs_lqr_vs_ppo.ipynb` and
  its `_sb3` twin). Nothing breaks; pass `dt=` or write
  `plant.solver_info["smallest_time_constant"]` if the finer step matters.
- `system.rollout_batch` is `system.compute_rollout_batch`: no file here calls it.

`main` pins minilink `0.4.0`; the next pin moves with minilink's next release
([MAINTAINING.md](MAINTAINING.md), "Branches and pins").
