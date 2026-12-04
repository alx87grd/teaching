# To do

The course work that follows minilink's releases. minilink's own workboard plans library
features only; what a course does with them, and when, is here.

- [ ] **GMC714's names**: once minilink's v0.4 surface is settled, list every minilink name
  the GMC714 labs import or call, so minilink's teaching-surface test pins them; a lab needs
  no deep import. The labs still on pyro and what each needs are in minilink's
  `docs/plans/pyro-port-remaining.md` §6.
- [ ] **The Stable-Baselines3 notebooks**, at the end of the GRO860 term: retire
  `reinforcement_learning/drone_ppo_sb3.ipynb` and
  `reinforcement_learning/pendulum_value_iteration_vs_lqr_vs_ppo_sb3.ipynb` (and their entries
  in `tests/notebooks.json` and `courses/gro860.md`) once the course notes point only at the
  native twins; then decide `particle_gymnasium_environment.ipynb` and
  `gymnasium_interface.ipynb`.
- [ ] **The GRO860 notebooks' wording on `solve_steps`**
  (`dynamic_programming/grid_world_value_iteration.ipynb`,
  `dynamic_programming/double_integrator_minimum_time_value_iteration.ipynb` §4), when the
  course is next taught: the time-varying finite-horizon law is `solve()` on `horizon = N dt`;
  the cells and plots are unchanged.
- [ ] **Course-neutral labs**: the topic folders grow to 10–15 labs (objectives,
  prerequisites, time, starter and solution), classical control and robotics first, and a
  "For instructors" page (pin a version, open in Colab, adapt a lab, report a bug).

The switch of this repository's `main` to minilink `0.4.0` is a step of minilink's v0.4
release (its `docs/plans/TODO.md` §1.10).
