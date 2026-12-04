# teaching

Course notebooks for control, optimal control and reinforcement learning, built on
[minilink](https://github.com/alx87grd/minilink). Each notebook opens in Colab from its badge.

> **minilink version:** each branch installs one minilink, written in `requirements.txt` and in
> every notebook's Colab cell (see [Branches and pins](#branches-and-pins)).
>
> **Not yet the course's home:** until the end of the fall term the course notes link to the
> notebooks in minilink (`examples/teaching/`). Until then `main` here is not pinned and follows
> minilink's development branches; at the move it is pinned to a minilink release, a `dev` branch
> takes over the development, and the course links move here.

## Branches and pins

The three roles are the same in minilink, here and in the maintainer's workbench:

| Branch | Role | Installs | Must work |
| --- | --- | --- | --- |
| `main` | stable; **the public links** (course notes, PDFs, web pages) | a minilink release from PyPI (`minilink[full]==0.4.0`) | always |
| `dev` | beta | minilink `dev` | yes, fixed as soon as minilink `dev` changes |
| `dev-<name>` (`dev-consolidation`, a feature) | alpha | the minilink branch of the same name | may break |

Work flows `dev-<name>` → `dev` → `main`. A twin branch merges into `dev` with its minilink
twin; `dev` reaches `main` when minilink publishes a release, between terms. The pin is set in
one place:

```bash
python tests/set_minilink.py 0.4.0      # main: a release
python tests/set_minilink.py dev        # dev, or a twin branch by its name, or a commit
python tests/set_minilink.py --check    # CI: every notebook pins what requirements.txt pins
```

**A fix during a term** goes to `main`, whose links never change:

- a mistake in a notebook: branch from `main`, fix, CI runs the course, merge into `main`, then
  merge `main` into `dev`;
- a bug in minilink: a workaround in the notebook at once when possible; the fix in minilink
  as a patch release (`0.4.1`, fixes only, never an API change), then on a branch from `main`
  `python tests/set_minilink.py 0.4.1`, CI runs every notebook, merge into `main`.

The next Colab session installs the fix; an open one needs a runtime restart.

## Folders

One folder per chapter, in reading order. How files are placed and named, and how their code
reads: [STYLE.md](STYLE.md).

| Folder | Topic |
| --- | --- |
| `python/` | NumPy, Matplotlib and JAX basics |
| `dynamics/` | Modelling and simulation |
| `discrete_time/` | Step diagrams, sampled and multi-rate loops |
| `classical_control/` | Transfer functions, frequency response, sensitivity, PID |
| `state_space_control/` | State feedback, pole placement, LQR, observers, LQG |
| `nonlinear_control/` | Computed torque, sliding mode |
| `robotics/` | Manipulator kinematics and impedance |
| `vehicles/` | Vehicle models, guidance and path tracking |
| `optimization/` | The optimizer, least squares, stochastic gradient descent |
| `auto_tuning/` | Gains and weights tuned by the gradient of a closed-loop cost |
| `identification/` | A model's parameters fitted to data |
| `trajectory_optimization/` | Single shooting, collocation, a planned trajectory tracked |
| `mpc/` | MPC and MPPI |
| `dynamic_programming/` | Bellman, value iteration, policy evaluation, cost-to-go approximation |
| `motion_planning/` | RRT |
| `reinforcement_learning/` | Gymnasium, PPO, comparisons with DP and LQR |

## Courses

A course is a list, not a folder: `courses/<course>.md` links the notebooks its notes cite,
in the order of the notes. A notebook on an active course's list is not renamed or moved while
the course runs.

- [GRO860](courses/gro860.md), reinforcement learning and optimal control (UdeS)
- [GRO501](courses/gro501.md), classical control (UdeS)

## Checks

`tests/run_notebooks.py` runs the notebooks and fails on any cell error; per-notebook
timeouts and the long ones are in `tests/notebooks.json`. `tests/run_scripts.py` does the same
for the Python scripts of the topic folders, headless, with `tests/scripts.json`. CI
(`.github/workflows/notebooks.yml`) runs one job per course and one for the scripts on every
push and pull request, checks that every notebook pins what `requirements.txt` pins, and runs
every notebook and script each night (but a notebook marked `"ci": false` in
`tests/notebooks.json`), on `main` and on `dev` and `dev-alex` when they are ahead
of it.

A notebook or script run outside Jupyter, by hand or by an agent, sets `MINILINK_HEADLESS=1`
and `MPLBACKEND=Agg` so no figure, diagram or window opens on the screen (the first holds
minilink's own figures back, the second a script's `plt.show()`).

```bash
pip install -r requirements.txt
python tests/run_notebooks.py --course gro860
python tests/run_notebooks.py --topic state_space_control
python tests/run_notebooks.py --notebook cartpole_lqr
python tests/run_scripts.py --topic mpc
```

## Notebooks

Outputs are never stored in git: the `nbstripout` filter strips them at commit (`.gitattributes`).
A new clone sets the filter up once:

```bash
nbstripout --install --attributes .gitattributes
git config filter.nbstripout.clean '"python" -m nbstripout --extra-keys "metadata.kernelspec metadata.language_info metadata.colab metadata.accelerator cell.metadata.colab cell.metadata.id cell.metadata.outputId cell.metadata.executionInfo"'
```
