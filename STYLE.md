# Style

How the files here are placed and named. The code inside each file follows minilink's
[RULES §6](https://github.com/alx87grd/minilink/blob/dev/docs/dev/RULES.md#6-what-evidence-does-it-owe)
(how a demo reads, the names in the code) and its rule 4.2 (imports), the same rules as
minilink's own demos; where this page and RULES disagree, RULES is the text.
How the prose is written is in [AGENTS.md](AGENTS.md#writing).

## Folders

One layer of folders, each a textbook chapter, of two kinds:

- **A method chapter** (`mpc/`, `reinforcement_learning/`) holds a method on any plant; a file
  goes where its main idea is, not its plant (a racecar MPC is in `mpc/`, a comparison with its
  newest method).
- **A domain chapter** (`robotics/`, `vehicles/`) holds a domain's models and the control that
  exists for it (impedance, path tracking, a vehicle's guidance cascade).
- **A chapter may start with one file when more of it is planned.** A folder splits when its
  files stop sorting into readable groups by name.
- **A course is a list** (`courses/<course>.md`), never a folder.

## File names

`<plant>[_<task>]_<method>[_<variant>]`, in snake_case, for notebooks and scripts alike: the
name says what the file does.

- **The plant** first, a noun, the class's own when there is one (`pendulum_`, `cartpole_`,
  `holonomic_robot_` for `HolonomicMobileRobot`).
- **The task** only when the same plant and method would collide or the task is the subject
  (`racecar_cone_avoidance_mppi`, `double_integrator_minimum_time_value_iteration`).
- **A file whose lesson is a concept is named by the concept** (`transfer_function_analysis`,
  `pole_placement_lqr_observers`): swapping two names must surprise a reader.
- **A comparison chains `_vs_`, a progression chains `_to_`,** in the order of the lesson
  (`pendulum_value_iteration_vs_lqr`, `racecar_lqr_to_mpc`).
- **`_sb3`** marks the Stable-Baselines3 version of a file of the same name.
- **The folder carries the topic:** the name does not repeat it.
- **One file per story:** a notebook or a script, not both, unless a good reason calls for both.

## Copies of minilink demos

A copy of a minilink demo may live here, frozen for a course, under the demo's name: the links
here stay stable for a term while minilink's demos change. It changes when a course needs it,
never to follow minilink. A file that is not a copy never takes a minilink demo's name.

## Notebooks

The first cell is a level-1 title that names the subject and the method, without a subtitle, then
the Colab badge, in every notebook. A notebook on an active course's list is not renamed or moved
while the course runs.
