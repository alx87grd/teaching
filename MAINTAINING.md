# Maintaining this repository

How the branches follow minilink, how the notebooks are checked, and what a new clone sets up.
The notebooks themselves are presented in [README.md](README.md); how files are placed and named,
and how their code reads, in [STYLE.md](STYLE.md).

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
