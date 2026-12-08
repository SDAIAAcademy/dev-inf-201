# Machine Learning Systems on One Machine: labs

Hands-on notebooks for the SDAIA Academy course **DEV-INF-201 Machine Learning Systems on One Machine**. Every lab works on the same two models of a fictional, unnamed field survey contractor: **the box reader**, a small classifier that reads handwritten digit boxes on scanned tally sheets, and **the row-order model**, a small decoder-only transformer that puts a row of readings back in record order. Each lab starts from a supplied reference state (the reference models are trained by the helper module the first time they are needed and cached), so no lab depends on an earlier one.

No lab calls a model over an API and none downloads model weights. Everything runs on a laptop processor; a free notebook GPU is an option for the capstone's second target, not a requirement.

## Quick start

**Google Colab.** Open a notebook from the table below. Its first cell clones this repository and installs `requirements-colab.txt` (the serving packages; Colab already has the framework).

**Locally** (Windows PowerShell, macOS or Linux; one command per line):

```
git clone https://github.com/SDAIAAcademy/dev-inf-201
cd dev-inf-201/labs
uv sync
uv run jupyter lab
```

`uv sync` creates the environment from `pyproject.toml`; `uv.lock` pins every version. On Windows, if the path of the environment gets too long, set `UV_PROJECT_ENVIRONMENT` to a short folder first (for example `$env:UV_PROJECT_ENVIRONMENT = "C:\venvs\dinf201"` in PowerShell).

**Quick mode.** Set `DINF_QUICK=1` (PowerShell: `$env:DINF_QUICK = "1"`) to make every lab smaller: 16-pixel boxes, fewer repetitions, shorter training. The numbers change; the lessons do not.

**Run files.** Every lab writes a run log to `labs/artifacts/` (or to the folder in `DINF_WORK`). Git ignores that folder. The run log records the machine (system, architecture, processors, versions, no vendor strings), the numbers you measured and every safety net that was used.

## Notebooks

| Day | Session | Lab | Notebook |
|---|---|---|---|
| 1 | Deployment paradigms | 1.1 Place the box reader on five targets | [`D1_1.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/dev-inf-201/blob/main/labs/D1_1.ipynb) |
| 1 | Roofline model | 1.2 Measure your roofs and place three kernels | [`D1_2.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/dev-inf-201/blob/main/labs/D1_2.ipynb) |
| 1 | The binding constraint | 1.3 Predict, then profile, a training step (graded) | [`D1_3.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/dev-inf-201/blob/main/labs/D1_3.ipynb) |
| 1 | Tensors and autograd | 1.4 Inside one training step | [`D1_4.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/dev-inf-201/blob/main/labs/D1_4.ipynb) |
| 2 | Eager, capture, compile | 2.1 Eager overhead and a captured graph | [`D2_1.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/dev-inf-201/blob/main/labs/D2_1.ipynb) |
| 2 | Training memory | 2.2 A memory budget by hand, then measured | [`D2_2.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/dev-inf-201/blob/main/labs/D2_2.ipynb) |
| 2 | Mixed precision, checkpointing | 2.3 Fit a training run into a fixed memory limit (graded) | [`D2_3.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/dev-inf-201/blob/main/labs/D2_3.ipynb) |
| 2 | Input pipelines | 2.4 Feed the step | [`D2_4.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/dev-inf-201/blob/main/labs/D2_4.ipynb) |
| 3 | Formats and quantisation | 3.1 Quantise by hand | [`D3_1.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/dev-inf-201/blob/main/labs/D3_1.ipynb) |
| 3 | Pruning and distillation | 3.2 Quantise, prune and distil the classifier and plot the Pareto frontier (graded) | [`D3_2.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/dev-inf-201/blob/main/labs/D3_2.ipynb) |
| 3 | Vectorisation, tiling, fusion | 3.3 Speed up a matrix multiply by vectorising, tiling and compiling (graded) | [`D3_3.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/dev-inf-201/blob/main/labs/D3_3.ipynb) |
| 3 | Benchmark hygiene | 3.4 A benchmark you can defend | [`D3_4.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/dev-inf-201/blob/main/labs/D3_4.ipynb) |
| 4 | Queueing under load | 4.1 Find the knee | [`D4_1.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/dev-inf-201/blob/main/labs/D4_1.ipynb) |
| 4 | Batching and caching | 4.2 Serve a small transformer with batching and a key-value cache, and load-test it (graded) | [`D4_2.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/dev-inf-201/blob/main/labs/D4_2.ipynb) |
| 4 | Energy per inference | 4.3 Joules per box | [`D4_3.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/dev-inf-201/blob/main/labs/D4_3.ipynb) |
| 4 | Two targets, one decision | 4.4 Ship, restrict or hold | [`D4_4.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/dev-inf-201/blob/main/labs/D4_4.ipynb) |

Solutions are in [`solutions/`](solutions/): the same notebooks with every exercise written. Open one only after your own attempt, and never during an AI-off task.

## How a lab works

- ✏️ **Exercise** cells raise `NotImplementedError` until you write them. The cell after each exercise is a **safety net**: if your exercise is not written yet, it uses the course's version so the rest of the lab still runs, and the run log records that it did. In a graded lab a step done by the safety net earns no mark.
- **AI-off** tasks are your first attempt without an assistant; **AI-tutor** means an assistant may explain an error or an idea but does not write your code.
- **Times depend on the machine.** Every time in a run log is a measurement on your laptop with whatever else was running; other numbers (parameter counts, operations, memory measured by the course's meter) are the same everywhere.

## Things to know

- **Compilation.** The default `torch.compile` backend needs a C++ compiler. A Windows laptop without build tools has none; Lab 2.1 then uses the `aot_eager` backend (graph capture without code generation) and says so in the run log. Lab 3.3 compiles its loops with Numba, which brings its own compiler.
- **Memory limits.** There is no small device in the room, so Lab 2.3 enforces its limit with the course's memory meter (`mlsys_lab.MemoryMeter`), which counts every tensor the framework makes on the processor. It is a faithful stand-in for a device that runs out of memory, not a device.
- **Serving.** Day 4 starts a small FastAPI server on `127.0.0.1` with a free port, in a separate process, and stops it at the end of the cell (`serving.Server` is a context manager). Nothing listens on another address. The load generator (`serving.load`) is the course's own: client threads on keep-alive connections, closed loop (a fixed number of clients) or open loop (random arrivals at a set rate, each latency counted from the moment the request was due).
- **Power.** Lab 4.3 reads a power counter where the operating system offers one and otherwise works from a stated power figure with a range; the run log says which.
- **Worker processes.** On Windows and macOS a data loader worker starts a fresh Python. The helper `mlsys_lab.worker_safe()` lets a lab run as a script as well as a notebook.

## Self-study modules

[`selfstudy/`](selfstudy/) holds the three auto-graded modules of the guided self-study: **M1** a tensor with gradients (pre-work), **M2** memory and roofline calculators (after Day 2) and **M3** integer arithmetic and percentiles (after Day 3). The last cell of each runs `grade.py`, which draws fresh random inputs and prints pass or FAIL per check, never an expected value. Their solutions are not in this repository.

## Capstone

[`capstone/`](capstone/BRIEF.md) holds the capstone brief, the requirement sheet and the templates for the benchmark report and the decision memo. There is no capstone solution here.

## Data

The boxes are the **UCI Optical Recognition of Handwritten Digits** data (Alpaydin and Kaynak, licence CC BY 4.0, <https://archive.ics.uci.edu/dataset/80/>), in the copy of 1,797 boxes that ships with scikit-learn. They are loaded at run time and never committed. The rows of the row-order model are synthetic. The case organisation, its region, targets and people are fictional and unnamed.

## For maintainers

The notebooks are generated from the percent-format sources in `labs/_src/` by `labs/_tools/py2nb.py` (`uv run python _tools/py2nb.py` from `labs/`), which also writes the solutions to `labs/solutions/`. Edit the sources, not the notebooks. Each source also runs as a script: `uv run python _src/D2_3.py` from `labs/`.
