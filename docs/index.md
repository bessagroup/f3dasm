<p align="center">
  <img src="./img/logo.png" width="70%" />
</p>

---

# Summary
**f3dasm** introduces a general and user-friendly data-driven Python package for researchers and practitioners working on design and analysis of materials and structures.

<figure markdown="span">
  ![A cycle of four panels: design of experiments, data generation, machine learning and optimization. Each stage feeds the next, and optimization feeds new designs back into the design of experiments.](figures/svg/data-driven-process-light.svg#only-light)
  ![A cycle of four panels: design of experiments, data generation, machine learning and optimization. Each stage feeds the next, and optimization feeds new designs back into the design of experiments.](figures/svg/data-driven-process-dark.svg#only-dark)
  <figcaption>The data-driven process: f3dasm gives one interface to each stage of the cycle.</figcaption>
</figure>

---

# Quick Example

```python
from f3dasm.design import Domain
from f3dasm import (
    ExperimentData,
    create_sampler,
    create_optimizer,
    datagenerator,
)

# Define a 2D parameter space
domain = Domain()
domain.add_float(name='x0', low=-1.0, high=1.0)
domain.add_float(name='x1', low=-1.0, high=1.0)
domain.add_output('y')

# Sample, evaluate and optimize
data = ExperimentData(domain=domain)
data = create_sampler('random', seed=42).call(data=data, n_samples=20)

# The objective: the sphere function x0^2 + x1^2
@datagenerator(output_names='y')
def evaluator(x0: float, x1: float) -> float:
    return x0**2 + x1**2

evaluator.arm(data=data)
data = evaluator.call(data=data)

# create_optimizer returns an update-step Block for ask/tell optimizers;
# chain it with the evaluator and wrap in a LoopBlock for the iterations.
step = (create_optimizer('tpesampler', output_name='y') >> evaluator).loop(50)
step.arm(data=data)
data = step.call(data=data)
```

<figure markdown="span">
  ![Contour plot of the sphere function on the square from -1 to 1. Twenty hollow circles show the random initial samples. Fifty filled points show the TPE suggestions, colored from grey (early) to amber (late), and they gather near the center. A star marks the best point, near the origin.](figures/svg/quickstart-sphere-trajectory-light.svg#only-light)
  ![Contour plot of the sphere function on the square from -1 to 1. Twenty hollow circles show the random initial samples. Fifty filled points show the TPE suggestions, colored from grey (early) to amber (late), and they gather near the center. A star marks the best point, near the origin.](figures/svg/quickstart-sphere-trajectory-dark.svg#only-dark)
  <figcaption>One run of the Quick Example: TPE moves its suggestions toward the minimum at the origin.</figcaption>
</figure>

---

# Key Features

- **Modular design** — Flexible interfaces to easily integrate your own models and algorithms. [Learn more](notebooks/data-driven/blocks.ipynb)
- **Automatic data management** — The framework handles all I/O processes for you. [Learn more](notebooks/experimentdata/experimentdata.ipynb)
- **Easy parallelization** — Run experiments in parallel on local machines or HPC clusters. [Learn more](notebooks/data-driven/cluster.ipynb)
- **Built-in defaults** — Comes with [benchmark functions](defaults.md#implemented-benchmark-functions), [optimizers](defaults.md#implemented-optimizers), and [samplers](defaults.md#implemented-samplers) out of the box.
- **Hydra integration** — Manage experiment configurations with [Hydra](https://hydra.cc/). [Learn more](notebooks/hydra/usehydra.ipynb)

---

# Getting started
The best way to get started is to:

* Read the [overview](overview.md) section, containing a brief introduction to the framework and a statement of need.
* Understand the [core concepts](concepts.md) behind the framework.
* Follow the [installation instructions](installation.md) to get going!
* Check out the tutorials section, containing a collection of examples to get you familiar with the framework.

---

# Authorship & Citation
**f3dasm** is created and maintained by **Martin van der Schelling**[^1].

[^1]: PhD Candidate, Delft University of Technology.  
[Website](https://mpvanderschelling.github.io/) | [GitHub](https://github.com/mpvanderschelling/)

--8<-- ".citation.md"