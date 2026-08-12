# ICNNs as surrogates in mathematical optimisation

This repository contains the data and Julia code accompanying the paper
**"Input convex neural networks as surrogates in mathematical optimisation"** (https://doi.org/10.48550/arXiv.2608.09707). It includes:

- utilities for training and loading input convex neural networks (ICNNs) with ReLU activations;
- a mixed-integer programming (MIP) reformulation for trained ICNNs;
- a linear programming (LP) based epigraph embedding for ICNNs through [`Gogeta.jl`](https://github.com/gamma-opt/Gogeta.jl);
- a specialised branch-and-bound method based on the strongest continuous relaxation of the ICNN formulation, namely, the convex hull of the ICNN's graph;
- three case studies: humanitarian food aid, oil well routing, and wine blending.

Data sources for each case study are documented in the accompanying paper.

## Directory layout

```text
.
|-- Project.toml
|-- src/
|   |-- icnn_training.jl   # ICNN model definition, training, JSON I/O
|   |-- icnn_to_mip.jl     # ReLU network to JuMP MIP formulation
|   |-- bound.jl           # branch-and-bound node state and result processing
|   |-- branch.jl          # box branching utilities
|   |-- envelope.jl        # concave-envelope relaxation generation
|   |-- solver.jl          # HiGHS/Gurobi solver selection helpers
|   `-- util.jl            # top-level branch_and_bound driver and helpers
`-- examples/
    |-- wfp_case_study/    # humanitarian food aid case study
    |-- oil_well_routing/  # oil well routing case study
    |-- wine_quality/      # wine blending case study
    `-- 1Dinput_squared/   # small illustrative example
```

## Usage notes

- **Stored artefacts.** JSON files (`*.json`) contain pre-trained network parameters (weights and biases) for NN surrogates. Serialised JuMP models (`*.jls`) contain pre-built root branch-and-bound models for each case study.

- **Solver configuration.** The computational experiments reported in the paper were conducted using either Gurobi (commercial) or HiGHS (open source). Parallel branch-and-bound runs use Julia `Distributed` workers. When using Gurobi, each worker requires its own `Gurobi.Env`.