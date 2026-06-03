# ICNNs as surrogates in mathematical optimisation

This repository contains the data and Julia code accompanying the paper
**"Input convex neural networks as surrogates in mathematical optimisation"**. It includes:

- utilities for training and loading input convex neural networks (ICNNs) with ReLU activations;
- a mixed-integer programming (MIP) reformulation for trained ICNNs;
- a linear programming (LP) based epigraph embedding for ICNNs through [`Gogeta.jl`](https://github.com/gamma-opt/Gogeta.jl);
- a specialised branch-and-bound method that exploits concave-envelope 
  relaxations of the ICNNs;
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

## Solver configuration

- Branch-and-bound scripts allow selection between `HiGHS` and `Gurobi` solvers via the `SOLVER` variable. Set `SOLVER[] = :highs` for open-source HiGHS or `SOLVER[] = :gurobi` for Gurobi. 
- Parallel branch-and-bound runs use Julia `Distributed` workers, with each worker requiring its own `Gurobi.Env` when using `Gurobi`.

## Stored artefacts

- JSON files (`*.json`) contain pre-trained network parameters (weights and biases) for NN surrogates.
- Serialised JuMP models (`*.jls`) contain pre-built root branch-and-bound models for each case study.