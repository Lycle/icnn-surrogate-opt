using Serialization
using Distributed
addprocs(8)
@everywhere using Gogeta
# @everywhere using HiGHS
@everywhere using Gurobi

# In order to prevent Gurobi obtaining a new license for each solve
@everywhere const ENV = Ref{Gurobi.Env}()
@everywhere init_env!() = (ENV[] = Gurobi.Env(); nothing)
foreach(w -> remotecall_wait(init_env!, w), workers())

@everywhere include("../../src/bound.jl")
@everywhere include("../../src/branch.jl")
@everywhere include("../../src/envelope.jl")
@everywhere include("../../src/icnn_training.jl")
@everywhere include("../../src/util.jl")
@everywhere include("../../src/solver.jl")

@everywhere SOLVER[] = :gurobi

function setup_wine_bb(ns)
    n_wines_to_produce = ns
    n_vineyards = 5 * n_wines_to_produce
    feature_dim = 11

    xL = [4.6, 0.12, 0.0, 0.9, 0.012, 1.0, 6.0, 0.99007, 2.74, 0.33, 8.4]
    xU = [15.9, 1.58, 1.0, 15.5, 0.611, 72.0, 289.0, 1.00369, 4.01, 2.0, 14.9]

    # construct root model
    model = deserialize(joinpath(@__DIR__,
        "wine_root_model_$(n_wines_to_produce)_$(n_vineyards).jls"))
    set_optimizer(model, Gurobi.Optimizer)
    obj_orig = objective_function(model)

    model_json = joinpath(@__DIR__, "models/model_icnn.json")
    form_time = @elapsed begin
        for i in 1:n_wines_to_produce
            ICNN_incorporate!(model, model_json, model[:y][i], model[:x_f][i, :]...)
        end
    end
    println("Formulated root model (nw = $ns) in $(round(form_time, digits=3)) seconds")

    @objective(model, Max, -obj_orig)

    model[:x] = [
        [model[:x_f][i, j] for j in 1:feature_dim]
        for i in 1:n_wines_to_produce
    ]
    model[:z] = [model[:y][i] for i in 1:n_wines_to_produce]

    config_wine = Dict(
        "input_dim" => 11,
        "hidden_dims" => [20,20,20],
        "output_dim" => 1,
        "activation" => "relu",
        "use_skip_connections" => true,
        "use_convex_projection" => true
    )

    icnn_list = [load_model(model_json, config_wine) for _ in 1:n_wines_to_produce]

    lb = vcat(repeat(xL, n_wines_to_produce))
    ub = vcat(repeat(xU, n_wines_to_produce))
    box = Box(n_wines_to_produce * feature_dim, lb, ub)

    tree_status = TreeStatus(
        -Inf,
        nothing,
        NaN, NaN,
        [(box, 0)],
        false
    )

    return (; icnn_list, model, tree_status)
end

params = Dict{String,Any}(
    "log_to_console" => false,
)

for nw in 5:5
    println("=== Starting BB with nw = $nw ===")
    data = setup_wine_bb(nw)

    branch_and_bound(
        data.icnn_list,
        data.model,
        data.tree_status;
        parallel = true,
        gap_tol = 0.01,
        verbose = 1,
        params = params,
        var_sel = "width_interior",
        time_limit = 3600.0,
    )

    println()
end
