using Dates
using Gurobi
using HiGHS
using Serialization

include("../../src/icnn_to_mip.jl")

function run_wine_mip(
    n_wines_to_produce;
    type = "icnn",   # "icnn" or "nn"
    optimizer = HiGHS.Optimizer,
    threads = 8,
    time_limit = 3600.0,
    bigM = 1000.0
)

    # input dimension
    feature_dim = 11
    n_vineyards = 5 * n_wines_to_produce

    # bounds as provided
    xL = [4.6, 0.12, 0.0, 0.9, 0.012, 1.0, 6.0, 0.99007, 2.74, 0.33, 8.4]
    xU = [15.9, 1.58, 1.0, 15.5, 0.611, 72.0, 289.0, 1.00369, 4.01, 2.0, 14.9]

    # load base model
    base_model_path = joinpath(@__DIR__, "wine_root_model_$(n_wines_to_produce)_$(n_vineyards).jls")
    model = deserialize(base_model_path)
    set_optimizer(model, optimizer)

    # load ICNN or NN model
    model_json = joinpath(@__DIR__, "models/model_$(type).json")
    config_wine = Dict(
        "input_dim" => feature_dim,
        "hidden_dims" => [20,20,20],
        "output_dim" => 1,
        "activation" => "relu",
        "use_skip_connections" => type == "icnn",
        "use_convex_projection" => type == "icnn",
    )
    model_icnn = load_model(model_json, config_wine)

    # add ICNN encoding for each wine
    for i in 1:n_wines_to_produce
        ICNN_to_MIP!(
            model,
            model_icnn,
            [model[:y][i]],
            model[:x_f][i, :]...;
            U_in = xU,
            L_in = xL,
            bigM = bigM
        )
    end

    set_optimizer_attribute(model, "log_to_console", false)
    set_optimizer_attribute(model, "threads", threads)
    set_optimizer_attribute(model, "time_limit", time_limit)
    
    # create log file name
    logfile = joinpath(@__DIR__, "wine_$(n_wines_to_produce)_$(n_vineyards)_$(optimizer)_$(type).log")
    if optimizer == HiGHS.Optimizer
        set_optimizer_attribute(model, "log_file", logfile)
    elseif optimizer == Gurobi.Optimizer
        set_optimizer_attribute(model, "LogFile", logfile)
    end

    # solve
    opt_time = @elapsed optimize!(model)
    nodes = MOI.get(model, MOI.NodeCount())
    has_primal = JuMP.has_values(model)
    best_bound = JuMP.objective_bound(model)

    println("Termination status:  ", termination_status(model))
    println("Primal status:       ", primal_status(model))
    println("Optimised in         $(round(opt_time, digits=3)) seconds")
    println("Explored nodes:      ", nodes)
    println("Avg time per node:   ", round(opt_time / max(nodes, 1), digits=4))

    # print results if feasible
    if termination_status(model) == MOI.OPTIMAL ||
       termination_status(model) == MOI.FEASIBLE_POINT ||
       has_primal

        total_cost = objective_value(model)
        println("Total cost:          $(round(total_cost, digits=6))")

        for i in 1:n_wines_to_produce
            mix = [value(model[:b][i, k]) for k in 1:n_vineyards]
            wine_quality = value(model[:y][i])
            blend_sum = sum(mix)

        println("Wine $i quality:      $(round(wine_quality, digits=6)) with blend sum = $(round(blend_sum, digits=6))")
        end
    else
        println("No feasible solution found")
        println("Best bound = $best_bound")
    end

end

for solver in [HiGHS.Optimizer, Gurobi.Optimizer], type in ["nn"], nw in 1:5
    start_time = now()
    println("=== Starting MIP with $(type), nw=$nw, solver=$(solver) ===")
    println("Start time: $(Dates.format(start_time, "yyyy-mm-dd HH:MM:SS"))")
    run_wine_mip(nw; type=type, optimizer=solver)
    println()
end

