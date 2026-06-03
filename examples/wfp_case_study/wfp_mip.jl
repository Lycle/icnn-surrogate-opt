using Dates
using JuMP
using HiGHS
using Gurobi
using Serialization

include("../../src/icnn_to_mip.jl")

for solver in [HiGHS.Optimizer, Gurobi.Optimizer], type in ["ICNN"], layers in [1,2], neurons in [10,50,100]
    start_time = now()
    println("=== Starting MIP with $(type) $(layers+1) layers and $neurons neurons each layer, solver=$(solver) ===")
    println("Start time: $(Dates.format(start_time, "yyyy-mm-dd HH:MM:SS"))")

    config = Dict(
        "input_dim" => 25,
        "hidden_dims" => [neurons for _ in 1:layers+1],
        "output_dim" => 1,
        "activation" => string(relu),
        "use_skip_connections" => type == "ICNN",
        "use_convex_projection" => type == "ICNN",
    );

    nn_model = load_model(joinpath(@__DIR__, "models/palatability_$(type)_$(layers)_$(neurons).json"), config);

    wfp_jump = deserialize(joinpath(@__DIR__, "wfp_root_model.jls"))
    set_optimizer(wfp_jump, solver)

    form_time = @elapsed begin
        ICNN_to_MIP!(wfp_jump, nn_model, [wfp_jump[:h_hat]], wfp_jump[:x_kilo]...; U_in=ones(25), L_in=zeros(25), bigM=1000);
    end
    @constraint(wfp_jump, wfp_jump[:y] == -wfp_jump[:h_hat]);

    set_optimizer_attribute(wfp_jump, "log_to_console", false)
    set_optimizer_attribute(wfp_jump, "threads", 8)
    set_optimizer_attribute(wfp_jump, "time_limit", 3600.0)

    logfile = joinpath(@__DIR__, "food_$(layers+1)_$(neurons)_$(solver)_$(type).log")
    if solver == HiGHS.Optimizer
        set_optimizer_attribute(wfp_jump, "log_file", logfile)
    elseif solver == Gurobi.Optimizer
        set_optimizer_attribute(wfp_jump, "LogFile", logfile)
    end

    opt_time = @elapsed optimize!(wfp_jump)

    ts = JuMP.termination_status(wfp_jump)
    ps = JuMP.primal_status(wfp_jump)
    nodes = MOI.get(wfp_jump, MOI.NodeCount())

    has_primal = JuMP.has_values(wfp_jump)   # true iff a primal incumbent exists
    best_bound = JuMP.objective_bound(wfp_jump)   # may be ±Inf
    
    println("Formulated in        $(round(form_time, digits=3)) seconds")
    println("Termination status:  ", ts)
    println("Primal status:       ", ps)
    println("Optimised in         $(round(opt_time, digits=3)) seconds")
    println("Explored nodes:      ", nodes)
    println("Avg time per node:   ", round(opt_time / max(nodes, 1), digits=4), " seconds")

    if has_primal
        obj_val = objective_value(wfp_jump)
        x_val = hcat(value.(wfp_jump[:x_kilo]))
        z_val = value(wfp_jump[:y])
        z_val_nn = nn_model(x_val)[1]

        println("Objective value:     ", round(obj_val, digits=6))
        x_str = join([string(round(v, digits=2)) for v in x_val], ", ")
        println("x values:            [", x_str, "]")
        println("z value (MIP):       ", round(z_val, digits=6))
        println("z value (NN):        ", round(-z_val_nn, digits=6))

    else
        # no primal incumbent
        if isfinite(best_bound)
            println("\nNo feasible incumbent found")
            println("Best bound (dual):   ", round(best_bound, digits=6))
        else
            println("No solution or bound available.")
        end
    end

end
