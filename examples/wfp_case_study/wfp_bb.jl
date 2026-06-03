using Distributed
addprocs(8)
using Serialization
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


# @everywhere SOLVER[] = :highs
@everywhere SOLVER[] = :gurobi

params = Dict{String,Any}(
    "OutputFlag" => 0,  
)

for layers in [1,2], neurons in [10,50,100]
    wfp_jump = deserialize(joinpath(@__DIR__, "wfp_root_model.jls"))
    set_optimizer(wfp_jump, Gurobi.Optimizer)
    obj_orig = objective_function(wfp_jump)
    
    println("=== Starting B&B with ICNN $(layers+1) layers and $neurons neurons each layer ===")
    @constraint(wfp_jump, wfp_jump[:y] == -wfp_jump[:h_hat]);
    form_time = @elapsed begin
        ICNN_incorporate!(wfp_jump, joinpath(@__DIR__, "models/palatability_ICNN_$(layers)_$(neurons).json"), wfp_jump[:h_hat], wfp_jump[:x_kilo]...);
    end
    println("Formulated root model in $(round(form_time, digits=3)) seconds")
    @objective(wfp_jump, Max, -obj_orig);

    config = Dict(
        "input_dim" => 25,
        "hidden_dims" => [neurons for _ in 1:layers+1],
        "output_dim" => 1,
        "activation" => string(relu),
        "use_skip_connections" => true,
        "use_convex_projection" => true,
    );

    model = load_model(joinpath(@__DIR__, "models/palatability_ICNN_$(layers)_$(neurons).json"), config);

    lb = zeros(25)
    ub = ones(25)
    box = Box(25, lb, ub)
    
    @constraint(wfp_jump, [i in eachindex(K)], lb[i] <= wfp_jump[:x_kilo][K[i]] <= ub[i])

    tree_status = TreeStatus(
        -Inf,           # obj_lb: lower bound on the objective function
        nothing,        # x_optimal: optimal x values found so far
        NaN, NaN,
        [(box, 0)],     # bounds_to_branch: boxes to branch on
        false           # all_pruned: flag to indicate if all branches are pruned
    )

    @time branch_and_bound(model, wfp_jump, tree_status;
                    parallel=false, verbose=0, params=params, 
                    var_sel="index")

end