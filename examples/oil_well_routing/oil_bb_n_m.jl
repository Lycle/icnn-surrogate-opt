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

#-------------------------------------ICNN---------------------------------------#

const nw = 8      
const nm = 2       
const ns = 2       # must equal nm

# Riser (indices 1–2)
config_riser = Dict(
        "input_dim" => 4,
        "hidden_dims" => [50, 50],
        "output_dim" => 1,
        "activation" => string(relu),
        "use_skip_connections" => true,
        "use_convex_projection" => true,
)

icnn_list = [begin
    model = load_model(joinpath(@__DIR__, "models/ICNN_flowline_1.json"), config_riser)
    model
end for _ in 1:ns]

# Well pipelines (indices 3–10)
config_well = Dict(
        "input_dim" => 1,
        "hidden_dims" => [20, 20],
        "output_dim" => 1,
        "activation" => string(relu),
        "use_skip_connections" => true,
        "use_convex_projection" => true,
)

for i in ns+1:ns+nw
    base_i = ((i - ns - 1) % 8) + 1
    model = load_model(joinpath(@__DIR__, "models/ICNN_well_$(base_i).json"), config_well)
    push!(icnn_list, model)
end

params = Dict{String,Any}(
    "log_to_console" => false,          
)

model = deserialize(joinpath(@__DIR__, "oil_root_model_$(ns)_$(nw).jls"))
set_optimizer(model, HiGHS.Optimizer)

#-----------------------------Branch and Bound setup------------------------------#
const P_LIMS = [
    (0.3, 1.65329),
    (0.3, 1.55873),
    (0.3, 1.76193),
    (0.3, 1.51174),
    (0.3, 1.44545),
    (0.3, 1.32290),
    (0.3, 1.62300),
    (0.3, 1.24020),
    (0.299867, 2.09987),
    (0.299867, 2.09987),
    (0.005022, 1.33179),
    (0.005022, 1.33179),
]
# cycle through base constants if nw > 8, or take first nw if smaller
p_lims_wellL = [P_LIMS[mod1(i, 8)][1] for i in 1:nw]
p_lims_wellU = [P_LIMS[mod1(i, 8)][2] for i in 1:nw]

lb = vcat(repeat([0.0, 0.024, 0.0, 0.299867], ns), p_lims_wellL)
ub = vcat(repeat([1.8, 1.92, 0.96, 2.09987], ns), p_lims_wellU)
box = Box(length(lb), lb, ub)

BRANCH_ORDER[] = make_branch_order(box)
ORDER_POS[]    = 1

root_dim = BRANCH_ORDER[][box.n]

tree_status = TreeStatus(
    -Inf,           # obj_lb: lower bound on the objective function
    nothing,        # x_optimal: optimal x values found so far
    NaN, NaN,
    [(box, 0)],     # bounds_to_branch: boxes to branch on
    false           # all_pruned: flag to indicate if all branches are pruned
)

@time branch_and_bound(icnn_list, model, tree_status;
                    parallel=true, gap_tol = 0.01, verbose=1, params=params, 
                    var_sel="width_node", time_limit=3600.0)

model_base = deserialize(joinpath(@__DIR__, "oil_root_model_$(ns)_$(nw).jls"))
set_optimizer(model_base, Gurobi.Optimizer)

for i in 1:length(model_base[:x])
    @constraint(model_base, model_base[:x][i] .== tree_status.x_optimal[i])
    println("x[$i] = ", tree_status.x_optimal[i])
    @constraint(model_base, model_base[:z][i] .== icnn_list[i](tree_status.x_optimal[i]))
    println("z[$i] = ", icnn_list[i](tree_status.x_optimal[i]))
end

optimize!(model_base)

println("Status: ", termination_status(model_base))
