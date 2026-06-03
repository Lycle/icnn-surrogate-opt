using Dates
using Gogeta
using Gurobi
using HiGHS
using JuMP

include("graph_structure_n_m.jl")
include("../../src/icnn_to_mip.jl")

function build_oil_mip_model(; nw::Int=12, nm::Int=2, ns::Int=2, 
                                type::String="ICNN",
                                solver=Gurobi.Optimizer)
    # sanity check
    @assert ns == nm "ns must equal nm"

    # constants and limits
    consts = scale_constants(nw, nm, ns)
    P_LIMS = consts[:P_LIMS]
    Q_OIL  = consts[:Q_OIL]
    GOR    = consts[:GOR]
    WCT    = consts[:WCT]
    WOR    = consts[:WOR]
    P_SEP  = consts[:P_SEP]

    Q_GAS   = (0.0, 10.0)
    Q_WATER = (0.0, 10.0)

    # build graph
    g = build_graph(nw, nm, ns)
    N, Nw, Nm, Ns, E, Ed, Er, Ein, Eout = g.N, g.Nw, g.Nm, g.Ns, g.E, g.Ed, g.Er, g.Ein, g.Eout
    sep_pos = Dict(Ns[k] => k for k in 1:length(Ns))

    # ICNN configs
    config_riser = Dict(
        "input_dim" => 4,
        "hidden_dims" => [50, 50],
        "output_dim" => 1,
        "activation" => string(relu),
        "use_skip_connections" => type == "ICNN",
        "use_convex_projection" => type == "ICNN",
    )

    config_well = Dict(
        "input_dim" => 1,
        "hidden_dims" => [20, 20],
        "output_dim" => 1,
        "activation" => string(relu),
        "use_skip_connections" => type == "ICNN",
        "use_convex_projection" => type == "ICNN",
    )

    # model definition
    model = Model(solver)
    set_optimizer_attribute(model, "threads", 8)
    set_optimizer_attribute(model, "log_to_console", false)
    set_optimizer_attribute(model, "time_limit", 3600.0)

    logfile = joinpath(@__DIR__, "oil_$(nm)_$(nw)_$(solver)_$(type).log")
    if solver == HiGHS.Optimizer
        set_optimizer_attribute(model, "log_file", logfile)
    elseif solver == Gurobi.Optimizer
        set_optimizer_attribute(model, "LogFile", logfile)
    end

    @variable(model, p[N])
    @variable(model, q[E, C])
    @variable(model, y[Ed], Bin)
    @objective(model, Max, 0)

    # mass balance
    @constraint(model, [c in C, i in Nm],
        sum(q[e, c] for e in Ein[i]) == sum(q[e, c] for e in Eout[i])
    )

    # riser ICNN and bounds
    @variable(model, gvar[e in Er])
    L_in = [0.0, 0.024, 0.0, 0.299867]
    U_in = [1.8,  1.92,  0.96, 2.09987]

    model_flowlines = load_model(joinpath(@__DIR__, "models/$(type)_flowline_1.json"), config_riser);
    for e in Er
        ICNN_to_MIP!(model, model_flowlines, [gvar[e]], q[e, 1], q[e, 2], q[e, 3], p[e[1]];
                     U_in=U_in, L_in=L_in, bigM=1000)
    end
    @constraint(model, [e in Er], p[e[2]] == gvar[e])

    # pressure drop and switching
    @constraint(model, [e in Ed], p[e[1]] - p[e[2]] <= (P_LIMS[e[1]][2] - P_LIMS[e[2]][1]) * (1 - y[e]))
    @constraint(model, [e in Ed], (-P_LIMS[e[2]][2] + P_LIMS[e[1]][1]) * (1 - y[e]) <= p[e[1]] - p[e[2]])
    @constraint(model, [i in Nw], sum(y[e] for e in Eout[i]) <= 1)

    # flow bounds
    @constraint(model, [e in Ed], y[e] * Q_OIL[e[1]][1] <= q[e, 1])
    @constraint(model, [e in Ed], q[e, 1] <= y[e] * Q_OIL[e[1]][2])
    @constraint(model, [e in Ed], y[e] * Q_GAS[1]   <= q[e, 2])
    @constraint(model, [e in Ed], q[e, 2] <= y[e] * Q_GAS[2])
    @constraint(model, [e in Ed], y[e] * Q_WATER[1] <= q[e, 3])
    @constraint(model, [e in Ed], q[e, 3] <= y[e] * Q_WATER[2])

    # pressure limits
    @constraint(model, [i in N], P_LIMS[i][1] <= p[i] <= P_LIMS[i][2])

    # wells
    @variable(model, fwell[i in Nw])
    model_wells = [load_model(joinpath(@__DIR__, "models/$(type)_well_$(mod(i - 1, 8) + 1).json"), config_well) for i in 1:length(Nw)];
    for (idx, i) in enumerate(Nw)
        ICNN_to_MIP!(model, model_wells[idx], [fwell[i]], p[i];
                     U_in=P_LIMS[i][2], L_in=P_LIMS[i][1], bigM=1000)
    end
    @constraint(model, [i in Nw], sum(q[e, 1] for e in Eout[i]) == -fwell[i])
    @constraint(model, [i in Nw], sum(q[e, 2] for e in Eout[i]) == GOR[i] * sum(q[e, 1] for e in Eout[i]))
    @constraint(model, [i in Nw], sum(q[e, 3] for e in Eout[i]) == WOR[i] * sum(q[e, 1] for e in Eout[i]))

    # fix separator pressures
    @constraint(model, [i in Ns], p[i] == P_SEP[sep_pos[i]])

    # objective: maximize oil up the risers
    @objective(model, Max, sum(q[e, 1] for e in Er))

    return model
end

for solver in [Gurobi.Optimizer, HiGHS.Optimizer], type in ["ICNN","NN"], nw in 6:12, nm in [2], ns in [2]
    start_time = now()
    println("=== Starting MIP with $(type), nw=$nw, ns=$ns, solver=$(solver) ===")
    println("Start time: $(Dates.format(start_time, "yyyy-mm-dd HH:MM:SS"))")

    model = build_oil_mip_model(type=type, nw=nw, nm=nm, ns=ns, solver=solver);

    opt_time = @elapsed optimize!(model)
    ts = JuMP.termination_status(model)
    ps = JuMP.primal_status(model)
    nodes = MOI.get(model, MOI.NodeCount())

    has_primal = JuMP.has_values(model)
    best_bound = JuMP.objective_bound(model)

    println("Type:                $type")
    println("Sizes (nw,nm,ns):    ($nw, $nm, $ns)")
    println("Termination status:  ", ts)
    println("Primal status:       ", ps)
    println("Optimised in         $(round(opt_time, digits=3)) seconds")
    println("Explored nodes:      ", nodes)
    println("Avg time per node:   ", round(opt_time / max(nodes, 1), digits=4), " seconds")

    if has_primal
        obj_val = JuMP.objective_value(model)
        println("Objective value:     ", round(obj_val, digits=6))
    else
        if isfinite(best_bound)
            println("No feasible incumbent found")
            println("Best bound (dual):   ", round(best_bound, digits=6))
        else
            println("No solution or bound available.")
        end
    end
    println()
end