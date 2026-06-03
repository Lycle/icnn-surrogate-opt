include("graph_structure_n_m.jl")
include("../../src/icnn_to_mip.jl")

using Gogeta
using Gurobi
using JuMP
using Serialization

const type = "ICNN"

# sizes
const nw = 8      
const nm = 2      
const ns = 2      # must equal nm

const Q_GAS   = (0.0, 10.0)
const Q_WATER = (0.0, 10.0)

const consts = scale_constants(nw, nm, ns)
const P_LIMS = consts[:P_LIMS]
const Q_OIL  = consts[:Q_OIL]
const GOR    = consts[:GOR]
const WCT    = consts[:WCT]
const WOR    = consts[:WOR]
const P_SEP  = consts[:P_SEP]

# graph
g = build_graph(nw, nm, ns)
const N  = g.N
const Nw = g.Nw
const Nm = g.Nm
const Ns = g.Ns
const E  = g.E
const Ed = g.Ed
const Er = g.Er
const Ein  = g.Ein
const Eout = g.Eout

# mapping from separator node index to its 1..ns position
const sep_pos = Dict(Ns[k] => k for k in 1:length(Ns))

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

# model
root_icnn_lp = Model(Gurobi.Optimizer)
# set_silent(root_icnn_lp)

@variable(root_icnn_lp, p[N])
@variable(root_icnn_lp, q[E, C])
@variable(root_icnn_lp, y[Ed], Bin)
@objective(root_icnn_lp, Max, 0)

# mass balance on manifolds (14b)
@constraint(root_icnn_lp, [c in C, i in Nm],
    sum(q[e, c] for e in Ein[i]) == sum(q[e, c] for e in Eout[i])
)

# riser ICNN and bounds (14c)
@variable(root_icnn_lp, gvar[e in Er])
L_in = [0.0, 0.024, 0.0, 0.299867]
U_in = [1.8,  1.92,  0.96, 2.09987]

model_flowlines_path = joinpath(@__DIR__, "models/$(type)_flowline_1.json")
for e in Er
    # one shared flowline model file works for all risers
    ICNN_incorporate!(root_icnn_lp, model_flowlines_path,
                    gvar[e], q[e, 1], q[e, 2], q[e, 3], p[e[1]])
    @constraint(root_icnn_lp, [j=1:3], L_in[j] <= q[e, j] <= U_in[j])
    @constraint(root_icnn_lp, L_in[4] <= p[e[1]] <= U_in[4])
end
@constraint(root_icnn_lp, [e in Er], p[e[2]] == gvar[e])

# pressure drop switching on well pipes (14d)
@constraint(root_icnn_lp, [e in Ed],
    p[e[1]] - p[e[2]] <= (P_LIMS[e[1]][2] - P_LIMS[e[2]][1]) * (1 - y[e]))
@constraint(root_icnn_lp, [e in Ed],
    (-P_LIMS[e[2]][2] + P_LIMS[e[1]][1]) * (1 - y[e]) <= p[e[1]] - p[e[2]])

# each well chooses at most one outgoing pipe (14e)
@constraint(root_icnn_lp, [i in Nw], sum(y[e] for e in Eout[i]) <= 1)

# phase bounds on well pipes (14f)
@constraint(root_icnn_lp, [e in Ed], y[e] * Q_OIL[e[1]][1] <= q[e, 1])
@constraint(root_icnn_lp, [e in Ed], q[e, 1] <= y[e] * Q_OIL[e[1]][2])
@constraint(root_icnn_lp, [e in Ed], y[e] * Q_GAS[1]   <= q[e, 2])
@constraint(root_icnn_lp, [e in Ed], q[e, 2] <= y[e] * Q_GAS[2])
@constraint(root_icnn_lp, [e in Ed], y[e] * Q_WATER[1] <= q[e, 3])
@constraint(root_icnn_lp, [e in Ed], q[e, 3] <= y[e] * Q_WATER[2])

# node pressure limits (14g)
@constraint(root_icnn_lp, [i in N], P_LIMS[i][1] <= p[i] <= P_LIMS[i][2])

# well ICNNs and oil balance (14h)
@variable(root_icnn_lp, fwell[i in Nw])
model_wells_path = Vector{Any}(undef, 8)
for i in 1:8
    model_wells_path[i] = joinpath(@__DIR__, "models/$(type)_well_$i.json")
end
for i in Nw
    # reuse the 8 well models by cycling indices
    base_i = ((i - 1) % 8) + 1
    ICNN_incorporate!(root_icnn_lp, model_wells_path[base_i],
                      fwell[i], p[i])
end
@constraint(root_icnn_lp, [i in Nw], sum(q[e, 1] for e in Eout[i]) == -fwell[i])

# gas and water ratios at wells (14i, 14j)
@constraint(root_icnn_lp, [i in Nw],
    sum(q[e, 2] for e in Eout[i]) == GOR[i] * sum(q[e, 1] for e in Eout[i]))
@constraint(root_icnn_lp, [i in Nw],
    sum(q[e, 3] for e in Eout[i]) == WOR[i] * sum(q[e, 1] for e in Eout[i]))

# fix separator pressures (14k)
@constraint(root_icnn_lp, [i in Ns], p[i] == P_SEP[sep_pos[i]])

# objective (14a): maximize oil up the risers
@objective(root_icnn_lp, Max, sum(q[e, 1] for e in Er))

root_icnn_lp[:x] = vcat(
    [ [root_icnn_lp[:q][e,1], root_icnn_lp[:q][e,2], root_icnn_lp[:q][e,3], root_icnn_lp[:p][e[1]]] for e in Er ],
    [ [root_icnn_lp[:p][i]] for i in Nw ],
)
root_icnn_lp[:z] = vcat(
    [ root_icnn_lp[:gvar][e] for e in Er ],
    [ root_icnn_lp[:fwell][i] for i in Nw ],
)

serialize(joinpath(@__DIR__, "oil_root_model_$(ns)_$(nw).jls"), root_icnn_lp)
