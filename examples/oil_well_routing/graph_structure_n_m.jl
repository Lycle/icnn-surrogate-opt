# Flexible graph builder that preserves the 8-2-2 indexing convention
# wells:      1:nw
# manifolds:  nw+1 : nw+nm
# separators: nw+nm+1 : nw+nm+ns
#
# One riser per manifold to its corresponding separator:
# Er = [(Nm[1], Ns[1]), (Nm[2], Ns[2]), ...]

struct GraphSpec
    Nw::Vector{Int}
    Nm::Vector{Int}
    Ns::Vector{Int}
    N::Vector{Int}
    Ed::Vector{Tuple{Int,Int}}
    Er::Vector{Tuple{Int,Int}}
    E::Vector{Tuple{Int,Int}}
    Ein::Vector{Vector{Tuple{Int,Int}}}
    Eout::Vector{Vector{Tuple{Int,Int}}}
end

function build_graph(nw::Int=8, nm::Int=2, ns::Int=2)
    @assert nw ≥ 1 "Need at least one well"
    @assert nm ≥ 1 "Need at least one manifold"
    @assert ns ≥ 1 "Need at least one separator"
    @assert nm == ns "To keep one riser per manifold you must set nm == ns"

    # Node indices
    Nw = collect(1:nw)
    Nm = collect(nw+1 : nw+nm)
    Ns = collect(nw+nm+1 : nw+nm+ns)
    N  = vcat(Nw, Nm, Ns)

    # Well pipelines: each well → all manifolds
    Ed = vec([(i, m) for i in Nw, m in Nm])

    # Riser pipelines: one-to-one mapping manifold k → separator k
    Er = [(Nm[k], Ns[k]) for k in 1:nm]

    # All edges
    E = vcat(Ed, Er)

    # Inbound and outbound adjacency lists
    maxnode = last(N)
    Ein  = [Vector{Tuple{Int,Int}}() for _ in 1:maxnode]
    Eout = [Vector{Tuple{Int,Int}}() for _ in 1:maxnode]

    for (i,j) in E
        push!(Eout[i], (i,j))
        push!(Ein[j],  (i,j))
    end

    return GraphSpec(Nw, Nm, Ns, N, Ed, Er, E, Ein, Eout)
end

C = [1, 2, 3]  # oil, gas, water

### BASE CONSTANTS (for 8 wells, 2 manifolds, 2 separators) ###

const BASE_P_LIMS = [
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

const BASE_Q_OIL = [
    (0.0, 0.240734),
    (0.0, 0.284504),
    (0.0, 0.190091),
    (0.0, 0.162084),
    (0.0, 0.090637),
    (0.0, 0.232649),
    (0.0, 0.269781),
    (0.0, 0.323648),
]

const BASE_GOR = [1053.0, 805.0, 789.0, 790.0, 633.0, 745.0, 742.0, 759.0] .* 0.001
const BASE_WCT = [12.7, 23.7, 41.7, 55.4, 54.81, 27.0, 0.0, 0.0] .* 0.01
const BASE_P_SEP = [0.20, 0.30]


function scale_constants(nw::Int=8, nm::Int=2, ns::Int=2)
    @assert nw ≥ 1 "Need at least one well"
    @assert nm ≥ 1 "Need at least one manifold"
    @assert ns ≥ 1 "Need at least one separator"
    @assert nm == ns "To keep one riser per manifold, nm must equal ns"
    
    function cyclic_take(base::AbstractVector, n::Int)
        base[mod1.(1:n, length(base))]
    end

    # --- Base slices ---
    base_well = BASE_P_LIMS[1:8]
    base_mani = BASE_P_LIMS[9:10]
    base_sep  = BASE_P_LIMS[11:12]

    # --- Pressure limits for all nodes ---
    P_LIMS = vcat(
        cyclic_take(base_well, nw),
        cyclic_take(base_mani, nm),
        cyclic_take(base_sep,  ns)
    )

    # --- Well-specific constants (repeat or truncate as needed) ---
    Q_OIL = [(0.0, 0.0) for _ in 1:nw]
    base_qoil = BASE_Q_OIL
    for i in 1:nw
        Q_OIL[i] = base_qoil[mod1(i, length(base_qoil))]
    end

    GOR = cyclic_take(BASE_GOR, nw)
    WCT = cyclic_take(BASE_WCT, nw)
    WOR = [wct / (1 - wct) for wct in WCT]

    # --- Separator pressures ---
    P_SEP = cyclic_take(BASE_P_SEP, ns)

    return Dict(
        :P_LIMS => P_LIMS,
        :Q_OIL  => Q_OIL,
        :GOR    => GOR,
        :WCT    => WCT,
        :WOR    => WOR,
        :P_SEP  => P_SEP
    )
end
