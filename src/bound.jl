using Distributed
using JuMP
using Printf

mutable struct NodeOptResult
    model_index::Int
    model_status::MOI.TerminationStatusCode
    obj_optimal::Real
    x_optimal::Union{Vector, Vector{Vector}, Nothing}
    z_optimal::Union{Real, Vector}
    a_values::Any  # Optional, can be removed if not needed
    icnn_z_optimal::Union{Real, Vector}
    gap::Real
    is_feasible::Bool
    is_pruned::Bool
end

mutable struct Box
    n::Int
    lb::Vector
    ub::Vector
end

mutable struct TreeStatus
    obj_lb::Real
    x_optimal::Union{Vector, Vector{Vector}, Nothing}
    gap::Float64                          # gap of the incumbent (if any)
    last_gap_min::Float64                 # min gap among nodes at the last processed depth
    bounds_to_branch::Vector{Tuple{Box, Int}}  # (box, dimension) pairs
    all_pruned::Bool
end

const VERBOSITY    = Ref{Int}(1)      # 0: silent, 1: compact, 2: detailed
const NODE_COUNTER = Ref{Int}(0)      # global node id across whole run
const T0           = Ref{Float64}(time())

logmsg(level::Int, msg) = VERBOSITY[] >= level && println(msg)
format_time() = @sprintf("%.2fs", time() - T0[])

# Column header (Gurobi-ish). Wrk = worker id (myid()).
function print_header()
    logmsg(1, @sprintf("%6s  %5s  %12s  %11s  %7s",
                       "Expl", "Depth", "Incumbent", "Infs", "Time"))
end

function solve_single_model(model_builder, icnn_model, model_index; 
                        gap_tol=0.01,parallel=false, depth::Int=0,
                        time_limit::Union{Nothing,Float64}=nothing)
    if !isnothing(time_limit) && (time() - T0[] > time_limit)
        return NodeOptResult(model_index, MOI.TIME_LIMIT, NaN, nothing, NaN,
                             nothing, NaN, NaN, false, true)
    end

    model = model_builder(optimiser_factory(parallel))
    
    logmsg(2, "\n----- Optimising Model $model_index (Worker $(myid()), Depth $depth) -----")
    optimize!(model)
    if !isnothing(time_limit) && (time() - T0[] > time_limit)
        return NodeOptResult(model_index, MOI.TIME_LIMIT, NaN, nothing, NaN,
                             nothing, NaN, NaN, false, true)
    end
    status = termination_status(model)
    logmsg(2, "Status: $status")

    if status == MOI.OPTIMAL
        obj_optimal = objective_value(model)
        x_optimal   = value.(model[:x])
        z_optimal   = value.(model[:z])
        a_values    = haskey(model, :a) ? value.(model[:a]) : nothing

        if z_optimal isa AbstractVector
            icnn_z_optimal = icnn_model(x_optimal)
            num = norm(z_optimal .- icnn_z_optimal)
            gap = num / max(norm(icnn_z_optimal), eps())
        else
            icnn_z_optimal = icnn_model(x_optimal)[1]
            den  = abs(icnn_z_optimal) > 1e-9 ? abs(icnn_z_optimal) : 1.0
            gap  = abs(z_optimal - icnn_z_optimal) / den
        end

        feas = gap <= gap_tol

        if VERBOSITY[] >= 2
            println("Objective value: ", obj_optimal)
            println("        x value: ", x_optimal)
            println("        z value: ", z_optimal)
            println("  icnn(x) value: ", icnn_z_optimal)
            println("           Infs: ", gap)
            if !feas
                println("Warning: Gap between z_optimal and icnn_z_optimal is greater than $gap_tol")
            end
        end

        return NodeOptResult(model_index, status, obj_optimal, x_optimal, z_optimal,
                             a_values, icnn_z_optimal, gap, feas, false)
    else
        return NodeOptResult(model_index, status, NaN, nothing, NaN, nothing, NaN, NaN, false, true)
    end
end

function solve_single_model_multi(model_builder, icnn_list, model_index; 
                                gap_tol::Float64 = 0.01, parallel::Bool=false, 
                                depth::Int=0, time_limit::Union{Nothing,Float64}=nothing)
    if !isnothing(time_limit) && (time() - T0[] > time_limit)
        return NodeOptResult(model_index, MOI.TIME_LIMIT, NaN, nothing, NaN,
                             nothing, NaN, NaN, false, true)
    end
    model = model_builder(optimiser_factory(parallel))

    logmsg(2, "\n----- Optimising Model $model_index (Worker $(parallel ? myid() : 1), Depth $depth) -----")
    optimize!(model)
    if !isnothing(time_limit) && (time() - T0[] > time_limit)
        return NodeOptResult(model_index, MOI.TIME_LIMIT, NaN, nothing, NaN,
                             nothing, NaN, NaN, false, true)
    end
    status = termination_status(model)
    logmsg(2, "Status: $status")    

    if status == MOI.OPTIMAL
        obj_optimal = objective_value(model)
        x_optimal   = [value.(xgrp) for xgrp in model[:x]]
        z_optimal   = value.(model[:z])
        a_values    = haskey(model, :a) ? value.(model[:a]) : nothing

        icnn_z_optimal = [icnn_list[j](x)[1] for (j, x) in enumerate(x_optimal)]
        den  = max.(abs.(icnn_z_optimal), eps())    # avoid div-by-zero
        gaps = abs.(z_optimal .- icnn_z_optimal) ./ den
        gap  = maximum(gaps)
        feas = gap <= gap_tol

        if VERBOSITY[] >= 2
            println("Objective value: ", obj_optimal)
            println("        x value: ", x_optimal)
            println("        z value: ", z_optimal)
            println("  icnn(x) value: ", icnn_z_optimal)
            println("           Infs: ", gap)
            if !feas
                @warn "Gap exceeds tolerance: gap = $gap > $gap_tol"
            end
        end

        return NodeOptResult(model_index, status, obj_optimal, x_optimal, z_optimal,
                             a_values, icnn_z_optimal, gap, feas, false)
    else
        return NodeOptResult(model_index, status, NaN, nothing, NaN, nothing, NaN, NaN, false, true)
    end
end

function solve_node_models_batch(model_builders, icnn;
                                 gap_tol::Float64 = 0.01,
                                 parallel::Bool=false, depth::Int=0,
                                 time_limit::Union{Nothing,Float64}=nothing)
    n = length(model_builders)

    # Count nodes globally (the only thing "Expl" needs)
    NODE_COUNTER[] += n

    if parallel
        payload = [(model_builders[i], i) for i in 1:n]
        return if icnn isa Vector
            # multi-ICNN path
            pmap(args -> solve_single_model_multi(args[1], icnn, args[2];
                                                  gap_tol=gap_tol, parallel=true, depth=depth,
                                                  time_limit=time_limit),
                 payload)
        else
            # single-ICNN path
            pmap(args -> solve_single_model(args[1], icnn, args[2];
                                            gap_tol=gap_tol, parallel=true, depth=depth,
                                            time_limit=time_limit),
                 payload)
        end
    else
        return if icnn isa Vector
            [solve_single_model_multi(mb, icnn, i; gap_tol=gap_tol,
                                      parallel=false, depth=depth, time_limit=time_limit)
             for (i, mb) in pairs(model_builders)]
        else
            [solve_single_model(mb, icnn, i; gap_tol=gap_tol,
                                      parallel=false, depth=depth, time_limit=time_limit)
             for (i, mb) in pairs(model_builders)]
        end
    end
end

const BRANCH_ORDER = Ref{Vector{Int}}()
const ORDER_POS    = Ref{Int}(1)

function next_dim!(box::Box)
    n = length(BRANCH_ORDER[])
    for _ in 1:n
        d = BRANCH_ORDER[][ORDER_POS[]]
        ORDER_POS[] = ORDER_POS[] % n + 1
        if box.ub[d] > box.lb[d]
            return d
        end
    end
    return BRANCH_ORDER[][1]  # fallback
end

make_branch_order(box::Box) = sortperm(box.ub .- box.lb; rev=true)

function process_results(results::AbstractVector{<:NodeOptResult}, tree_status::TreeStatus;
                        var_sel::String="width_node")
    box_tuples = tree_status.bounds_to_branch
    obj_lb     = tree_status.obj_lb
    x_optimal  = tree_status.x_optimal
    incumbent_gap   = tree_status.gap             # carry over (may be NaN)
    gap_vals        = Float64[]                   # collect gaps for this depth

    bounds_to_branch = Tuple{Box, Int}[]
    if var_sel == "width_level"
        next_dim = next_dim!(box_tuples[1][1])    # default next dim if needed
    end

    for i in eachindex(results)
        result = results[i]
        logmsg(2, "\nProcessing result for model $(result.model_index)")

        # Track gap range for this depth (only finite)
        if isfinite(result.gap)
            push!(gap_vals, float(result.gap))
        end

        if !result.is_pruned
            if result.is_feasible
                result.is_pruned = true # prune by optimality
                if isnothing(x_optimal) || result.obj_optimal > obj_lb
                    obj_lb = result.obj_optimal
                    x_optimal = result.x_optimal
                    incumbent_gap = result.gap
                    logmsg(2, "...Updated lower bound: $obj_lb (infs=$(result.gap))")
                end
            else
                if isfinite(obj_lb) && result.obj_optimal <= obj_lb
                    result.is_pruned = true
                    logmsg(2, "...Current branch is pruned by bound")
                else
                    current_box, current_dim = box_tuples[i]
                    # variable selection
                    if var_sel == "width_level"
                        dim = next_dim
                    elseif var_sel == "index"
                        dim = current_dim < current_box.n ? current_dim + 1 : 1
                    elseif var_sel == "interior"
                        width = (current_box.ub .+ current_box.lb) ./ 2
                        dist = abs.(width .- vcat(result.x_optimal...)) ./ abs.(width)
                        sorted_indices = sortperm(dist)
                        cutoff = max(2, ceil(Int, 0.25 * length(sorted_indices)))
                        candidate_indices = sorted_indices[1:cutoff]
                        dim = rand(candidate_indices)
                    elseif var_sel == "width_node"
                        dim = argmax(current_box.ub .- current_box.lb)
                    elseif var_sel == "width_interior"
                        widths = current_box.ub .- current_box.lb
                        max_width = maximum(widths)
                        candidate_indices = findall(w -> w ≈ max_width, widths)
                        # Compute how far each variable is from its bounds (relative distance)
                        lb, ub = current_box.lb, current_box.ub
                        x_opt = vcat(result.x_optimal...)
                        rel_dist = abs.((x_opt .- (lb .+ ub) ./ 2)) ./ (ub .- lb)
                        # For the tied widest dimensions, pick the one closest to midpoint
                        candidate_dists = rel_dist[candidate_indices]
                        dim = candidate_indices[argmin(candidate_dists)]
                    end
                    push!(bounds_to_branch, (current_box, dim))
                end
            end
        else
            logmsg(2, "...This branch is pruned by infeasibility")
        end
    end

    all_pruned = all(r -> r.is_pruned, results)
    last_gap_min = isempty(gap_vals) ? NaN : minimum(gap_vals)

    if VERBOSITY[] >= 2
        println("\nSummary:")
        if all_pruned
            println("\nAll nodes are pruned, no further branching needed")
            if !isnothing(x_optimal)
                println("\nOptimal solution found:")
                println("      x values: ", x_optimal)
                println("solution value: ", obj_lb)
            else
                println("\nNo feasible solution found")
                println("lower bound remains: ", obj_lb)
            end
        else
            println("\nFurther branching is required")
            println("Current lower bound: ", obj_lb)
            println()
        end
    end

    tree_status.obj_lb = obj_lb
    tree_status.x_optimal = x_optimal
    tree_status.gap = incumbent_gap
    tree_status.last_gap_min = last_gap_min
    tree_status.bounds_to_branch = bounds_to_branch
    tree_status.all_pruned = all_pruned
    return tree_status
end

function print_depth_line(depth::Int, ts::TreeStatus)
    explored = NODE_COUNTER[]  # total nodes explored/assigned up to this depth

    # Incumbent text
    inc_txt = isfinite(ts.obj_lb) && ts.obj_lb > -Inf ? @sprintf("%.6g", ts.obj_lb) : "-"

    # Gap text
    gap_txt =
        (isfinite(ts.obj_lb) && isfinite(ts.gap)) ? @sprintf("%.2f%%", 100*ts.gap) :
        (isfinite(ts.last_gap_min)) ?
            @sprintf("%.3f%%", 100*ts.last_gap_min) :
            "-"

    @printf("%6d  %5d  %12s  %11s  %7s\n",
            explored, depth, inc_txt, gap_txt, format_time())
end

function print_final_summary(tree_status::TreeStatus, depth::Int; parallel::Bool=false)
    total_time   = time() - T0[]
    explored     = NODE_COUNTER[]
    x_optimal   = tree_status.x_optimal
    best_obj     = tree_status.obj_lb
    best_bound   = tree_status.obj_lb
    workers      = parallel ? nworkers() : 1
    avail_threads = Sys.CPU_THREADS

    println()
    println(@sprintf("Explored %d nodes (depth %d) in %.2f seconds",
                     explored, depth, total_time))
    println(@sprintf("Avg time per node: %.4f seconds", total_time / max(explored, 1)))                 
    println(@sprintf("Thread count was %d (of %d available processors)", workers, avail_threads))
    println()
    if isfinite(best_obj)
        if tree_status.all_pruned
            println("Optimal solution found")
            println(@sprintf("Best objective %.12e, best bound %.12e",
                            best_obj, best_bound))
        else
            println("Best feasible solution found (not proven optimal)")
            println(@sprintf("Best bound %.12e",
                            best_bound))
        end
        println("      x values: ", x_optimal)
    else
        println("No feasible solution found")
    end
end
