using Printf

function generate_extreme_combinations(bounds_matrix)
    dimensions = size(bounds_matrix, 2)
    num_combinations = 2^dimensions
    
    # Create a matrix to store all combinations
    # Each column will be one extreme point
    combinations = zeros(dimensions, num_combinations)
    
    # Generate all combinations of extreme points
    for i in 0:(num_combinations-1)
        binary = digits(i, base=2, pad=dimensions) # Convert to binary representation
        
        for dim in 1:dimensions
            # If the bit is 0, use lower bound; if 1, use upper bound
            idx = binary[dim] + 1 # 1-based indexing (1 for lb, 2 for ub)
            combinations[dim, i+1] = bounds_matrix[idx, dim]
        end
    end
    
    return combinations
end

wrap_existing_model(m) = function (_)
    return m
end

function branch_and_bound(icnn_lp, root_icnn_lp, tree_status::TreeStatus; 
                        parallel=false, gap_tol=0.01, verbose::Int=1, 
                        params::AbstractDict{String,<:Any}=Dict{String,Any}(),
                        var_sel::String="width", time_limit::Union{Nothing,Float64}=nothing)
    # logger globals
    VERBOSITY[] = verbose
    T0[] = time()       # set master start
    NODE_COUNTER[] = 0

    # install params on master
    if !isempty(params)
        SOLVER_PARAMS[] = copy(params)
    end

    # broadcast time + verbosity + params to workers (one call)
    if parallel && nworkers() > 1
        t0 = T0[]; v = VERBOSITY[]; d = SOLVER_PARAMS[]
        @sync for p in workers()
            @async remotecall_wait(_set_run_config!, p, t0, v, d)
        end
    end

    if VERBOSITY[] >= 1
        print_header()
    end

    # --- Root (depth 0) ---
    _apply_params_to_model!(root_icnn_lp, SOLVER_PARAMS[])
    root_builder = wrap_existing_model(root_icnn_lp)
    root_results = solve_node_models_batch([root_builder], icnn_lp;
                                        gap_tol=gap_tol, parallel=false, depth=0,
                                        time_limit=time_limit)
    tree_status = process_results(root_results, tree_status; var_sel=var_sel)

    if VERBOSITY[] >= 1
        print_depth_line(0, tree_status)
    end

    depth = 0

    while !tree_status.all_pruned
        if !isnothing(time_limit) && (time() - T0[] > time_limit)
            println(@sprintf("\nTime limit of %.1f seconds reached after exploring %d nodes",
                            time_limit, NODE_COUNTER[]))
            break
        end

        depth += 1
        logmsg(2, "\n##### Depth #$depth #####")

        tree_status.bounds_to_branch = branch_box(tree_status.bounds_to_branch)
        # println("Number of boxes to branch on at depth $depth: $(length(tree_status.bounds_to_branch))")
        new_icnn_lp_list = generate_relaxation(icnn_lp, root_icnn_lp, tree_status)
        # println("Generated $(length(new_icnn_lp_list)) node models at depth $depth")

        results = solve_node_models_batch(new_icnn_lp_list, icnn_lp;
                                        gap_tol=gap_tol, parallel=parallel,
                                        depth=depth, time_limit=time_limit)
        # println("Solved $(length(results)) node models at depth $depth")

        tree_status = process_results(results, tree_status; var_sel=var_sel)

        if VERBOSITY[] >= 1
            print_depth_line(depth, tree_status)
        end
    end

    if VERBOSITY[] >= 0
        # println(@sprintf("\nTerminated at Depth #%d in % seconds", depth, format_time()))
        print_final_summary(tree_status, depth; parallel=parallel)
    end

end

