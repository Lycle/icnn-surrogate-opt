function _add_envelope_constraints(icnn_lp, new_icnn_lp, box)

    bounds_matrix = generate_bounds_matrix(box)
    n = box.n  # Number of dimensions
    extreme_points = generate_extreme_combinations(bounds_matrix)
    num_extremes = size(extreme_points, 2)

    # define the icnn model
    new_icnn_lp = copy(new_icnn_lp)

    # define the output variable
    z = new_icnn_lp[:z]

    # define the input variable
    x = new_icnn_lp[:x]

    # define the constraints on input variable
    for i in 1:n
        @constraint(new_icnn_lp, bounds_matrix[1, i] <= x[i] <= bounds_matrix[2, i])
    end

    # Constraint 1: ai >= 0
    @variable(new_icnn_lp, a[1:num_extremes] >= 0)

    # Constraint 2: x = sum(ai * extreme_points_i)
    for j in 1:n
        @constraint(new_icnn_lp, x[j] == sum(a[i] * extreme_points[j, i] for i in 1:num_extremes))
    end

    # Constraint 3: z_k <= sum(ai * forwardpass(icnn_lp, extreme_points_i))
    extreme_point_values = [icnn_lp(extreme_points[:, i])[1] for i in 1:num_extremes]
    @constraint(new_icnn_lp, z .<= sum(a[i] * extreme_point_values[i] for i in 1:num_extremes))

    # Constraint 4: sum(ai) = 1
    @constraint(new_icnn_lp, sum(a) == 1)

    return new_icnn_lp
end

function _add_envelope_constraints_multi(icnn_list::Vector, root_icnn_lp, box)

    # define the icnn model
    new_icnn_lp = copy(root_icnn_lp)

    bounds_matrix = generate_bounds_matrix(box)

    # define the output/input variable
    z = new_icnn_lp[:z]
    x = new_icnn_lp[:x]

    is_vov = x isa AbstractVector{<:AbstractVector}

    # per-dimension surrogates:
    # where x is split into blocks and each block has its own surrogate and output
    if is_vov
        dims = length(x)
        dims_eachx = map(length, x)
        
        extreme_points_by_dim = Dict(
            dim => generate_extreme_combinations(bounds_matrix[:, sum(dims_eachx[1:dim-1]) + 1 : sum(dims_eachx[1:dim])]) 
            for dim in 1:dims
        )

        # define the constraints on input variable
        count = 0
        for dim in 1:dims, j in 1:dims_eachx[dim]
            count += 1
            @constraint(new_icnn_lp, bounds_matrix[1, count] <= x[dim][j] <= bounds_matrix[2, count])
        end

        # Constraint 1: ai >= 0, now 2D: a[extreme_point_index, dim_index]
        @variable(new_icnn_lp, a[dim=1:dims, ext=1:size(extreme_points_by_dim[dim], 2)] >= 0)

        # Constraint 2: x = sum(ai * extreme_points_i)
        for dim in 1:dims
            for j in 1:length(x[dim])
                @constraint(new_icnn_lp, x[dim][j] == sum(a[dim,i] * extreme_points_by_dim[dim][j, i] for i in 1:size(extreme_points_by_dim[dim], 2)))
            end
        end

        # Constraint 3: z_k <= sum(ai * forwardpass(icnn_lp, extreme_points_i))
        extreme_point_values = Dict{Int, Any}()
        for dim in 1:dims
            extreme_point_values[dim] = [icnn_list[dim](extreme_points_by_dim[dim][:, i])[1] for i in 1:size(extreme_points_by_dim[dim], 2)]
        end

        for dim in 1:dims
            @constraint(new_icnn_lp, z[dim] <= sum(a[dim,i] * extreme_point_values[dim][i] for i in 1:size(extreme_points_by_dim[dim], 2)))
        end

        # Constraint 4: sum(ai) = 1
        for dim in 1:dims
            @constraint(new_icnn_lp, sum(a[dim, i] for i in 1:size(extreme_points_by_dim[dim], 2)) == 1)
        end
    # multi-outputs on the same input: 
    # where multiple surrogates share the same input x and each gives one output component.
    else
        n = box.n  # Number of dimensions
        extreme_points = generate_extreme_combinations(bounds_matrix)
        num_extremes = size(extreme_points, 2)
        K = length(icnn_list)

        # define the constraints on input variable
        for i in 1:n
            @constraint(new_icnn_lp, bounds_matrix[1, i] <= x[i] <= bounds_matrix[2, i])
        end

        # Constraint 1: ai >= 0
        @variable(new_icnn_lp, a[1:num_extremes] >= 0)

        # Constraint 2: x = sum(ai * extreme_points_i)
        for j in 1:n
            @constraint(new_icnn_lp, x[j] == sum(a[i] * extreme_points[j, i] for i in 1:num_extremes))
        end

        # Constraint 3: z_k <= sum(ai * forwardpass(icnn_lp, extreme_points_i))
        V = Array{Float64}(undef, K, num_extremes)
        for i in 1:num_extremes
            xi = reshape(Float32.(extreme_points[:, i]), :, 1)
            for k in 1:K
                V[k, i] = icnn_list[k](xi)[1]
            end
        end
        @constraint(new_icnn_lp, [k=1:K], z[k] <= sum(a[i] * V[k, i] for i in 1:num_extremes))

        # Constraint 4: sum(ai) = 1
        @constraint(new_icnn_lp, sum(a) == 1)
    end

    return new_icnn_lp
end

function generate_relaxation(icnn_lp, root_icnn_lp, tree_status::TreeStatus)
    boxes_list = [box for (box, _) in tree_status.bounds_to_branch]
    model_builders = Vector{Function}(undef, length(boxes_list))

    for i in eachindex(boxes_list)
        current_box = boxes_list[i]
        model_builders[i] = (factory -> begin
            new_icnn_lp = icnn_lp isa Vector ?
                _add_envelope_constraints_multi(icnn_lp, root_icnn_lp, current_box) :
                _add_envelope_constraints(icnn_lp, root_icnn_lp, current_box)
            set_optimizer(new_icnn_lp, factory)  # <- factory used directly
            new_icnn_lp
        end)
    end
    return model_builders
end
