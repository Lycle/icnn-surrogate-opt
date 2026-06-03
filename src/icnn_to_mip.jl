using JuMP

include("icnn_training.jl")

"""
Formulates the ICNN as a MIP into a JuMP model. The model parameters must be contained in a JSON file located at the given filepath OR in a Flux.Chain model.
"""

function ICNN_to_MIP!(
    jump::JuMP.Model,
    param_source::ICNN,
    output_var,
    input_vars...;
    U_in,
    L_in,
    compress=false,
    bound_tightening="fast",
    parallel=false,
    silent=false,
    U_out=nothing,
    L_out=nothing,
    bigM=10000
)
    
    icnn = param_source

    K = length(icnn.layers)  # number of layers (input layer not included)
    W = [icnn.layers[k].weight for k in 1:length(icnn.layers)]
    # FC biases
    b = [icnn.layers[k].bias for k in 1:length(icnn.layers)]
    # Skip connection layer weights
    skips = Vector{Union{Matrix{Float64},Nothing}}(undef, K)
    for k in 1:K
        sk = icnn.skip_layers[k]
        skips[k] = sk === nothing ? nothing : Array(sk.weight)  # (n_k, n0)
    end

    layers = 1:length(b)
    n_neurons = Dict{Int, Int}()
    n_neurons[0] = length(U_in)
    [n_neurons[layer] = length(b[layer]) for layer in layers]

    x = @variable(jump, [layer=union(0, layers), 1:n_neurons[layer]])
    s = @variable(jump, [layer=layers[1:end-1], 1:n_neurons[layer]])
    z = @variable(jump, [layer=layers[1:end-1], 1:n_neurons[layer]], Bin)
    @constraint(jump, [layer=layers[1:end-1], neuron=1:n_neurons[layer]], x[layer, neuron] >= 0)
    @constraint(jump, [layer=layers[1:end-1], neuron=1:n_neurons[layer]], s[layer, neuron] >= 0)

    input = [var for var in input_vars]
    @constraint(jump, [neuron=1:n_neurons[0]], x[0, neuron] == input[neuron])
    @constraint(jump, [neuron=1:n_neurons[0]], L_in[neuron] <= x[0, neuron] <= U_in[neuron])

    U_bounds = Vector{Vector}(undef, K)
    L_bounds = Vector{Vector}(undef, K)
   
    # ---- Big-M bounds ----
    # Normalize the bigM argument into per-layer magnitudes M⁺[ℓ], M⁻[ℓ]
    Mplus = Vector{Float64}(undef, K)
    Mminus = Vector{Float64}(undef, K)

    if bigM isa Number
        fill!(Mplus, float(bigM))
        fill!(Mminus, float(bigM))
    elseif bigM isa AbstractVector
        @assert length(bigM) == K "bigM vector must have length K=$K"
        for ℓ in 1:K
            Mplus[ℓ]  = float(bigM[ℓ])
            Mminus[ℓ] = float(bigM[ℓ])
        end
    elseif bigM isa Tuple
        @assert length(bigM) == 2 "bigM tuple must be (Mplus, Mminus)"
        M⁺, M⁻ = bigM
        if M⁺ isa Number
            fill!(Mplus, float(M⁺))
        else
            @assert length(M⁺) == K "Mplus vector must have length K=$K"
            for ℓ in 1:K; Mplus[ℓ] = float(M⁺[ℓ]); end
        end
        if M⁻ isa Number
            fill!(Mminus, float(M⁻))
        else
            @assert length(M⁻) == K "Mminus vector must have length K=$K"
            for ℓ in 1:K; Mminus[ℓ] = float(M⁻[ℓ]); end
        end
    else
        error("Unsupported bigM type. Use Number, Vector, or (Mplus, Mminus).")
    end

    U_bounds = Vector{Vector{Float64}}(undef, K)
    L_bounds = Vector{Vector{Float64}}(undef, K)
    for layer in 1:K
        U_bounds[layer] = fill(Mplus[layer],  n_neurons[layer])
        L_bounds[layer] = fill(-Mminus[layer], n_neurons[layer])
    end

    for layer in layers # 1...last layer
        for neuron in 1:n_neurons[layer]
            FC_sum = @expression(jump, sum(W[layer][neuron, neuron_last] * x[layer-1, neuron_last] for neuron_last in 1:n_neurons[layer-1]))
            # Skip contribution from input layer (anonymous expression or 0.0)
            SKIP_sum = if skips[layer] === nothing
                0.0
            else
                @expression(jump,
                    sum(skips[layer][neuron, j] * x[0, j] for j in 1:n_neurons[0])
                )
            end
            bias = b[layer][neuron]
            if layer == maximum(layers)
                @constraint(jump, x[layer, neuron] == FC_sum + SKIP_sum + bias)
                continue
            end

            @constraint(jump, x[layer, neuron] <= max(0, U_bounds[layer][neuron]) * z[layer, neuron])
            @constraint(jump, s[layer, neuron] <= max(0, -L_bounds[layer][neuron]) * (1-z[layer, neuron]))

            @constraint(jump, x[layer, neuron] - s[layer, neuron] == FC_sum + SKIP_sum + bias)
        end
    end

    # reference to output variable
    @constraint(jump, [k=1:n_neurons[maximum(layers)]], output_var[k] == x[maximum(layers), k])
end