using Gogeta
using JuMP
using HiGHS
using CSV, DataFrames
using Random
using JSON
using Distributions
using Serialization

function build_wine_model(
    n_wines_to_produce;
    data_seed = 321,
    wine_csv = joinpath(@__DIR__, "data/red_wine_quality.csv"),
    budget_factor = 1.7
)

    # random seed and basic derived params
    rng = MersenneTwister(data_seed)
    n_vineyards = 5 * n_wines_to_produce

    # load data
    df = CSV.read(wine_csv, DataFrame)
    features = [
        "fixed.acidity","volatile.acidity","citric.acid","residual.sugar","chlorides",
        "free.sulfur.dioxide","total.sulfur.dioxide","density","pH","sulphates","alcohol"
    ]
    feature_dim = length(features)

    X = Matrix(df[:, features])
    quality = Vector{Float64}(df.quality)

    # pick vineyards
    rows = collect(1:size(X,1))
    shuffle!(rng, rows)

    lowq = Int[]
    for i in rows
        if quality[i] <= 5
            push!(lowq, i)
            if length(lowq) >= n_vineyards
                break
            end
        end
    end
    @assert length(lowq) == n_vineyards "Not enough low quality rows to pick vineyards"

    vineyard_features = Matrix(X[lowq, :])
    vineyard_limits   = rand(rng, Uniform(0.25, 0.35), n_vineyards)
    vineyard_costs    = rand(rng, Uniform(1.0, 2.0), n_vineyards)
    budget = budget_factor * n_wines_to_produce

    # build JuMP model
    model = Model(HiGHS.Optimizer)

    @variable(model, x_f[1:n_wines_to_produce, 1:feature_dim])
    @variable(model, 0 <= y[1:n_wines_to_produce] <= 10)
    @variable(model, b[1:n_wines_to_produce, 1:n_vineyards] >= 0)

    # feature mixing constraints
    for i in 1:n_wines_to_produce, j in 1:feature_dim
        @constraint(model, x_f[i,j] == sum(b[i,k] * vineyard_features[k,j] for k in 1:n_vineyards))
    end

    # blending sum equals one
    for i in 1:n_wines_to_produce
        @constraint(model, sum(b[i,k] for k in 1:n_vineyards) == 1)
    end

    # vineyard supply limits
    for k in 1:n_vineyards
        @constraint(model, sum(b[i,k] for i in 1:n_wines_to_produce) <= vineyard_limits[k])
    end

    # objective: cost minimisation
    @objective(model, Min,
        sum(sum(b[i,k] * vineyard_costs[k] for k in 1:n_vineyards)
            for i in 1:n_wines_to_produce)
    )

    # x_f bounds
    xL = [round(max(0, minimum(X[:, j]) - 0.1 * maximum(X[:, j])), digits=3)
          for j in 1:feature_dim]
    xU = [round(1.1 * maximum(X[:, j]), digits=3)
          for j in 1:feature_dim]

    for i in 1:n_wines_to_produce, j in 1:feature_dim
        @constraint(model, xL[j] <= x_f[i,j] <= xU[j])
    end

    # minimum quality requirement
    min_quality = rand(rng, Uniform(5.2, 5.5))
    for i in 1:n_wines_to_produce
        @constraint(model, y[i] >= min_quality)
    end

    # write to file
    outpath = joinpath(@__DIR__,
                       "wine_root_model_$(n_wines_to_produce)_$(n_vineyards).jls")
    serialize(outpath, model)
end

for n in 1:5
    build_wine_model(n)
end
