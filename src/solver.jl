using HiGHS
using Gurobi
using JuMP

const SOLVER = Ref(:highs)   # or :gurobi
const SOLVER_PARAMS = Ref(Dict{String,Any}())

# --- env helpers ---
const SEQ_ENV = Ref{Union{Nothing,Gurobi.Env}}(nothing)
get_seq_env() = (SEQ_ENV[] === nothing && (SEQ_ENV[] = Gurobi.Env()); SEQ_ENV[])

function _apply_params_to_model!(model::JuMP.Model, d::Dict{String,Any})
    for (k,v) in d
        set_optimizer_attribute(model, k, v)
    end
    model
end

# One call to sync: start time, verbosity, and solver params (per process)
function _set_run_config!(t0::Float64, v::Int, d::AbstractDict{String,<:Any})
    T0[] = t0
    VERBOSITY[] = v
    SOLVER_PARAMS[] = Dict{String,Any}(d)
    nothing
end

# Returns an OptimizerFactory that binds to the right Env and applies params
function optimiser_factory(parallel::Bool)
    if SOLVER[] == :gurobi
        # ENV pattern for Gurobi
        return parallel ?
            optimizer_with_attributes(() -> Gurobi.Optimizer(ENV[]), collect(pairs(SOLVER_PARAMS[]))...) :
            () -> Gurobi.Optimizer(get_seq_env())
    elseif SOLVER[] == :highs
        # HiGHS has no Env; also avoid oversubscription when parallel=true
        base = HiGHS.Optimizer
        if parallel
            # force 1 thread per worker; merge user params if any
            return optimizer_with_attributes(base, "threads" => 1, collect(pairs(SOLVER_PARAMS[]))...)
        else
            return optimizer_with_attributes(base, collect(pairs(SOLVER_PARAMS[]))...)
        end
    else
        error("Unknown solver in SOLVER[]")
    end
end