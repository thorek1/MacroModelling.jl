module EnzymeExt

import MacroModelling
import Enzyme
import Enzyme: EnzymeRules, Const, Duplicated, DuplicatedNoNeed, Active
import ChainRulesCore
import AxisKeys: KeyedArray

# The analytical `ChainRulesCore.rrule`s in `src/rrules.jl` are exposed as Enzyme reverse-mode rules.
# The model struct `ℳ` and the data are `Const`; the parameters (and for the filter-free loglikelihood the shocks and
# measurement error) are differentiated. Keyword arguments (algorithm, filter, tolerances, ...) are forwarded to the
# rrule unchanged.
#
# Two things dominate Enzyme's first-call compile time and are handled here and in `@enzyme_inference_barrier`
# (`src/options_and_caches.jl`):
# - Enzyme's type analysis of the deeply nested model struct (about 45 s). An empty type tree makes it an opaque pointer.
# - Enzyme re-infers the whole call tree below a differentiated method with its own uncached interpreter (minutes).
#   The methods that have a rule here end inference with an inference barrier.

Enzyme.typetree_inner(::Type{MacroModelling.ℳ}, ctx, dl, seen::Enzyme.TypeTreeTable) = Enzyme.TypeTree()

# `invokelatest` makes the rrule an opaque dynamic call: Enzyme then does not compile the (very large) rrule call tree.
# The keyword arguments of the function are passed on if the rrule accepts them. Options that only select between
# implementations of the same result (`caching`, `use_workspaces`) are not part of every rrule.
function rrule_with_kwargs(f, args::Tuple, kwarg_values, kwarg_keys)
    rrule_method = which(ChainRulesCore.rrule, Tuple{typeof(f), map(typeof, args)...})

    accepted = Base.kwarg_decl(rrule_method)

    accepts_all = any(name -> endswith(string(name), "..."), accepted)

    kept = [(name => value) for (name, value) in zip(kwarg_keys, Tuple(kwarg_values)) if accepts_all || name in accepted]

    return ChainRulesCore.rrule(f, args...; kept...)
end

# ── Helpers ──

# ∂shadow += cotangent
add_cotangent!(shadow::AbstractArray, ::ChainRulesCore.AbstractZero) = nothing
function add_cotangent!(shadow::AbstractArray, cotangent)
    shadow .+= cotangent
    return nothing
end
add_cotangent!(shadow::Vector{<:Vector}, cotangent::Vector) = foreach(add_cotangent!, shadow, cotangent)

# one entry of the reverse rule's return tuple per argument
argument_result(::Const, cotangent) = nothing
function argument_result(argument::Duplicated, cotangent)
    add_cotangent!(argument.dval, cotangent)
    return nothing
end
argument_result(argument::Active, cotangent) = cotangent isa ChainRulesCore.AbstractZero ? zero(argument.val) : Float64(cotangent)

# `cotangents[1]` belongs to the function itself. The explicit `ntuple` gives Enzyme a concretely typed return value.
function argument_results(arguments::Tuple, cotangents)
    return map(argument_result, arguments, ntuple(i -> cotangents[i + 1], Val(length(arguments))))
end

# the keyword arguments (algorithm, tolerances, ...) are never differentiated
EnzymeRules.inactive_kwarg(::typeof(MacroModelling.get_loglikelihood), args...; kwargs...) = nothing
EnzymeRules.inactive_kwarg(::typeof(MacroModelling.get_solution), args...; kwargs...) = nothing
EnzymeRules.inactive_kwarg(::typeof(MacroModelling.get_irf), args...; kwargs...) = nothing
EnzymeRules.inactive_kwarg(::typeof(MacroModelling.get_statistics), args...; kwargs...) = nothing

# ── Scalar-valued functions: get_loglikelihood ──

function scalar_augmented_primal(config, f, arguments::Tuple, kwargs)
    value, pullback = Base.invokelatest(rrule_with_kwargs, f, map(argument -> argument.val, arguments), values(kwargs), keys(kwargs))::Tuple{Float64, Any}

    primal = EnzymeRules.needs_primal(config) ? value : nothing

    # the pullback closure type is not concrete, so it is boxed to give the tape a concrete type
    return EnzymeRules.AugmentedReturn(primal, nothing, Ref{Any}(pullback))
end

function scalar_reverse(dret, pullback::Base.RefValue{Any}, arguments::Tuple)
    return argument_results(arguments, pullback[](dret.val))
end

const InitialState = Union{Const{<:Vector}, Duplicated{Vector{Float64}}, Duplicated{Vector{Vector{Float64}}}}

# argument annotations (after the model) of the supported get_loglikelihood methods
const LOGLIKELIHOOD_ARGUMENTS = (
    # (data, parameters)
    (:(Const{<:KeyedArray}), :(Duplicated{Vector{Float64}})),
    # (data, parameters by regime[, initial_state])
    (:(Const{<:KeyedArray}), :(Duplicated{Matrix{Float64}})),
    (:(Const{<:KeyedArray}), :(Duplicated{Matrix{Float64}}), :InitialState),
    # (data, parameters, shocks, measurement_error_std)
    (:(Const{<:KeyedArray}), :(Duplicated{Vector{Float64}}), :(Duplicated{Matrix{Float64}}), :(Active{Float64})),
    (:(Const{<:KeyedArray}), :(Duplicated{Vector{Float64}}), :(Duplicated{Matrix{Float64}}), :(Duplicated{Vector{Float64}})),
    (:(Const{<:KeyedArray}), :(Duplicated{Vector{Float64}}), :(Duplicated{Matrix{Float64}}), :(Duplicated{Matrix{Float64}})),
    # (data, parameters by regime, shocks, measurement_error_std[, initial_state])
    (:(Const{<:KeyedArray}), :(Duplicated{Matrix{Float64}}), :(Duplicated{Matrix{Float64}}), :(Active{Float64})),
    (:(Const{<:KeyedArray}), :(Duplicated{Matrix{Float64}}), :(Duplicated{Matrix{Float64}}), :(Duplicated{Vector{Float64}})),
    (:(Const{<:KeyedArray}), :(Duplicated{Matrix{Float64}}), :(Duplicated{Matrix{Float64}}), :(Duplicated{Matrix{Float64}})),
    (:(Const{<:KeyedArray}), :(Duplicated{Matrix{Float64}}), :(Duplicated{Matrix{Float64}}), :(Active{Float64}), :InitialState),
    (:(Const{<:KeyedArray}), :(Duplicated{Matrix{Float64}}), :(Duplicated{Matrix{Float64}}), :(Duplicated{Vector{Float64}}), :InitialState),
    (:(Const{<:KeyedArray}), :(Duplicated{Matrix{Float64}}), :(Duplicated{Matrix{Float64}}), :(Duplicated{Matrix{Float64}}), :InitialState),
)

for argument_types in LOGLIKELIHOOD_ARGUMENTS
    argument_names = [Symbol(:argument_, i) for i in eachindex(argument_types)]
    signature = [:($name::$type) for (name, type) in zip(argument_names, argument_types)]

    # concrete return type of the reverse rule: the gradient for `Active` arguments, `nothing` otherwise (the model is first)
    result_types = [type isa Expr && type.args[1] === :Active ? :Float64 : :Nothing for type in argument_types]
    return_type = :(Tuple{Nothing, $(result_types...)})

    @eval begin
        function EnzymeRules.augmented_primal(config::EnzymeRules.RevConfigWidth{1},
                                              func::Const{typeof(MacroModelling.get_loglikelihood)},
                                              ::Type{<:Active},
                                              model::Const{MacroModelling.ℳ},
                                              $(signature...);
                                              kwargs...)
            return scalar_augmented_primal(config, MacroModelling.get_loglikelihood, (model, $(argument_names...)), kwargs)
        end

        function EnzymeRules.reverse(config::EnzymeRules.RevConfigWidth{1},
                                     func::Const{typeof(MacroModelling.get_loglikelihood)},
                                     dret::Active,
                                     pullback::Base.RefValue{Any},
                                     model::Const{MacroModelling.ℳ},
                                     $(signature...);
                                     kwargs...)::$return_type
            return scalar_reverse(dret, pullback, (model, $(argument_names...)))
        end
    end
end

# ── Array-valued functions: get_solution (tuple of steady state and solution matrices), get_irf (3-d array) ──

function array_augmented_primal(config, f, ::Type{Result}, arguments::Tuple, kwargs) where Result
    value, pullback = Base.invokelatest(rrule_with_kwargs, f, map(argument -> argument.val, arguments), values(kwargs), keys(kwargs))::Tuple{Result, Any}

    primal = EnzymeRules.needs_primal(config) ? value : nothing

    shadow = Enzyme.make_zero(value)

    # the reverse rule reads the cotangent of the result from the shadow, which Enzyme accumulates into
    return EnzymeRules.AugmentedReturn(primal, EnzymeRules.needs_shadow(config) ? shadow : nothing, (Ref{Any}(pullback), shadow))
end

function array_reverse(tape::Tuple{Base.RefValue{Any}, Any}, arguments::Tuple)
    pullback, shadow = tape
    return argument_results(arguments, pullback[](shadow))
end

const SolutionResult = Tuple{Vector{Float64}, Vector{AbstractMatrix{Float64}}, Bool}

for (f, Result) in ((:get_solution, :SolutionResult), (:get_irf, :(Array{Float64,3})),
                       (:get_statistics, :(Dict{Symbol,AbstractArray{Float64}})))
    @eval begin
        function EnzymeRules.augmented_primal(config::EnzymeRules.RevConfigWidth{1},
                                              func::Const{typeof(MacroModelling.$f)},
                                              ::Type{<:Union{Duplicated, DuplicatedNoNeed}},
                                              model::Const{MacroModelling.ℳ},
                                              parameters::Duplicated{Vector{Float64}};
                                              kwargs...)
            return array_augmented_primal(config, MacroModelling.$f, $Result, (model, parameters), kwargs)
        end

        function EnzymeRules.reverse(config::EnzymeRules.RevConfigWidth{1},
                                     func::Const{typeof(MacroModelling.$f)},
                                     ::Type{<:Union{Duplicated, DuplicatedNoNeed}},
                                     tape::Tuple{Base.RefValue{Any}, Any},
                                     model::Const{MacroModelling.ℳ},
                                     parameters::Duplicated{Vector{Float64}};
                                     kwargs...)
            return array_reverse(tape, (model, parameters))
        end
    end
end

end # module
