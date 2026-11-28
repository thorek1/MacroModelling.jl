module EnzymeExt

import MacroModelling
import Enzyme
import Enzyme: EnzymeRules
import ChainRulesCore
import AxisKeys: KeyedArray

# The analytical `ChainRulesCore.rrule`s in `src/rrules.jl` are exposed as Enzyme reverse-mode rules.
# The model struct `ℳ` and the data are `Enzyme.Const`; only the parameter vector is differentiated.
# Keyword arguments (algorithm, filter, tolerances, ...) are forwarded to the rrule unchanged.

# ── get_loglikelihood(𝓂, data, parameters) → scalar ──

function EnzymeRules.augmented_primal(config::EnzymeRules.RevConfigWidth{1},
                                      func::Enzyme.Const{typeof(MacroModelling.get_loglikelihood)},
                                      ::Type{<:Enzyme.Active},
                                      model::Enzyme.Const{MacroModelling.ℳ},
                                      data::Enzyme.Const{<:KeyedArray},
                                      parameters::Enzyme.Duplicated{Vector{Float64}};
                                      kwargs...)
    loglikelihood, pullback = ChainRulesCore.rrule(MacroModelling.get_loglikelihood, model.val, data.val, parameters.val; kwargs...)

    primal::Union{Float64, Nothing} = EnzymeRules.needs_primal(config) ? loglikelihood::Float64 : nothing

    # the pullback closure type is not concrete, so it is boxed to give the tape a concrete type
    return EnzymeRules.AugmentedReturn{typeof(primal), Nothing, Base.RefValue{Any}}(primal, nothing, Ref{Any}(pullback))
end

function EnzymeRules.reverse(config::EnzymeRules.RevConfigWidth{1},
                             func::Enzyme.Const{typeof(MacroModelling.get_loglikelihood)},
                             dret::Enzyme.Active,
                             pullback::Base.RefValue{Any},
                             model::Enzyme.Const{MacroModelling.ℳ},
                             data::Enzyme.Const{<:KeyedArray},
                             parameters::Enzyme.Duplicated{Vector{Float64}};
                             kwargs...)
    parameter_gradient = pullback[](dret.val)[4]

    if !(parameter_gradient isa ChainRulesCore.AbstractZero)
        parameters.dval .+= parameter_gradient # ∂parameters += ∂loglikelihood * ∂loglikelihood/∂parameters
    end

    return (nothing, nothing, nothing)
end

end # module
