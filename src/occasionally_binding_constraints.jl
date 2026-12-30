@stable default_mode = "disable" begin


# ── Occasionally Binding Constraints (OBC) ───────────────────────────────────
#
# Self-contained OBC functions extracted from MacroModelling.jl.
# Struct definitions remain in structures.jl; default constants in default_options.jl.


# ── Parsing & transformation ─────────────────────────────────────────────────

check_for_dynamic_variables(ex::Int) = false
check_for_dynamic_variables(ex::Float64) = false
check_for_dynamic_variables(ex::Symbol) = occursin(r"₍₁₎|₍₀₎|₍₋₁₎",string(ex))

function check_for_dynamic_variables(ex::Expr)
    dynamic_indicator = Bool[]

    postwalk(x -> 
        x isa Expr ?
            x.head == :ref ? 
                occursin(r"^(ss|stst|steady|steadystate|steady_state){1}$"i,string(x.args[2])) ?
                    x :
                begin
                    push!(dynamic_indicator,true)
                    x
                end :
            x :
        x,
    ex)

    any(dynamic_indicator)
end


function transform_expression(expr::Expr)
    # Dictionary to store the transformations for reversing
    reverse_transformations = Dict{Symbol, Expr}()

    # Counter for generating unique placeholders
    unique_counter = Ref(0)

    # Step 1: Replace min/max calls and record their original form
    function replace_min_max(expr)
        if expr isa Expr && expr.head == :call && (expr.args[1] == :min || expr.args[1] == :max)
            # Replace min/max functions with a placeholder
            # placeholder = Symbol("minimal__P", unique_counter[])
            placeholder = :minmax__P
            unique_counter[] += 1

            # Store the original min/max call for reversal
            reverse_transformations[placeholder] = expr

            return placeholder
        else
            return expr
        end
    end

    # Step 2: Transform :ref fields in the rest of the expression
    function transform_ref_fields(expr)
        if expr isa Expr && expr.head == :ref && isa(expr.args[1], Symbol)
            # Handle :ref expressions
            if isa(expr.args[2], Number) || isa(expr.args[2], Symbol)           
                if expr.args[2] < 0
                    new_symbol = Symbol(expr.args[1], "__", abs(expr.args[2]))
                else
                    new_symbol = Symbol(expr.args[1], "_", expr.args[2])
                end
            else
                # Generate a unique placeholder for complex :ref
                unique_counter[] += 1
                placeholder = Symbol("__placeholder", unique_counter[])
                new_symbol = placeholder
            end

            # Record the reverse transformation
            reverse_transformations[new_symbol] = expr

            return new_symbol
        else
            return expr
        end
    end


    # Replace equality sign with minus
    function replace_equality_with_minus(expr)
        if expr isa Expr && expr.head == :(=)
            return Expr(:call, :-, expr.args...)
        else
            return expr
        end
    end

    # Apply transformations
    expr = postwalk(replace_min_max, expr)
    expr = postwalk(transform_ref_fields, expr)
    transformed_expr = postwalk(replace_equality_with_minus, expr)
    
    return transformed_expr, reverse_transformations
end


function reverse_transformation(transformed_expr::Expr, reverse_dict::Dict{Symbol, Expr})
    # Function to replace the transformed symbols with their original form
    function revert_symbol(expr)
        if expr isa Symbol && haskey(reverse_dict, expr)
            return reverse_dict[expr]
        else
            return expr
        end
    end

    # Revert the expression using postwalk
    reverted_expr = postwalk(revert_symbol, transformed_expr)

    return reverted_expr
end


function check_for_minmax(expr)
    contains_minmax = Bool[]

    postwalk(x -> 
                x isa Expr ?
                    x.head == :call ? 
                        (x.args[1] ∈ [:max,:min])::Bool ?
                            begin
                                push!(contains_minmax,true)
                                x
                            end :
                        x :
                    x :
                x,
    expr)

    any(contains_minmax)
end


function transform_obc(ex::Expr; avoid_solve::Bool = false)
    transformed_expr, reverse_dict = transform_expression(ex)

    eq = simplify_symbolic(transformed_expr)

    if avoid_solve || count_ops(eq) > 15
        soll = nothing
    else
        soll = solve_symbolically(eq, :minmax__P)
    end

    if !isnothing(soll) && !isempty(soll)
        sorted_minmax = Expr(:call, reverse_dict[:minmax__P].args[1], :($(reverse_dict[:minmax__P].args[2]) - $(soll[1])),  :($(reverse_dict[:minmax__P].args[3]) - $(soll[1])))
        return reverse_transformation(sorted_minmax, reverse_dict)
    else
        @error "Occasionally binding constraint not well-defined. See documentation for examples."
    end
end


function parse_occasionally_binding_constraints(equations_block; avoid_solve::Bool = false)
    eqs = []
    n_constraints = 0

    # Equations of an existing model (`update_equations!`) contain constraints
    # that are parsed already. Their numbers are taken.
    parsed = string(equations_block)
    next_constraint(n) = occursin("ᵒᵇᶜ⁺ꜝ" * super(string(n + 1)) * "ꜝ", parsed) || occursin("ᵒᵇᶜ⁻ꜝ" * super(string(n + 1)) * "ꜝ", parsed) ? next_constraint(n + 1) : n + 1

    for arg in equations_block.args
        if isa(arg,Expr)
            if check_for_minmax(arg) && occursin("χᵒᵇᶜ", string(arg))
                push!(eqs, arg)
                continue
            end

            if check_for_minmax(arg)
                arg_trans = transform_obc(arg)
            else
                arg_trans = arg
            end

            eq = postwalk(x -> 
                    x isa Expr ?
                        x.head == :call ? 
                            x.args[1] == :max ?
                                begin
                                    n_constraints = next_constraint(n_constraints)

                                    obc_vars_left = Expr(:ref, Meta.parse("χᵒᵇᶜ⁺ꜝ" * super(string(n_constraints)) * "ꜝˡ" ), 0)
                                    obc_vars_right = Expr(:ref, Meta.parse("χᵒᵇᶜ⁺ꜝ" * super(string(n_constraints)) * "ꜝʳ" ), 0)

                                    if !(x.args[2] isa Symbol) && check_for_dynamic_variables(x.args[2])
                                        push!(eqs, :($obc_vars_left = $(x.args[2])))
                                    else
                                        obc_vars_left = x.args[2]
                                    end

                                    if !(x.args[3] isa Symbol) && check_for_dynamic_variables(x.args[3])
                                        push!(eqs, :($obc_vars_right = $(x.args[3])))
                                    else
                                        obc_vars_right = x.args[3]
                                    end

                                    Expr(x.head, x.args[1], obc_vars_left, obc_vars_right)
                                end :
                            x.args[1] == :min ?
                                begin
                                    n_constraints = next_constraint(n_constraints)

                                    obc_vars_left = Expr(:ref, Meta.parse("χᵒᵇᶜ⁻ꜝ" * super(string(n_constraints)) * "ꜝˡ" ), 0)
                                    obc_vars_right = Expr(:ref, Meta.parse("χᵒᵇᶜ⁻ꜝ" * super(string(n_constraints)) * "ꜝʳ" ), 0)

                                    if !(x.args[2] isa Symbol) && check_for_dynamic_variables(x.args[2])
                                        push!(eqs, :($obc_vars_left = $(x.args[2])))
                                    else
                                        obc_vars_left = x.args[2]
                                    end

                                    if !(x.args[3] isa Symbol) && check_for_dynamic_variables(x.args[3])
                                        push!(eqs, :($obc_vars_right = $(x.args[3])))
                                    else
                                        obc_vars_right = x.args[3]
                                    end

                                    Expr(x.head, x.args[1], obc_vars_left, obc_vars_right)
                                end :
                            x :
                        x :
                    x,
            arg_trans)

            push!(eqs, eq)
        end
    end

    return Expr(:block, eqs...)
end


# The constraints `max(χˡ[0], χʳ[0]) = 0` (sign 1) or `min` (sign -1): positions
# of `χˡ` and `χʳ` in `var`, where both depend on endogenous variables.
function obc_constraints(var::Vector{Symbol})::Vector{Tuple{Int, Int, Float64}}
    constraints = Tuple{Int, Int, Float64}[]

    for (left_idx, left) in enumerate(var)
        name = string(left)
        (startswith(name, "χᵒᵇᶜ") && endswith(name, "ˡ")) || continue

        right_idx = findfirst(==(Symbol(replace(name, "ˡ" => "ʳ"))), var)
        isnothing(right_idx) && continue

        push!(constraints, (left_idx, right_idx, contains(name, "⁺") ? 1.0 : -1.0))
    end

    return constraints
end


# ── OBC flag processing ──────────────────────────────────────────────────────

function process_ignore_obc_flag(ignore_obc::Bool,
                                 𝓂::ℳ; 
                                 maxlog::Int = DEFAULT_MAXLOG)
    obc_model = length(𝓂.equations.obc_constraints) > 0

    if ignore_obc && !obc_model
        @info "`ignore_obc = true` has no effect because $(𝓂.model_name) has no occasionally binding constraints. Setting `ignore_obc = false`." maxlog = maxlog
        ignore_obc = false
    end

    return ignore_obc, obc_model && !ignore_obc
end


end # @stable
