# Compilation of symbolic expressions into in-place Julia functions.
#
# Replaces `Symbolics.build_function`. Shared subexpressions (nodes reached
# from more than one parent in the expression graph) are computed once into
# local temporaries, which is the common subexpression elimination that the
# interned node graph provides directly. Functions with a restricted real
# domain are called through NaN-returning versions, so that a steady state
# solver probing outside the domain sees `NaN` instead of a `DomainError`.

nan_safe_log(x::Real) = x < zero(x) ? x * NaN : log(x)
nan_safe_log2(x::Real) = x < zero(x) ? x * NaN : log2(x)
nan_safe_log10(x::Real) = x < zero(x) ? x * NaN : log10(x)
nan_safe_log1p(x::Real) = x < -one(x) ? x * NaN : log1p(x)
nan_safe_sqrt(x::Real) = x < zero(x) ? x * NaN : sqrt(x)
nan_safe_asin(x::Real) = abs(x) > one(x) ? x * NaN : asin(x)
nan_safe_acos(x::Real) = abs(x) > one(x) ? x * NaN : acos(x)
nan_safe_acosh(x::Real) = x < one(x) ? x * NaN : acosh(x)
nan_safe_atanh(x::Real) = abs(x) > one(x) ? x * NaN : atanh(x)
nan_safe_pow(x::Real, y::Integer) = x ^ y
nan_safe_pow(x::Real, y::Real) = x < zero(x) && !isinteger(y) ? (x + y) * NaN : x ^ y

const NAN_SAFE_FUNCTIONS = Dict{Symbol, Symbol}(
    :log => :nan_safe_log, :log2 => :nan_safe_log2, :log10 => :nan_safe_log10, :log1p => :nan_safe_log1p,
    :sqrt => :nan_safe_sqrt, :asin => :nan_safe_asin, :acos => :nan_safe_acos,
    :acosh => :nan_safe_acosh, :atanh => :nan_safe_atanh,
)

mutable struct SymbolicCodeWriter
    leaves::Dict{Symbol, Tuple{Int, Int}}
    use_counts::IdDict{SymbolicNode, Int}
    emitted::IdDict{SymbolicNode, Any}
    statements::Vector{Any}
    loaded_leaves::Dict{Symbol, Symbol}
    temporary_count::Int
end

function count_symbolic_uses!(counts::IdDict{SymbolicNode, Int}, node::SymbolicNode)
    stack = SymbolicNode[node]
    while !isempty(stack)
        n = pop!(stack)
        previous = get(counts, n, 0)
        counts[n] = previous + 1
        previous == 0 || continue
        n.kind ∈ (SYMBOLIC_NUMBER, SYMBOLIC_SYMBOL) && continue
        append!(stack, n.args)
    end
    return counts
end

function code_number(n::SymbolicNode)
    if n.exact
        denominator(n.rational) == 1 && return numerator(n.rational)
        return Float64(n.rational)
    end
    return n.value
end

function code_leaf(w::SymbolicCodeWriter, name::Symbol)
    haskey(w.loaded_leaves, name) && return w.loaded_leaves[name]
    haskey(w.leaves, name) || return name
    argument, index = w.leaves[name]
    local_name = Symbol("leaf_", length(w.loaded_leaves) + 1)
    push!(w.statements, :($local_name = $(Symbol("input_", argument))[$index]))
    w.loaded_leaves[name] = local_name
    return local_name
end

function code_signed_term(w::SymbolicCodeWriter, term::SymbolicNode)
    if term.kind == SYMBOLIC_NUMBER && term.value < 0
        return true, code_number(symbolic_negate(term))
    end
    if term.kind == SYMBOLIC_PRODUCT && is_symbolic_number(term.args[1]) && term.args[1].value < 0
        positive = symbolic_negate(term)
        return true, code_expression(w, positive)
    end
    return false, code_expression(w, term)
end

function code_node(w::SymbolicCodeWriter, node::SymbolicNode)
    if node.kind == SYMBOLIC_SUM
        expr = nothing
        for term in node.args
            negative, term_expr = code_signed_term(w, term)
            if expr === nothing
                expr = negative ? Expr(:call, :-, term_expr) : term_expr
            elseif negative
                expr = Expr(:call, :-, expr, term_expr)
            else
                expr = Expr(:call, :+, expr, term_expr)
            end
        end
        return expr
    elseif node.kind == SYMBOLIC_PRODUCT
        numerator_factors = Any[]
        denominator_factors = Any[]
        for f in node.args
            if f.kind == SYMBOLIC_NUMBER
                pushfirst!(numerator_factors, code_number(f))
            elseif f.kind == SYMBOLIC_POWER && is_exact_integer(f.args[2]) && f.args[2].value < 0
                denominator = symbolic_power(f.args[1], symbolic_negate(f.args[2]))
                push!(denominator_factors, code_expression(w, denominator))
            else
                push!(numerator_factors, code_expression(w, f))
            end
        end
        numerator_expr = isempty(numerator_factors) ? 1 :
                         length(numerator_factors) == 1 ? numerator_factors[1] :
                         Expr(:call, :*, numerator_factors...)
        isempty(denominator_factors) && return numerator_expr
        denominator_expr = length(denominator_factors) == 1 ? denominator_factors[1] : Expr(:call, :*, denominator_factors...)
        return Expr(:call, :/, numerator_expr, denominator_expr)
    elseif node.kind == SYMBOLIC_POWER
        base, exponent = node.args
        base_expr = code_expression(w, base)
        if is_exact_integer(exponent)
            return Expr(:call, :^, base_expr, Int(exponent.rational.num))
        elseif exponent.kind == SYMBOLIC_NUMBER && exponent.exact && exponent.rational == 1 // 2
            return Expr(:call, :nan_safe_sqrt, base_expr)
        end
        return Expr(:call, :nan_safe_pow, base_expr, code_expression(w, exponent))
    end

    args = Any[code_expression(w, a) for a in node.args]
    node.name ∈ (:&&, :||) && return Expr(node.name, args...)
    return Expr(:call, get(NAN_SAFE_FUNCTIONS, node.name, node.name), args...)
end

function code_expression(w::SymbolicCodeWriter, node::SymbolicNode)
    node.kind == SYMBOLIC_NUMBER && return code_number(node)
    node.kind == SYMBOLIC_SYMBOL && return code_leaf(w, node.name)
    haskey(w.emitted, node) && return w.emitted[node]
    expr = code_node(w, node)
    if get(w.use_counts, node, 0) > 1
        w.temporary_count += 1
        name = Symbol("shared_", w.temporary_count)
        push!(w.statements, :($name = $expr))
        w.emitted[node] = name
        return name
    end
    w.emitted[node] = expr
    return expr
end

function symbolic_code_writer(outputs, arguments::Vector{Vector{Symbol}})
    leaves = Dict{Symbol, Tuple{Int, Int}}()
    for (a, names) in enumerate(arguments), (i, name) in enumerate(names)
        leaves[name] = (a, i)
    end
    counts = IdDict{SymbolicNode, Int}()
    for o in outputs
        count_symbolic_uses!(counts, o)
    end
    return SymbolicCodeWriter(leaves, counts, IdDict{SymbolicNode, Any}(), Any[], Dict{Symbol, Symbol}(), 0)
end

function compile_symbolic_function(w::SymbolicCodeWriter, n_arguments::Int)
    inputs = [Symbol("input_", a) for a in 1:n_arguments]
    body = Expr(:block, w.statements..., :(return nothing))
    func = Expr(:function, Expr(:tuple, :out, inputs...), Expr(:block, Expr(:macrocall, Symbol("@inbounds"), LineNumberNode(0), body)))
    return @RuntimeGeneratedFunction(func)
end

"""
    build_symbolic_function(outputs, arguments)

Compile `outputs` (a vector, a dense matrix or a sparse matrix of symbolic
nodes) into an in-place function `f!(out, input_1, input_2, ...)`. Each entry
of `arguments` lists the symbols that are read from the corresponding input
vector, by position. A dense matrix is zeroed and then filled at its nonzero
entries; a sparse matrix output writes the stored values of `out`, which must
share the sparsity pattern of `outputs`.
"""
function build_symbolic_function(outputs::AbstractVector{SymbolicNode}, arguments::Vector{Vector{Symbol}})
    w = symbolic_code_writer(outputs, arguments)
    for (i, o) in enumerate(outputs)
        push!(w.statements, :(out[$i] = $(code_expression(w, o))))
    end
    return compile_symbolic_function(w, length(arguments))
end

function build_symbolic_function(outputs::SparseMatrixCSC{SymbolicNode}, arguments::Vector{Vector{Symbol}})
    values = nonzeros(outputs)
    w = symbolic_code_writer(values, arguments)
    push!(w.statements, :(stored_values = SparseArrays.nonzeros(out)))
    for (k, o) in enumerate(values)
        push!(w.statements, :(stored_values[$k] = $(code_expression(w, o))))
    end
    return compile_symbolic_function(w, length(arguments))
end

function build_symbolic_function(outputs::AbstractMatrix{SymbolicNode}, arguments::Vector{Vector{Symbol}})
    entries = Tuple{Int, Int, SymbolicNode}[(i, j, outputs[i, j]) for j in axes(outputs, 2) for i in axes(outputs, 1) if !is_symbolic_zero(outputs[i, j])]
    w = symbolic_code_writer([e[3] for e in entries], arguments)
    push!(w.statements, :(fill!(out, zero(eltype(out)))))
    for (i, j, o) in entries
        push!(w.statements, :(out[$i, $j] = $(code_expression(w, o))))
    end
    return compile_symbolic_function(w, length(arguments))
end

"""Return the placeholder symbols `prefix_1, …, prefix_n` used to address input vectors."""
symbolic_placeholders(prefix::AbstractString, n::Int) = Symbol[Symbol(prefix, "_", i) for i in 1:n]

# ── Interpreted sparse functions ───────────────────────────────────────────
#
# The parameter sensitivities of the 2nd- and 3rd-order derivatives are very
# long straight-line functions (several thousand statements for medium sized
# models) that take 5-20 s to compile and run only once per gradient. They are
# evaluated by a small interpreter instead. The interpreter runs the same
# floating point operations in the same order as the compiled function
# (n-ary sums and products fold left, integer powers follow `literal_pow`),
# so the results are identical.

const TAPE_ADD = 0x01
const TAPE_SUB = 0x02
const TAPE_MUL = 0x03
const TAPE_DIV = 0x04
const TAPE_NEG = 0x05
const TAPE_POWI = 0x06
const TAPE_POW = 0x07
const TAPE_EXP = 0x08
const TAPE_LOG = 0x09
const TAPE_SQRT = 0x0a
const TAPE_CALL1 = 0x0b
const TAPE_CALL2 = 0x0c

struct SymbolicTape <: Function
    op::Vector{UInt8}
    a::Vector{Int32}
    b::Vector{Int32}
    dst::Vector{Int32}
    n_registers::Int
    constant_registers::Vector{Int32}
    constant_values::Vector{Float64}
    load_registers::Vector{Int32}
    load_arguments::Vector{Int32}
    load_indices::Vector{Int32}
    output_positions::Vector{Int32}
    output_registers::Vector{Int32}
    functions::Vector{Function}
end

mutable struct SymbolicTapeBuilder
    op::Vector{UInt8}
    a::Vector{Int32}
    b::Vector{Int32}
    n_registers::Int
    constants::Dict{Float64, Int32}
    constant_registers::Vector{Int32}
    constant_values::Vector{Float64}
    names::Dict{Symbol, Int32}
    functions::Vector{Function}
    dst::Vector{Int32}
end

function tape_register!(t::SymbolicTapeBuilder)
    t.n_registers += 1
    return Int32(t.n_registers)
end

function tape_emit!(t::SymbolicTapeBuilder, op::UInt8, a::Integer, b::Integer)
    push!(t.op, op); push!(t.a, Int32(a)); push!(t.b, Int32(b))
    r = tape_register!(t)
    push!(t.dst, r)
    return r
end

function tape_constant!(t::SymbolicTapeBuilder, x::Real)
    v = Float64(x)
    return get!(t.constants, v) do
        r = tape_register!(t)
        push!(t.constant_registers, r); push!(t.constant_values, v)
        r
    end
end

function tape_function!(t::SymbolicTapeBuilder, f::Function)
    i = findfirst(g -> g === f, t.functions)
    i === nothing || return i
    push!(t.functions, f)
    return length(t.functions)
end

# Returns `nothing` for expressions the interpreter does not cover.
function tape_expression!(t::SymbolicTapeBuilder, e)
    e isa Symbol && return get(t.names, e, nothing)
    e isa Real && return tape_constant!(t, e)
    (e isa Expr && e.head == :call) || return nothing
    fn = e.args[1]
    args = e.args[2:end]
    if fn == :+ || fn == :*
        r = tape_expression!(t, args[1])
        r === nothing && return nothing
        for x in args[2:end]
            rx = tape_expression!(t, x)
            rx === nothing && return nothing
            r = tape_emit!(t, fn == :+ ? TAPE_ADD : TAPE_MUL, r, rx)
        end
        return r
    elseif fn == :- && length(args) == 1
        r = tape_expression!(t, args[1])
        return r === nothing ? nothing : tape_emit!(t, TAPE_NEG, r, 0)
    elseif (fn == :- || fn == :/) && length(args) == 2
        r1 = tape_expression!(t, args[1]); r1 === nothing && return nothing
        r2 = tape_expression!(t, args[2]); r2 === nothing && return nothing
        return tape_emit!(t, fn == :- ? TAPE_SUB : TAPE_DIV, r1, r2)
    elseif fn == :^ && length(args) == 2 && args[2] isa Int
        r = tape_expression!(t, args[1])
        return r === nothing ? nothing : tape_emit!(t, TAPE_POWI, r, args[2])
    elseif fn == :nan_safe_pow && length(args) == 2
        r1 = tape_expression!(t, args[1]); r1 === nothing && return nothing
        r2 = tape_expression!(t, args[2]); r2 === nothing && return nothing
        return tape_emit!(t, TAPE_POW, r1, r2)
    elseif fn isa Symbol && isdefined(@__MODULE__, fn) && getfield(@__MODULE__, fn) isa Function
        f = getfield(@__MODULE__, fn)
        if length(args) == 1
            r = tape_expression!(t, args[1]); r === nothing && return nothing
            f === exp && return tape_emit!(t, TAPE_EXP, r, 0)
            f === nan_safe_log && return tape_emit!(t, TAPE_LOG, r, 0)
            f === nan_safe_sqrt && return tape_emit!(t, TAPE_SQRT, r, 0)
            return tape_emit!(t, TAPE_CALL1, r, tape_function!(t, f))
        elseif length(args) == 2
            r1 = tape_expression!(t, args[1]); r1 === nothing && return nothing
            r2 = tape_expression!(t, args[2]); r2 === nothing && return nothing
            # the second operand register is stored after the call
            r = tape_emit!(t, TAPE_CALL2, r1, tape_function!(t, f))
            push!(t.op, 0x00); push!(t.a, r2); push!(t.b, Int32(0)); push!(t.dst, Int32(0))
            return r
        end
    end
    return nothing
end

"""
    build_symbolic_tape(outputs, arguments)

Interpreted version of `build_symbolic_function` for a sparse matrix output.
Returns `nothing` if an expression is not covered (the caller then compiles).
"""
function build_symbolic_tape(outputs::SparseMatrixCSC{SymbolicNode}, arguments::Vector{Vector{Symbol}})
    values = nonzeros(outputs)
    w = symbolic_code_writer(values, arguments)
    output_exprs = Any[code_expression(w, o) for o in values]
    t = SymbolicTapeBuilder(UInt8[], Int32[], Int32[], 0, Dict{Float64, Int32}(), Int32[], Float64[],
                            Dict{Symbol, Int32}(), Function[], Int32[])
    load_registers = Int32[]; load_arguments = Int32[]; load_indices = Int32[]
    for s in w.statements
        (s isa Expr && s.head == :(=)) || return nothing
        lhs, rhs = s.args
        if rhs isa Expr && rhs.head == :ref
            r = tape_register!(t)
            push!(load_registers, r)
            push!(load_arguments, parse(Int32, string(rhs.args[1])[7:end]))
            push!(load_indices, Int32(rhs.args[2]))
            t.names[lhs] = r
        else
            r = tape_expression!(t, rhs)
            r === nothing && return nothing
            t.names[lhs] = r
        end
    end
    output_positions = Int32[]; output_registers = Int32[]
    for (k, e) in enumerate(output_exprs)
        r = tape_expression!(t, e)
        r === nothing && return nothing
        push!(output_positions, Int32(k)); push!(output_registers, r)
    end
    return SymbolicTape(t.op, t.a, t.b, t.dst, t.n_registers, t.constant_registers, t.constant_values,
                        load_registers, load_arguments, load_indices, output_positions, output_registers,
                        t.functions)
end

@inline function tape_literal_pow(x, n::Int32)
    n == 2 && return x * x
    n == 3 && return x * x * x
    n == 1 && return x
    n == 0 && return one(x)
    n == -1 && return inv(x)
    n == -2 && return (i = inv(x); i * i)
    return x ^ Int(n)
end

function (tape::SymbolicTape)(out::SparseMatrixCSC, input_1::AbstractVector, input_2::AbstractVector)
    T = promote_type(eltype(out), eltype(input_1), eltype(input_2))
    regs = Vector{T}(undef, tape.n_registers)
    run_symbolic_tape!(regs, tape, input_1, input_2)
    stored_values = nonzeros(out)
    @inbounds for k in eachindex(tape.output_positions)
        stored_values[tape.output_positions[k]] = regs[tape.output_registers[k]]
    end
    return nothing
end

function run_symbolic_tape!(regs::Vector{T}, tape::SymbolicTape, input_1::AbstractVector, input_2::AbstractVector) where T
    @inbounds begin
        for k in eachindex(tape.constant_registers)
            regs[tape.constant_registers[k]] = tape.constant_values[k]
        end
        for k in eachindex(tape.load_registers)
            regs[tape.load_registers[k]] = tape.load_arguments[k] == 1 ? input_1[tape.load_indices[k]] : input_2[tape.load_indices[k]]
        end
        op = tape.op; a = tape.a; b = tape.b; d = tape.dst
        for j in eachindex(op)
            o = op[j]
            if o == TAPE_MUL
                regs[d[j]] = regs[a[j]] * regs[b[j]]
            elseif o == TAPE_ADD
                regs[d[j]] = regs[a[j]] + regs[b[j]]
            elseif o == TAPE_SUB
                regs[d[j]] = regs[a[j]] - regs[b[j]]
            elseif o == TAPE_DIV
                regs[d[j]] = regs[a[j]] / regs[b[j]]
            elseif o == TAPE_NEG
                regs[d[j]] = -regs[a[j]]
            elseif o == TAPE_POWI
                regs[d[j]] = tape_literal_pow(regs[a[j]], b[j])
            elseif o == TAPE_POW
                regs[d[j]] = nan_safe_pow(regs[a[j]], regs[b[j]])
            elseif o == TAPE_EXP
                regs[d[j]] = exp(regs[a[j]])
            elseif o == TAPE_LOG
                regs[d[j]] = nan_safe_log(regs[a[j]])
            elseif o == TAPE_SQRT
                regs[d[j]] = nan_safe_sqrt(regs[a[j]])
            elseif o == TAPE_CALL1 || o == TAPE_CALL2
                tape_call!(regs, tape, j)
            end # 0x00: second operand of the preceding TAPE_CALL2
        end
    end
    return regs
end

# Other functions (rare): called through the function table.
@noinline function tape_call!(regs::Vector{T}, tape::SymbolicTape, j::Int) where T
    f = tape.functions[tape.b[j]]
    x = regs[tape.a[j]]
    regs[tape.dst[j]] = tape.op[j] == TAPE_CALL1 ? convert(T, f(x)) : convert(T, f(x, regs[tape.a[j + 1]]))
    return nothing
end

"""
    build_interpreted_symbolic_function(outputs, arguments)

The tape interpreter for a sparse output when it covers all expressions,
otherwise the compiled function of `build_symbolic_function`.
"""
function build_interpreted_symbolic_function(outputs, arguments::Vector{Vector{Symbol}})
    if outputs isa SparseMatrixCSC{SymbolicNode}
        tape = build_symbolic_tape(outputs, arguments)
        tape === nothing || return tape
    end
    return build_symbolic_function(outputs, arguments)
end
