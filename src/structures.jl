# struct FWrap#{F}
#     f#::F
# end
# (F::FWrap)(x...) = F.f(x...)

# struct MyFunction{T, S}
#     f
# end

# # Define a method for the custom type that takes in an input of type T
# # and returns an output of type S
# function (mf::MyFunction{T, S})(x::T) where {T, S}
#     return mf.f(x)::S
# end

# # Example function to be wrapped
# function square(x)
#     return x^2
# end

# # Wrap the square function in the custom type with input and output type specialization
# my_square = MyFunction{Int, Int}(square)

# # Test the wrapped function
# println(my_square(2.0))  # Output: 4


# struct FWrap{T, S}
#     f#::Function
# end

# # Define a method for the custom type that takes in an input of type T
# # and returns an output of type S
# function (mf::FWrap{T, S})(x::T) where {T, S}
#     return mf.f(x...)::S
# end

# # Example function to be wrapped
# function square(x::Int)
#     return x^2
# end

# # Wrap the square function in the custom type with input and output type specialization
# my_square = MyFunction{Int, Int}(square)

# # Test the wrapped function
# println(my_square(2))  # Output: 4
# using SparseArrays

# function model_jacobian(x,y,z) sparse(rand(2,2)) end


# my_jac = FWrap{Tuple{Vector{Float64}, Vector{Number}, Vector{Float64}}, SparseMatrixCSC{Float64,Int64}}(model_jacobian)

# my_jac(([1.0], Number[1.0], [.9]))

# typeof(my_jac)

# using ForwardDiff

# =============================================================================
# STRUCTURES OVERVIEW
# =============================================================================
#
# The model struct (ℳ) contains several sub-structs organized by purpose:
#
# 1. CONSTANTS (𝓂.constants) - Model structure information that never changes
#    after the @model and @parameters macros are processed:
#    - post_model_macro: Variable/shock counts, indices, timing info
#    - post_parameters_macro: Parameter configuration from @parameters
#    - post_complete_parameters: Computed indices, display names, etc.
#    - second_order_indices: Perturbation auxiliary matrices and computational constants
#    - third_order_indices: Third order perturbation auxiliary matrices and computational constants
#
# 2. WORKSPACES (𝓂.workspaces) - Pre-allocated temporary buffers that are 
#    reused across function calls to avoid repeated allocations:
#    - first_order: First-order perturbation solver workspace
#    - qme_doubling: Quadratic matrix equation doubling solver workspace
#    - sylvester_*: Sylvester equation solver workspaces  
#    - lyapunov_*: Lyapunov equation solver workspaces
#    - second_order/third_order: Higher order perturbation workspaces
#    - find_shocks: Conditional forecast shock finding workspace
#    - inversion: Inversion filter workspace
#    - kalman: Kalman filter workspace
#
# 3. CACHES (𝓂.caches) - Stored computation results that can be reused:
#    - non_stochastic_steady_state: NSSS solution values
#    - jacobian/hessian/third_order_derivatives: Perturbation derivatives
#    - first_order_solution_matrix/second_order_solution/etc.: Solved policy matrices
#    - valid_for: Parameter vectors for which each cache entry is valid
#
# 4. FUNCTIONS (𝓂.functions) - Compiled model functions:
#    - NSSS_check + step-based NSSS solver functions
#    - jacobian/hessian/third_order_derivatives: Derivative functions
#    - state_update functions: Policy function evaluators
#
# Data Flow:
#   @model macro → post_model_macro (constants)
#   @parameters macro → post_parameters_macro, post_complete_parameters (constants)
#   solve!() → populates caches using workspaces, guided by constants
#   get_irf/simulate/etc → reads from caches, may trigger solve!() if not valid_for current parameters
#
# =============================================================================


mutable struct equations
    original::Vector{Expr}
    dynamic::Vector{Expr}
    steady_state::Vector{Expr}
    steady_state_aux::Vector{Expr}
    obc_violation::Vector{Expr}
    calibration::Vector{Expr}
    calibration_no_var::Vector{Expr}
    calibration_parameters::Vector{Symbol}
    calibration_original::Vector{Expr}
end

"""
`RevisionEntry` records a single equation-modification event on a model.

Fields:
- `timestamp`     : when the change was applied
- `action`        : one of `:update_equation`, `:add_equation`, `:remove_equation`,
                    `:update_calibration_equation`, `:add_calibration_equation`, `:remove_calibration_equation`
- `equation_index`: 1-based index of the affected equation (or `nothing`)
- `old_equation`  : equation before the change (or `nothing` for add)
- `new_equation`  : equation after the change (or `nothing` for remove)
"""
const RevisionEntry = NamedTuple{(:timestamp, :action, :equation_index, :old_equation, :new_equation),
    Tuple{Dates.DateTime, Symbol, Union{Int, Nothing}, Union{Expr, Nothing}, Union{Expr, Nothing}}}

struct post_model_macro
    max_obc_horizon::Int
    # present_only::Vector{Symbol}
    # future_not_past::Vector{Symbol}
    # past_not_future::Vector{Symbol}
    # mixed::Vector{Symbol}
    future_not_past_and_mixed::Vector{Symbol}
    past_not_future_and_mixed::Vector{Symbol}
    # present_but_not_only::Vector{Symbol}
    # mixed_in_past::Vector{Symbol}
    # not_mixed_in_past::Vector{Symbol}
    # mixed_in_future::Vector{Symbol}

    var::Vector{Symbol}

    parameters_in_equations::Vector{Symbol}

    exo::Vector{Symbol}
    exo_past::Vector{Symbol}
    exo_present::Vector{Symbol}
    exo_future::Vector{Symbol}

    aux::Vector{Symbol}
    aux_present::Vector{Symbol}
    aux_future::Vector{Symbol}
    aux_past::Vector{Symbol}

    ➕_vars::Vector{Symbol}
    ➕_bounds::Dict{Symbol, Tuple{Float64, Float64}}
    
    nPresent_only::Int
    nMixed::Int
    nFuture_not_past_and_mixed::Int
    nPast_not_future_and_mixed::Int
    I_nPast::ℒ.Diagonal{Bool, Vector{Bool}}
    # nPresent_but_not_only::Int
    nVars::Int
    nExo::Int
    present_only_idx::Vector{Int}
    present_but_not_only_idx::Vector{Int}
    future_not_past_and_mixed_idx::Vector{Int}
    not_mixed_in_past_idx::Vector{Int}
    past_not_future_and_mixed_idx::Vector{Int}
    mixed_in_past_idx::Vector{Int}
    mixed_in_future_idx::Vector{Int}
    past_not_future_idx::Vector{Int}
    reorder::Vector{Int}
    dynamic_order::Vector{Int}
    vars_in_ss_equations::Vector{Symbol}
    vars_in_ss_equations_no_aux::Vector{Symbol}

    dyn_var_future_list::Vector{Set{Symbol}}
    dyn_var_present_list::Vector{Set{Symbol}}
    dyn_var_past_list::Vector{Set{Symbol}}
    dyn_ss_list::Vector{Set{Symbol}}
    dyn_exo_list::Vector{Set{Symbol}}

    dyn_future_list::Vector{Set{Symbol}}
    dyn_present_list::Vector{Set{Symbol}}
    dyn_past_list::Vector{Set{Symbol}}

    var_list_aux_SS::Vector{Set{Symbol}}
    ss_list_aux_SS::Vector{Set{Symbol}}
    par_list_aux_SS::Vector{Set{Symbol}}
    var_future_list_aux_SS::Vector{Set{Symbol}}
    var_present_list_aux_SS::Vector{Set{Symbol}}
    var_past_list_aux_SS::Vector{Set{Symbol}}
    ss_equations_with_aux_variables::Vector{Int}
end

struct symbolics
    ss_equations::Vector{SymbolicExpression}
    var_present_list_aux_SS::Vector{Set{Symbol}}
    var_past_list_aux_SS::Vector{Set{Symbol}}
    var_future_list_aux_SS::Vector{Set{Symbol}}
    ss_list_aux_SS::Vector{Set{Symbol}}
    var_list_aux_SS::Vector{Set{Symbol}}
    par_list_aux_SS::Vector{Set{Symbol}}
    calibration_equations::Vector{SymbolicExpression}
    calibration_equations_parameters::Vector{Symbol}
    vars_in_ss_equations::Set{Symbol}
    ss_calib_list::Vector{Set{Symbol}}
    par_calib_list::Vector{Set{Symbol}}
    var_redundant_list::Vector{Set{Symbol}}
    positive_symbols::Set{Symbol}
end

struct moments_substate_indices
    I_plus_s_s::SparseMatrixCSC{Float64, Int}
    e_es::SparseMatrixCSC{Float64, Int}
    e_ss::SparseMatrixCSC{Float64, Int}
    ss_s::SparseMatrixCSC{Float64, Int}
    s_s::SparseMatrixCSC{Float64, Int}
    # Duplication/elimination matrices for symmetric Kronecker compression
    D₂ˢ::SparseMatrixCSC{Float64, Int}   # nˢ² × nˢ(nˢ+1)/2 duplication
    L₂ˢ::SparseMatrixCSC{Float64, Int}   # nˢ(nˢ+1)/2 × nˢ² elimination
    D₃ˢ::SparseMatrixCSC{Float64, Int}   # nˢ³ × nˢ(nˢ+1)(nˢ+2)/6 duplication
    L₃ˢ::SparseMatrixCSC{Float64, Int}   # nˢ(nˢ+1)(nˢ+2)/6 × nˢ³ elimination
end

struct moments_dependency_kron_indices
    kron_s_s::BitVector
    kron_s_e::BitVector
    kron_s_v::BitVector
end

"""
Second-order perturbation auxiliary matrices and index caches.

These are computed once when the model structure is known and reused across solutions.
Contains three categories of data:

1. **Auxiliary matrices** (𝛔, 𝐂₂, 𝐔₂, 𝐔∇₂): Sparse matrices for second-order
   perturbation solution. Populated by `create_second_order_auxiliary_matrices` during
   `write_functions_mapping!`.

2. **Computational constants** (s_in_s⁺, kron_*, etc.): BitVectors and index arrays indicating
   which elements are non-zero in Kronecker products and state vectors. Populated by
   `ensure_computational_constants!` on first use.

3. **Moment computation constants** (e4, vec_Iₑ, etc.): Pre-computed values for efficient
   moment calculations. Populated by `ensure_moments_constants!` on first use.
"""
mutable struct second_order_indices
    # =========================================================================
    # AUXILIARY MATRICES (for perturbation solution)
    # Filled by create_second_order_auxiliary_matrices (MacroModelling.jl)
    # Triggered by: write_functions_mapping! ← solve!
    # =========================================================================
    𝛔::SparseMatrixCSC{Int}              # Commutation matrix
    𝛔_sym::SparseMatrixCSC{Int}           # Symmetrised volatility: 𝛔 + P_swap * 𝛔 * P_swap
    𝛔c₂::SparseMatrixCSC{Int}             # Compressed volatility: 𝐔₂ * 𝛔 * 𝐂₂
    𝛔𝐂₂::SparseMatrixCSC{Int}            # Product 𝛔 * 𝐂₂ (precomputed)
    𝐂₂::SparseMatrixCSC{Int}             # Duplication matrix for 2nd order
    𝐔₂::SparseMatrixCSC{Int}             # Unique elements selector for 2nd order
    𝐔∇₂::SparseMatrixCSC{Int}            # Gradient unique elements selector
    𝐈ₙ₊::SparseMatrixCSC{Int}            # Future-state row selector from I(nVars)
    𝐈ₙ₋::SparseMatrixCSC{Int}            # Past-state row selector from I(nVars)
    ∇₂_nonempty_col_as_kron_rowmask::Vector{Int}      # Non-empty columns of ∇₂, mapped to rowmask in compressed_kron²
    𝛔𝐂₂_nonempty_row_as_kron_colmask::Vector{Int}    # Non-empty rows of σc₂, mapped to colmask in compressed_kron²
    # Pre-transposed constants for rrule pullback
    𝛔ᵀ::SparseMatrixCSC{Int}             # 𝛔'
    𝐂₂ᵀ::SparseMatrixCSC{Int}            # 𝐂₂'
    𝐔₂ᵀ::SparseMatrixCSC{Int}            # 𝐔₂'
    𝐔∇₂ᵀ::SparseMatrixCSC{Int}           # 𝐔∇₂'

    # =========================================================================
    # COMPUTATIONAL CONSTANTS (for efficient sparse operations)
    # Filled by ensure_computational_constants! (options_and_caches.jl)
    # Triggered by: solve!, calculate_* (perturbation.jl), inversion filter
    # =========================================================================
    # State vector element membership (BitVectors for fast indexing)
    s_in_s⁺::BitVector                   # States in augmented state vector
    s_in_s::BitVector                    # States in state vector
    kron_s⁺_s⁺::BitVector                # Non-zeros in kron(s⁺, s⁺)
    kron_s⁺_s::BitVector                 # Non-zeros in kron(s⁺, s)
    e_in_s⁺::BitVector                   # Shocks in augmented state
    v_in_s⁺::BitVector                   # Volatility in augmented state
    kron_s_s::BitVector                  # Non-zeros in kron(s, s)
    kron_e_e::BitVector                  # Non-zeros in kron(e, e)
    kron_v_v::BitVector                  # Non-zeros in kron(v, v)
    kron_s_e::BitVector                  # Non-zeros in kron(s, e)
    kron_e_s::BitVector                  # Non-zeros in kron(e, s)
    kron_s⁺_s⁺_s⁺::BitVector             # Non-zeros in kron(s⁺, kron(s⁺, s⁺))
    kron_s_s⁺_s⁺::BitVector              # Non-zeros in kron(kron(s⁺, s⁺), s)
    # Index arrays for solution matrix slicing
    shockvar_idxs::Vector{Int}           # Shock-variable cross indices
    shock_idxs::Vector{Int}              # Shock indices in state
    shock_idxs2::Vector{Int}             # Shock² indices in kron state
    shock²_idxs::Vector{Int}             # Pure shock² product indices
    var_vol²_idxs::Vector{Int}           # Variable × volatility² indices
    I_exo::Matrix{Float64}               # I(nExo) reused by inversion warmup helpers
    I_state_vol::Matrix{Float64}         # I(nPast+1) reused by inversion warmup helpers
    I_aug::Matrix{Float64}               # I(nPast+1+nExo) reused by inversion warmup helpers
    compressed_pair_index_map::Matrix{Int} # Pair-coordinate map for hot pullback loops
    shockvar_cols::Vector{Int}            # Compressed columns for shockvar_idxs
    shock²_cols::Vector{Int}              # Compressed columns for shock²_idxs
    var_vol²_cols::Vector{Int}            # Compressed columns for var_vol²_idxs

    # =========================================================================
    # CONDITIONAL FORECAST CONSTANTS
    # Filled by ensure_conditional_forecast_constants! (options_and_caches.jl)
    # Triggered by: get_conditional_forecast, find_shocks
    # =========================================================================
    var²_idxs::Vector{Int}               # Variable² indices (no-vol: kron(s_in_s, s_in_s))
    shockvar²_idxs::Vector{Int}          # Shock × variable² indices
    shockvar_no_vol_idxs::Vector{Int}    # Shock-variable cross indices (no-vol: kron(e_in_s⁺, s_in_s))
    var²_cols::Vector{Int}                # Compressed columns for var²_idxs
    shockvar²_cols::Vector{Int}           # Compressed columns for shockvar²_idxs
    shockvar_no_vol_cols::Vector{Int}     # Compressed columns for shockvar_no_vol_idxs

    # =========================================================================
    # MOMENT COMPUTATION CONSTANTS (model-constant values for moments.jl)
    # Filled by ensure_moments_constants! (options_and_caches.jl)
    # Triggered by: calculate_mean, calculate_*_order_moments*
    # =========================================================================
    kron_states::BitVector               # Kronecker product state mask
    I_plus_s_s::SparseMatrixCSC{Float64, Int}  # I + kron(s,s) selector
    e4::Vector{Float64}                  # 4th moment of standard normal (E[ε⁴])
    # Cached derived values from e4 and nExo (computed once, reused)
    vec_Iₑ::Vector{Float64}              # vec(I(nExo)) for moment calculations
    e4_nᵉ²_nᵉ²::Matrix{Float64}          # reshape(e4, nᵉ², nᵉ²)
    e4_nᵉ_nᵉ³::Matrix{Float64}           # reshape(e4, nᵉ, nᵉ³)
    e4_minus_vecIₑ_outer::Matrix{Float64} # e4_nᵉ²_nᵉ² - vec_Iₑ * vec_Iₑ'
end

"""
Third-order perturbation auxiliary matrices and computational constants.

These are computed once when the model structure is known and reused across solutions.
Contains three categories of data:

1. **Auxiliary matrices** (𝐂₃, 𝐔₃, 𝐏*, etc.): Sparse integer matrices for third-order
   perturbation solution. Populated by `create_third_order_auxiliary_matrices` during
   `write_functions_mapping!`.

2. **Computational constants** (var_vol³_idxs, shock_idxs*, etc.): Index arrays for slicing
   solution matrices. Populated by `ensure_conditional_forecast_constants!`.

3. **Moment computation constants** (e6, substate_indices, etc.): Pre-computed values
   for efficient third-order moment calculations. Populated by `ensure_moments_constants!`.
"""
mutable struct third_order_indices
    # =========================================================================
    # AUXILIARY MATRICES (for perturbation solution)
    # Filled by create_third_order_auxiliary_matrices (MacroModelling.jl)
    # Triggered by: write_functions_mapping! ← solve!
    # =========================================================================
    𝐂₃::SparseMatrixCSC{Int}             # Duplication matrix for 3rd order
    𝐔₃::SparseMatrixCSC{Int}             # Unique elements selector for 3rd order
    𝐈₃::Dict{Vector{Int}, Int}           # Index mapping for 3rd order terms
    𝐂∇₃::SparseMatrixCSC{Int}            # Gradient duplication matrix
    𝐔∇₃::SparseMatrixCSC{Int}            # Gradient unique selector
    ∇₃_rowmask::Vector{Int}              # Structural nonzero compressed gradient columns
    𝐏::SparseMatrixCSC{Int}              # Permutation matrix



    𝐏𝐂₃::SparseMatrixCSC{Int}            # Cached product 𝐏 * 𝐂₃
    𝐏₁ₗ::SparseMatrixCSC{Int}            # Left permutation 1
    𝐏₁ᵣ::SparseMatrixCSC{Int}            # Right permutation 1
    𝐏₁ₗ̂::SparseMatrixCSC{Int}            # Modified left permutation 1
    𝐏₂ₗ̂::SparseMatrixCSC{Int}            # Modified left permutation 2
    𝐏₁ₗ̄::SparseMatrixCSC{Int}            # Alternative left permutation 1
    𝐏₂ₗ̄::SparseMatrixCSC{Int}            # Alternative left permutation 2
    𝐏₁ᵣ̃::SparseMatrixCSC{Int}            # Alternative right permutation 1
    𝐏₂ᵣ̃::SparseMatrixCSC{Int}            # Alternative right permutation 2
    𝐒𝐏::SparseMatrixCSC{Int}             # Combined selection-permutation

    # Pre-transposed constants (computed once, reused by rrule pullback)
    𝐂₃ᵀ::SparseMatrixCSC{Int}             # 𝐂₃'
    𝐔₃ᵀ::SparseMatrixCSC{Int}             # 𝐔₃'
    𝐏𝐂₃ᵀ::SparseMatrixCSC{Int}            # 𝐏𝐂₃'
    𝐏₁ₗᵀ::SparseMatrixCSC{Int}            # 𝐏₁ₗ'
    𝐏₁ᵣᵀ::SparseMatrixCSC{Int}            # 𝐏₁ᵣ'
    𝐏₁ₗ̄ᵀ::SparseMatrixCSC{Int}            # 𝐏₁ₗ̄'
    𝐏₂ₗ̄ᵀ::SparseMatrixCSC{Int}            # 𝐏₂ₗ̄'
    𝐏₁ᵣ̃ᵀ::SparseMatrixCSC{Int}            # 𝐏₁ᵣ̃'
    𝐏₂ᵣ̃ᵀ::SparseMatrixCSC{Int}            # 𝐏₂ᵣ̃'

    # =========================================================================
    # CONDITIONAL FORECAST CONSTANTS
    # Filled by ensure_conditional_forecast_constants! (options_and_caches.jl)
    # Triggered by: get_conditional_forecast, find_shocks
    # =========================================================================
    var_vol³_idxs::Vector{Int}           # Variable × volatility³ indices
    shock_idxs2::Vector{Int}             # Shock² indices (3rd order context)
    shock_idxs3::Vector{Int}             # Shock³ indices
    shock³_idxs::Vector{Int}             # Pure shock³ product indices
    shockvar1_idxs::Vector{Int}          # Shock × var indices (position 1)
    shockvar2_idxs::Vector{Int}          # Shock × var indices (position 2)
    shockvar3_idxs::Vector{Int}          # Shock × var indices (position 3)
    shockvar³2_idxs::Vector{Int}         # Shock × var³ indices (2nd variant)
    shockvar³_idxs::Vector{Int}          # Shock × var³ indices
    shock_state_state_idxs::Vector{Int}   # Sorted shock × state² compressed indices
    shock_state_state_rows::Vector{Int}   # Loop-order rows into shock_state_state_idxs
    shock_shock_state_idxs::Vector{Int}   # Sorted shock² × state compressed indices
    shock_shock_state_rows::Vector{Int}   # Loop-order rows into shock_shock_state_idxs
    var_vol³_cols::Vector{Int}             # Compressed columns for var_vol³_idxs
    shock³_cols::Vector{Int}               # Compressed columns for shock³_idxs
    shockvar³2_cols::Vector{Int}           # Compressed columns for shockvar³2_idxs
    shockvar³_cols::Vector{Int}            # Compressed columns for shockvar³_idxs

    # =========================================================================
    # MOMENT COMPUTATION CONSTANTS
    # Filled by ensure_moments_constants! (options_and_caches.jl)
    # Triggered by: calculate_*_order_moments*
    # =========================================================================
    e6::Vector{Float64}                  # 6th moment of standard normal (E[ε⁶])
    kron_e_v::BitVector                  # Kronecker shock × volatility mask
    # Cached derived value from e6 and nExo (computed once, reused)
    e6_nᵉ³_nᵉ³::Matrix{Float64}          # reshape(e6, nᵉ³, nᵉ³)

    # =========================================================================
    # MOMENT SUBSTATE CONSTANTS (Dict constants for autocorrelation)
    # Filled by ensure_moments_substate_indices! (options_and_caches.jl)
    # Triggered by: calculate_third_order_moments_with_autocorrelation
    # =========================================================================
    substate_indices::Dict{Int, moments_substate_indices}
    dependency_kron_indices::Dict{Tuple{Vararg{Symbol}}, moments_dependency_kron_indices}
end


"""
Buffers used only by `trust_region` in nonlinear_solver.jl.
Empty until the first `trust_region` call for a block, because most blocks never need it.
"""
mutable struct trust_region_workspace{T <: Real}
    jacobian::Matrix{T}         # scaled Jacobian J
    normal_matrix::Matrix{T}    # J' * J
    factorization::Matrix{T}    # overwritten by the LU and Cholesky factorizations
    residuals::Vector{T}        # unscaled residuals at the current point
    scaled_residuals::Vector{T}
    row_scale::Vector{T}
    column_scale::Vector{T}
    gradient::Vector{T}         # J' * scaled residuals
    newton_step::Vector{T}
    step::Vector{T}
    damping::Vector{T}          # diagonal of the damping matrix
    point::Vector{T}
    trial_point::Vector{T}
    at_bound::Vector{Bool}
end

"""
Pre-allocated workspace vectors and buffers for nonlinear solvers (Levenberg-Marquardt, Newton, and trust region).
All vectors are the same size as the problem dimension (number of unknowns).

Used by `levenberg_marquardt`, `newton`, and `trust_region` in nonlinear_solver.jl.
Avoids per-call allocations for temporary arrays.
"""
mutable struct nonlinear_solver_workspace{T <: Real}
    # Function and Jacobian evaluation buffers
    func_buffer::Vector{T}
    jac_buffer::AbstractMatrix{T}
    chol_buffer::Union{dense_cholesky_cache, sparse_cholesky_cache}
    lu_buffer::Union{dense_lu_cache, sparse_lu_cache}
    
    # Guess vectors
    current_guess::Vector{T}
    previous_guess::Vector{T}
    guess_update::Vector{T}
    
    # Untransformed guess vectors (for coordinate transformation)
    current_guess_untransformed::Vector{T}
    previous_guess_untransformed::Vector{T}
    
    # Output vectors
    best_previous_guess::Vector{T}
    best_current_guess::Vector{T}
    
    # Multipurpose factor vector (transformation jacobian diagonal / temp storage)
    factor::Vector{T}
    
    # Transformed bounds (for Levenberg-Marquardt with coordinate transformation)
    u_bounds::Vector{T}
    l_bounds::Vector{T}

    # Trust region buffers (allocated on first use)
    trust_region::trust_region_workspace{T}
end


mutable struct function_and_jacobian{T <: Real}
    func::Function
    jac::Function
    workspace::nonlinear_solver_workspace{T}
end


mutable struct krylov_workspace{G <: AbstractFloat}
    gmres::GmresWorkspace{G,G,Vector{G}}
    dqgmres::DqgmresWorkspace{G,G,Vector{G}}
    bicgstab::BicgstabWorkspace{G,G,Vector{G}}
end

"""
Workspace for the Sylvester equation solver (A * X * B + C = X).

All buffer fields are initialized to 0-dimensional objects and lazily resized on first use.
Sylvester has two independent dimensions: n (rows of A/C) and m (cols of B/C).
"""
mutable struct sylvester_workspace{G <: AbstractFloat, H <: Real}
    # Dimensions (stored for reallocation checks)
    n::Int  # rows of A, rows of C
    m::Int  # cols of B, cols of C
    
    # Krylov method buffers (lazily allocated, n×m)
    tmp::Matrix{G}
    𝐗::Matrix{G}
    𝐂::Matrix{G}
    
    # Doubling algorithm working matrices (lazily allocated)
    𝐀::Matrix{G}      # n×n copy of A
    𝐀¹::Matrix{G}     # n×n for A²
    𝐁::Matrix{G}      # m×m copy of B
    𝐁¹::Matrix{G}     # m×m for B²
    𝐂_dbl::Matrix{G}  # n×m iteration buffer
    𝐂¹::Matrix{G}     # n×m iteration buffer
    𝐂B::Matrix{G}     # n×m temporary for C*B multiplication
    
    # Krylov solver state (lazily allocated)
    krylov::krylov_workspace{G}

    # Stable primal solution cache for AD/rrule pullbacks
    P::Matrix{G}
    
    # Doubling power cache (for AD: reuse A^(2^k), B^(2^k) sequences across forward/pullback)
    # 𝐀_pow[k] = A^(2^(k-1)) ; 𝐁_pow[k] = B^(2^(k-1)). Only valid when pow_iters > 0.
    # Fields are AbstractMatrix so the cache can hold dense Matrix or sparse SparseMatrixCSC entries
    # (the doubling overloads dispatched by Sylvester preserve the sparsity of A and B across squaring).
    𝐀_pow::Vector{AbstractMatrix{G}}
    𝐁_pow::Vector{AbstractMatrix{G}}
    pow_iters::Int            # number of valid entries in 𝐀_pow / 𝐁_pow
    pow_capture::Bool         # true while solver should populate the cache
    pow_transposed::Bool      # true when 𝐀_pow / 𝐁_pow store transposes as Adjoint views (for adjoint use)

    # ForwardDiff partials buffers (for forward-mode AD)
    P̃::Matrix{H}       # For sylvester equation partials
    Ã_fd::Matrix{H}    # Temporary for ForwardDiff partials of A
    B̃_fd::Matrix{H}    # Temporary for ForwardDiff partials of B
    C̃_fd::Matrix{H}    # Temporary for ForwardDiff partials of C
end


"""
Pre-allocated workspace matrices for first-order perturbation and related AD paths.

Contains temporary matrices and factorization workspaces reused by
`calculate_first_order_solution` and first-order derivative routines.
"""
mutable struct first_order_workspace{T <: Real, R <: Real}
    # Sylvester workspace for ForwardDiff path
    sylvester::sylvester_workspace{T, R}

    # ForwardDiff partials buffers (for forward-mode AD)
    X̃_first_order::Matrix{R}   # For first order solution partials
    p_tmp::Matrix{R}            # For calculate_first_order_solution
    ∂SS_and_pars::Matrix{R}     # For NSSS partials in get_NSSS_and_parameters
    ∂∇₁_vec::Vector{T}          # Flattened cotangent buffer for calculate_jacobian pullback

    # First-order perturbation workspaces (primal)
    𝐧ₚ₋::Matrix{T}                     # nₚ₋ = A₊ᵤ * D
    𝐌::Matrix{T}                       # M = A_future * expand_past
    𝐀₊::Matrix{T}                      # A₊
    𝐀₀::Matrix{T}                      # A₀
    𝐀₋::Matrix{T}                      # A₋
    𝐀̃₊::Matrix{T}                     # Ã₊
    𝐀̃₀::Matrix{T}                     # Ã₀
    𝐀̃₋::Matrix{T}                     # Ã₋
    𝐀̄₀ᵤ::Matrix{T}                    # Ā₀ᵤ
    𝐀₊ᵤ::Matrix{T}                     # A₊ᵤ
    𝐀̃₀ᵤ::Matrix{T}                    # Ã₀ᵤ
    𝐀₋ᵤ::Matrix{T}                     # A₋ᵤ
    𝐀::Matrix{T}                       # A
    ∇₀::Matrix{T}                      # copy of ∇₀ block (mutable workspace buffer)
    ∇ₑ::Matrix{T}                      # copy of ∇ₑ block (mutable workspace buffer)

    # FastLapackInterface QR workspaces for first-order solution
    fast_qr_factors::Matrix{T}
    fast_qr_ws::FastLapackInterface.QRWs{T}
    fast_qr_orm_ws_plus::FastLapackInterface.QROrmWs{T}
    fast_qr_orm_dims_plus::NTuple{3, Int}
    fast_qr_orm_ws_zero::FastLapackInterface.QROrmWs{T}
    fast_qr_orm_dims_zero::NTuple{3, Int}
    fast_qr_orm_ws_minus::FastLapackInterface.QROrmWs{T}
    fast_qr_orm_dims_minus::NTuple{3, Int}

    # FastLapackInterface LU workspaces for first-order solve
    fast_lu_ws_a0u::FastLapackInterface.LUWs
    fast_lu_dims_a0u::NTuple{2, Int}
    fast_lu_ws_nabla0::FastLapackInterface.LUWs
    fast_lu_dims_nabla0::NTuple{2, Int}

    # Dedicated FastLapackInterface LU workspace for NSSS implicit derivatives
    fast_lu_ws_nsss::FastLapackInterface.LUWs
    fast_lu_dims_nsss::NTuple{2, Int}
    nsss_sparse_lu_buffer::sparse_lu_cache
    nsss_sparse_rhs::Vector{T}
    nsss_jvp_rhs::Matrix{T}
end


"""
Pre-allocated workspace matrices for quadratic matrix equation doubling and dual QME differentiation.

All matrices are square with dimension n = size(A,1) = size(B,1) = size(C,1).
Used by `solve_quadratic_matrix_equation` with `Val{:doubling}`.
"""
mutable struct qme_doubling_workspace{T <: Real, R <: Real}
    # Doubling algorithm working matrices
    E::Matrix{T}
    F::Matrix{T}
    X::Matrix{T}
    Y::Matrix{T}
    X_new::Matrix{T}
    Y_new::Matrix{T}
    E_new::Matrix{T}
    F_new::Matrix{T}

    # Temporary matrices for intermediate operations
    temp1::Matrix{T}
    temp2::Matrix{T}
    temp3::Matrix{T}

    # LU factorization and residual buffers
    B̄::Matrix{T}
    AXX::Matrix{T}

    # Sylvester workspace for ForwardDiff path
    sylvester::sylvester_workspace{T, R}

    # ForwardDiff partials buffers (for forward-mode AD)
    X̃::Matrix{R}               # For QME solution partials

    # FastLapackInterface LU workspaces for QME doubling solve
    fast_lu_ws_qme_a::FastLapackInterface.LUWs
    fast_lu_dims_qme_a::NTuple{2, Int}
    fast_lu_ws_qme_b::FastLapackInterface.LUWs
    fast_lu_dims_qme_b::NTuple{2, Int}
end


"""
Pre-allocated workspace matrices for the schur-based quadratic matrix equation solver.

The schur method solves A*X² + B*X + C = 0 by forming a companion linearization
and computing its generalized Schur decomposition. All temporary matrices are
pre-allocated here to avoid per-call allocations.

Fields:
- `D`, `E`: Companion form matrices (n+nMixed) × (nPfm+nFnpm), overwritten by schur!
- `Ã₋`, `Ã₀₊`: Negated slices from C and B (need owned copies for rmul!)
- `Ã₀₋`: Product B[:,indices_past_not_future_in_comb] * I_nPast[not_mixed_in_past_idx,:]
- `Z₂₁`, `S₁₁`, `T₁₁`: Schur decomposition result blocks (need owned copies for lu!)
- `sol`: Assembled solution before reordering (nPfm+nFnpm) × nPfm
- `temp_X2`: Buffer for X² in residual check
- `AXX`: Buffer for A*X² + B*X + C residual
- `eigenselect`: Boolean vector for eigenvalue selection
"""
mutable struct schur_workspace{T <: Real}
    # Companion form matrices (overwritten by schur!)
    D::Matrix{T}
    E::Matrix{T}
    # Slices that need negation (owned copies)
    Ã₋::Matrix{T}
    Ã₀₊::Matrix{T}
    Ã₀₋::Matrix{T}
    # Schur decomposition result blocks (owned copies for lu!)
    Z₁₁::Matrix{T}
    Z₂₁::Matrix{T}
    S₁₁::Matrix{T}
    T₁₁::Matrix{T}
    # Solution assembly buffers
    sol::Matrix{T}
    # Residual check buffers
    temp_X2::Matrix{T}
    AXX::Matrix{T}
    # Eigenvalue selection
    eigenselect::Vector{Bool}
    # FastLapack generalized Schur workspace
    fast_qz_ws::FastLapackInterface.GeneralizedSchurWs{T}
    fast_qz_dims::NTuple{2, Int}
    # FastLapack LU workspaces for schur post-processing
    fast_lu_ws_z11::FastLapackInterface.LUWs
    fast_lu_dims_z11::NTuple{2, Int}
    fast_lu_ws_s11::FastLapackInterface.LUWs
    fast_lu_dims_s11::NTuple{2, Int}
    # Scratch buffers for right-side solves (store transposed RHS)
    fast_lu_rhs_t_z21::Matrix{T}
    fast_lu_rhs_t_s11::Matrix{T}
end


"""
Pre-allocated workspace matrices for the Lyapunov equation solver.
Solves: A * X * A' + C = X using the doubling algorithm or Krylov methods.

Used by `solve_lyapunov_equation` in lyapunov.jl.
Avoids per-call allocations for temporary matrices.

Fields for doubling algorithm:
- `𝐂`: Current solution iterate
- `𝐂¹`: Next solution iterate  
- `𝐀`: Copy of A for iteration (will be squared)
- `𝐂A`: Temporary for C * A'
- `𝐀²`: Temporary for A * A

Fields for Krylov methods (bicgstab, gmres, dqgmres):
- `tmp̄`: Temporary matrix for linear operator
- `𝐗`: Reshape buffer for solution vector
- `b`: RHS vector for Krylov solver
- `krylov_solver`: Pre-allocated Krylov solver state

All buffer fields are initialized to 0-dimensional objects and lazily resized on first use.
"""
mutable struct lyapunov_workspace{T <: Real, R <: Real}
    # Dimension (stored for reallocation checks)
    n::Int
    
    # Doubling algorithm working matrices (lazily allocated)
    𝐂::Matrix{T}
    𝐂¹::Matrix{T}
    𝐀::Matrix{T}
    𝐂A::Matrix{T}
    𝐀²::Matrix{T}
    
    # Krylov method buffers (lazily allocated)
    tmp̄::Matrix{T}
    𝐗::Matrix{T}
    b::Vector{T}
    
    # Krylov solver state (lazily allocated, can be reused across calls)
    bicgstab::Krylov.BicgstabWorkspace{T, T, Vector{T}}
    gmres::Krylov.GmresWorkspace{T, T, Vector{T}}
    dqgmres::Krylov.DqgmresWorkspace{T, T, Vector{T}}
    
    # vech-space Krylov buffers (for symmetric C, dimension n(n+1)/2)
    b_vech::Vector{T}
    bicgstab_vech::Krylov.BicgstabWorkspace{T, T, Vector{T}}
    gmres_vech::Krylov.GmresWorkspace{T, T, Vector{T}}
    dqgmres_vech::Krylov.DqgmresWorkspace{T, T, Vector{T}}
    
    # ForwardDiff partials buffers (for forward-mode AD)
    P::Matrix{T}    # Stable primal solution cache for AD/rrule pullbacks
    P̃::Matrix{R}       # For lyapunov equation partials
    Ã_fd::Matrix{R}    # Temporary for ForwardDiff partials of A
    C̃_fd::Matrix{R}    # Temporary for ForwardDiff partials of C

    # Doubling power cache (for AD: reuse A^(2^k) sequence across forward/pullback)
    # 𝐀_pow[k] = A^(2^(k-1)). Valid only when pow_iters > 0.
    # Slot type is AbstractMatrix so dense and sparse iterations
    # share the same storage (sparse-aware capture).
    𝐀_pow::Vector{AbstractMatrix{T}}
    pow_iters::Int            # number of valid entries in 𝐀_pow
    pow_capture::Bool         # true while solver should populate the cache
    pow_transposed::Bool      # true when 𝐀_pow stores transposes as Adjoint views (for adjoint use)

    # FastLapackInterface Schur workspace for unit-root deflation (lazily resized)
    schur_ws::FastLapackInterface.SchurWs{T}
end


struct ss_solve_block{T <: Real}
    ss_problem::function_and_jacobian{T}
end


# ============================================================================
# NSSS Solver Pipeline — struct-of-arrays design
#
# Steps are stored as parallel vectors of per-step data, with shared
# workspaces for scratch buffers and separated caches for past results.
#
# Step types are encoded as UInt8 flags:
const ANALYTICAL_STEP = 0x01
const NUMERICAL_STEP  = 0x02
# ============================================================================

"""
Per-step compiled functions, stored as parallel vectors indexed by step number.

Each step has an optional `aux_func!` (pre-step domain-safety computation),
an optional `error_func!` (domain-safety error check), and a main function
which is either `eval_func!` (analytical) or dispatched via `solve_block` (numerical).
"""
struct NSSSSolverFunctions
    # Per-step compiled functions (indexed by step number)
    aux_funcs::Vector{Function}                        # f!(out, sol_vec, params_vec) — optional pre-step aux
    error_funcs::Vector{Function}                      # g!(out, sol_vec, params_vec) — optional error check
    eval_funcs::Vector{Function}                       # f!(out, sol_vec, params_vec) — main eval (analytical only)
    solve_blocks::Vector{Union{Nothing, ss_solve_block{Float64}}} # compiled residual/Jacobian (numerical only)
end


"""
Per-step immutable configuration: indices, bounds, and metadata.

Index arrays are stored in flat contiguous vectors, with per-step `UnitRange{Int}`
providing zero-copy views into the flat storage. This reduces heap allocations
and improves cache locality compared to per-step `Vector{Int}` fields.
"""
struct NSSSSolverConstants
    # Step metadata
    n_steps::Int
    n_ext_params::Int
    step_types::Vector{UInt8}                    # ANALYTICAL_STEP or NUMERICAL_STEP per step
    descriptions::Vector{String}                 # debug description per step
    block_indices::Vector{Int}                   # numerical block index (0 for analytical)

    # Flat index arrays + per-step ranges
    write_indices::Vector{Int}                   # flat: which sol_vec positions to write
    write_ranges::Vector{UnitRange{Int}}         # per-step range into write_indices
    aux_write_indices::Vector{Int}               # flat: aux write positions
    aux_write_ranges::Vector{UnitRange{Int}}     # per-step range into aux_write_indices
    param_gather_indices::Vector{Int}            # flat: numerical param gather (0-length for analytical)
    param_gather_ranges::Vector{UnitRange{Int}}  # per-step range
    var_gather_indices::Vector{Int}              # flat: numerical var gather (0-length for analytical)
    var_gather_ranges::Vector{UnitRange{Int}}    # per-step range

    # Flat bounds arrays + per-step ranges (analytical bounds for clamping)
    lower_bounds::Vector{Float64}
    upper_bounds::Vector{Float64}
    has_bounds::BitVector
    bounds_ranges::Vector{UnitRange{Int}}        # per-step range into lower/upper/has_bounds

    # Flat bounds arrays for numerical block solver
    numerical_lbs::Vector{Float64}
    numerical_ubs::Vector{Float64}
    numerical_bounds_ranges::Vector{UnitRange{Int}}  # per-step range into numerical_lbs/ubs

    # Flat error buffer sizing per step
    error_sizes::Vector{Int}                     # size of error output for each step
    aux_error_sizes::Vector{Int}                 # size of aux error output (numerical steps)
end


"""
Shared scratch buffers reused across all steps during a single solve pass.

All buffers are pre-allocated to the maximum size needed across all steps,
avoiding per-step allocation. Steps use `@view` slices into these buffers.
"""
mutable struct NSSSSolverWorkspace
    main_buffer::Vector{Float64}      # for eval_func! output or params_and_solved_vars gather
    aux_buffer::Vector{Float64}       # for aux_func! output
    error_buffer::Vector{Float64}     # for error_func! / aux_error_func! output
    params_vec_buffer::Vector{Float64} # extended parameter vector (bounded + calibration_no_var)
    sol_vec_buffer::Vector{Float64}   # solution vector across NSSS steps
    output_buffer::Vector{Float64}    # returned NSSS output (subset view materialized into reusable buffer)
    guess_buffer::Vector{Float64}     # for initial_guess in numerical steps
    inits::Vector{Vector{Float64}}    # 2-element container: [clamped_guess, cached_params]
    params_and_solved_vars_buffer::Vector{Float64}  # gathered block inputs (params + solved vars)
    lbs_buffer::Vector{Float64}       # numerical lower bounds for current block
    ubs_buffer::Vector{Float64}       # numerical upper bounds for current block
    scaled_parameters_buffer::Vector{Float64} # continuation interpolation scratch
    continuation::CircularBuffer{Vector{Vector{Float64}}} # continuation warm-start cache
    continuation_capacity::Int
    check_residual::Vector{Float64}  # for NSSS_check in get_NSSS_and_parameters (n_equations + n_calibration)
    has_undefined_value::Bool        # solution of an equation was not finite and replaced by zero
end


"""Construct an empty `NSSSSolverFunctions` with no steps."""
NSSSSolverFunctions() = NSSSSolverFunctions(
    Function[],
    Function[],
    Function[],
    Union{Nothing,ss_solve_block{Float64}}[],
)

"""Construct an empty `NSSSSolverConstants` with no steps."""
NSSSSolverConstants() = NSSSSolverConstants(
    0,
    0,
    UInt8[], String[], Int[],
    Int[], UnitRange{Int}[],
    Int[], UnitRange{Int}[],
    Int[], UnitRange{Int}[],
    Int[], UnitRange{Int}[],
    Float64[], Float64[], BitVector(), UnitRange{Int}[],
    Float64[], Float64[], UnitRange{Int}[],
    Int[], Int[],
)

"""Construct an empty `NSSSSolverWorkspace` with no buffers."""
NSSSSolverWorkspace() = NSSSSolverWorkspace(
    Float64[], Float64[], Float64[], Float64[], Float64[], Float64[], Float64[],
    [Float64[], Float64[Inf]],
    Float64[], Float64[], Float64[],
    Float64[], CircularBuffer{Vector{Vector{Float64}}}(1), 1,
    Float64[], false,
)

mutable struct valid_for_caches
    non_stochastic_steady_state::Vector{Float64}
    jacobian::Vector{Float64}
    hessian::Vector{Float64}
    third_order_derivatives::Vector{Float64}
    first_order_solution::Vector{Float64}
    first_order_obc_solution::Vector{Float64}
    piecewise_obc_solutions::Vector{Float64}
    second_order_solution::Vector{Float64}
    pruned_second_order_solution::Vector{Float64}
    second_order_stochastic_steady_state::Vector{Float64}
    pruned_second_order_stochastic_steady_state::Vector{Float64}
    third_order_solution::Vector{Float64}
    pruned_third_order_solution::Vector{Float64}
    third_order_stochastic_steady_state::Vector{Float64}
    pruned_third_order_stochastic_steady_state::Vector{Float64}
    covariance_first_order::Vector{Float64}
    covariance_second_order::Vector{Float64}
    covariance_third_order::Vector{Float64}
    covariance_third_order_obs_key::Vector{Int}
    covariance_third_order_autocorr::Vector{Float64}
    covariance_third_order_autocorr_obs_key::Vector{Int}
    covariance_third_order_autocorr_periods::Vector{Int}
end


valid_for_caches() = valid_for_caches(
    Float64[],
    Float64[],
    Float64[],
    Float64[],
    Float64[],
    Float64[],
    Float64[],
    Float64[],
    Float64[],
    Float64[],
    Float64[],
    Float64[],
    Float64[],
    Float64[],
    Float64[],
    Float64[],
    Float64[],
    Float64[],
    Int[],
    Float64[],
    Int[],
    Int[],
)


"""
An occasionally binding constraint on the reduced system of a
`PiecewiseObcSolution`. All positions are rows of the reduced system.

The distance to a constraint is positive on the side where it is slack. It is
`binding_constant + sign * active` in a period in which the constraint binds
and `slack_constant + slack_slope * slack_row` in a period in which it does not.
"""
struct PiecewiseObcConstraint
    equation::Int                 # equation Χ[0] = max(χˡ[0], χʳ[0]) (or min)
    maximum::Int                  # Χ
    active::Int                   # argument that holds at the steady state
    inactive::Int                 # the other argument
    sign::Float64                 # +1 for max, -1 for min
    binding_constant::Float64
    constants::Vector{Float64}    # value of the other argument at the steady state, by order
    slack_row::Int
    slack_slope::Float64
    slack_constant::Float64
    scale::Float64
end

"""
Policy of one period given the regimes that are expected from then on.
"""
struct PiecewiseObcPolicy
    𝐒::NTuple{3, Matrix{Float64}}                  # all variables in [states; σ; shocks], packed columns
    path::NTuple{3, Matrix{Float64}}               # states and distances in [states; σ]
    before::Dict{UInt64, PiecewiseObcPolicy}       # policies one period earlier, by the regimes of that period
end

"""
Piecewise perturbation solution of order 1 to 3 of a model with occasionally
binding constraints (see `piecewise_perturbation.jl`). The reduced system leaves
out the anticipated constraint shocks and the variables that carry them.
"""
struct PiecewiseObcSolution
    order::Int
    vars::Vector{Int}                              # variables of the model in the reduced system
    exos::Vector{Int}                              # shocks of the model in the reduced system
    lead_rows::Vector{Int}
    state_rows::Vector{Int}
    ∇₊::Matrix{Float64}
    ∇₀::Matrix{Float64}
    ∇₋ₑ::Matrix{Float64}                           # derivatives in [states; σ; shocks]
    ∇₂::SparseMatrixCSC{Float64, Int}              # packed pairs of arguments
    ∇₂ᶠ::SparseMatrixCSC{Float64, Int}             # all pairs of arguments
    ∇₃::SparseMatrixCSC{Float64, Int}              # packed triples of arguments
    constraints::Vector{PiecewiseObcConstraint}
    horizon::Int                                   # periods in which the constraints are enforced
    root::Base.RefValue{PiecewiseObcPolicy}        # policy of the model, no constraint binds
    linear::Union{Nothing, PiecewiseObcSolution}   # solution of order 1, for the first guess
    kept::Base.RefValue{Int}                       # bytes of the policies that are kept
end


"""
Stored computation results that can be reused across function calls.

Caches store the final outputs of expensive computations (steady state, perturbation solutions).
Each cache is reused only when marked valid for the active parameter vector in `valid_for`.

Purpose: Avoid recomputation when the same result is needed multiple times.

Fields:
- `valid_for`: Parameter vectors for which each cache entry is valid
- Perturbation derivatives (`jacobian`, `hessian`, `third_order_derivatives`): 
  Model derivative matrices evaluated at steady state
- Perturbation solutions (`first_order_solution_matrix`, `second_order_solution`, etc.):
  Policy function coefficient matrices
- `non_stochastic_steady_state`: NSSS solution values
- `solver`: Recent solver guesses for warm-starting

Relationship to other structs:
- Caches are computed using `constants` (for dimensions/structure) and `workspaces` (for temporary buffers)
- Caches are read by get_* functions (get_irf, simulate, etc.)
- Caches are reused only when `valid_for` matches current `parameter_values`
"""
mutable struct caches
    valid_for::valid_for_caches
    
    # =========================================================================
    # PERTURBATION DERIVATIVE CACHES
    # Computed by model derivative functions, used by perturbation solvers
    # =========================================================================
    jacobian::AbstractMatrix{<: Real}                      # ∇f at SS
    jacobian_parameters::AbstractMatrix{<: Real}           # ∂∇f/∂θ, stored as (targets × vec(∇f))
    jacobian_SS_and_pars::AbstractMatrix{<: Real}          # ∂∇f/∂(SS,θ), stored as (targets × vec(∇f))
    hessian::AbstractMatrix{<: Real}                       # ∇²f at SS
    hessian_parameters::AbstractMatrix{<: Real}            # ∂∇²f/∂θ, stored as (vec(∇²f) × targets)
    hessian_SS_and_pars::AbstractMatrix{<: Real}           # ∂∇²f/∂(SS,θ), stored as (vec(∇²f) × targets)
    third_order_derivatives::AbstractMatrix{<: Real}       # ∇³f at SS
    third_order_derivatives_parameters::AbstractMatrix{<: Real}  # ∂∇³f/∂θ, stored as (vec(∇³f) × targets)
    third_order_derivatives_SS_and_pars::AbstractMatrix{<: Real} # ∂∇³f/∂(SS,θ), stored as (vec(∇³f) × targets)
    
    # =========================================================================
    # PERTURBATION SOLUTION CACHES
    # Policy function coefficient matrices (𝐒₁, 𝐒₂, 𝐒₃)
    # =========================================================================
    first_order_solution_matrix::Matrix{<: Real}           # 𝐒₁ - first order policy
    first_order_obc_solution_matrix::Matrix{<: Real}       # Ŝ₁ - first order OBC policy
    piecewise_obc_solutions::Dict{Int, PiecewiseObcSolution} # piecewise solutions by order
    qme_solution::Matrix{<: Real}                          # Quadratic matrix eqn solution
    second_order_stochastic_steady_state::Vector{<: Real}  # E[x] deviation from NSSS (2nd)
    second_order_solution::AbstractMatrix{<: Real}         # 𝐒₂ - second order policy
    pruned_second_order_stochastic_steady_state::Vector{<: Real}  # Pruned 2nd order SSS
    third_order_stochastic_steady_state::Vector{<: Real}   # E[x] deviation (3rd)
    third_order_solution::AbstractMatrix{<: Real}          # 𝐒₃ - third order policy
    pruned_third_order_stochastic_steady_state::Vector{<: Real}   # Pruned 3rd order SSS
    
    # =========================================================================
    # STEADY STATE CACHES
    # =========================================================================
    non_stochastic_steady_state::Vector{<: Real}           # NSSS values
    solver::CircularBuffer{Vector{Vector{Float64}}}  # Recent solver guesses
    NSSS_∂equations_∂parameters::AbstractMatrix{<: Real}  # Dedicated NSSS SS sensitivity
    NSSS_∂equations_∂SS_and_pars::AbstractMatrix{<: Real} # Dedicated NSSS SS Jacobian
    
    # =========================================================================
    # LYAPUNOV SOLUTION CACHES
    # Covariance matrices from Lyapunov equation solves
    # =========================================================================
    covariance_first_order::Matrix{Float64}                # 1st order Lyapunov solution
    covariance_second_order::Matrix{Float64}               # 2nd order Lyapunov solution
    covariance_third_order::Matrix{Float64}                # 3rd order assembled Σʸ₃
    covariance_third_order_autocorr::Matrix{Float64}       # 3rd order autocorrelation matrix
    
    # =========================================================================
    # UNIT ROOT FLAGS
    # Detected during QME solve, used to skip failed Lyapunov solver attempts
    # =========================================================================
    has_unit_roots::Bool                                    # true if state transition has eigenvalues ≈ 1
end

# Structs for perturbation derivative functions (used for AD)
struct jacobian_functions
    f::Function                     # The main jacobian function
    f_parameters::Function          # Derivative w.r.t. parameters
    f_SS_and_pars::Function         # Derivative w.r.t. steady state and parameters
end

struct hessian_functions
    f::Function                     # The main hessian function
    f_parameters::Function          # Derivative w.r.t. parameters
    f_SS_and_pars::Function         # Derivative w.r.t. steady state and parameters
end

struct third_order_derivatives_functions
    f::Function                     # The main third order derivatives function
    f_parameters::Function          # Derivative w.r.t. parameters
    f_SS_and_pars::Function         # Derivative w.r.t. steady state and parameters
end

mutable struct model_functions
    # NSSS-related functions
    NSSS_check::Function
    NSSS_custom::Union{Nothing, Function}
    NSSS_∂equations_∂parameters::Function
    NSSS_∂equations_∂SS_and_pars::Function
    nsss_solver::NSSSSolverFunctions
    nsss_param_prep!::Union{Nothing, Function}
    # Perturbation derivative functions
    jacobian::jacobian_functions
    hessian::hessian_functions
    third_order_derivatives::third_order_derivatives_functions
    # OBC-related functions
    obc_violation::Function
    obc_constraint_info::Vector{Tuple{Int, Int, Float64}}
    # Whether all functions have been written/compiled
    functions_written::Bool
end


"""
Workspace for find_shocks used in conditional forecasts.

Contains pre-allocated Kronecker product buffers that depend only on n_exo (number of shocks).
All buffers are initialized to 0-dimensional and lazily resized on first use via ensure_find_shocks_buffers!.

Used by find_shocks_conditional_forecast (filter/find_shocks.jl).
"""
mutable struct find_shocks_workspace{T <: Real}
    # Dimension (for reallocation checks)
    n_exo::Int
    
    # 2nd order buffers
    kron_buffer::Vector{T}   # n_exo^2 - for ℒ.kron(x, x)
    kron_buffer2::Matrix{T}  # n_exo^2 × n_exo - for ℒ.kron(J, x), where J = I(n_exo)
    
    # 3rd order buffers
    kron_buffer²::Vector{T}  # n_exo^3 - for ℒ.kron(x, kron_buffer)
    kron_buffer3::Matrix{T}  # n_exo^3 × n_exo - for ℒ.kron(J, kron_buffer)
    kron_buffer4::Matrix{T}  # n_exo^3 × n_exo^2 - for ℒ.kron(kron(J,J), x)

    # Conditional-forecast (find_shocks_conditional_forecast) state-related kron buffers
    n_past::Int
    kron_state_vol::Vector{T}        # (n_past+1)^2 - for ℒ.kron(state_vol, state_vol)
    kron_state_vol3::Vector{T}       # (n_past+1)^3 - for ℒ.kron(state_vol, kron_state_vol) (3rd order)
    kron_state₁₂::Vector{T}          # n_past^2 - for ℒ.kron(state₁, state₂) (3rd order pruned)
    kron_I_state::Matrix{T}          # n_exo*(n_past+1) × n_exo - for ℒ.kron(J, state_vol)
    kron_I_state₂::Matrix{T}         # n_exo*n_past × n_exo - for ℒ.kron(J, state₂) (3rd order pruned)
    kron_I_state_state::Matrix{T}    # n_exo*(n_past+1)^2 × n_exo - for ℒ.kron(J, kron_state_vol) (3rd order)
end


"""
Workspace for inversion filter computations.
Contains pre-allocated buffers for state-related kronecker products and state vectors.
Buffers are lazily allocated and resized as needed via ensure_inversion_buffers!.
"""
mutable struct inversion_workspace{T <: Real}
    # Dimensions (for reallocation checks)
    n_exo::Int
    n_past::Int
    
    # Shock-related kron buffers (2nd order)
    kron_buffer::Vector{T}           # n_exo^2
    kron_buffer2::Matrix{T}          # (n_exo^2, n_exo) - ℒ.kron(J, x) where J = I(n_exo)
    
    # Shock-related kron buffers (3rd order)
    kron_buffer²::Vector{T}          # n_exo^3
    kron_buffer3::Matrix{T}          # (n_exo^3, n_exo)
    kron_buffer4::Matrix{T}          # (n_exo^3, n_exo^2)
    
    # State-related kron buffers
    kron_buffer_state::Matrix{T}     # (n_exo * (n_past+1), n_exo) - ℒ.kron(J, state_vol) where J = I(n_exo)
    kron_shock_state::Vector{T}      # n_exo * (n_past+1) - ℒ.kron(final_shock, state_vol)
    kronstate_vol::Vector{T}         # (n_past+1)^2 - ℒ.kron(state_vol, state_vol)
    kronaug_state::Vector{T}         # (n_past+1+n_exo)^2
    kron_kron_aug_state::Vector{T}   # (n_past+1+n_exo)^3 (3rd order)
    
    # State vectors
    state_vol::Vector{T}             # n_past+1
    aug_state₁::Vector{T}            # n_past+1+n_exo
    aug_state₂::Vector{T}            # n_past+1+n_exo
    
    # Estimation loop temporaries (lazily allocated via ensure_inversion_estimation_buffers!)
    n_cond_var::Int                   # number of conditioning variables (observables)
    shock_independent::Vector{T}     # n_cond_var - shock-independent residual
    init_guess::Vector{T}            # n_exo - initial guess for find_shocks
    Si_buffer::Matrix{T}             # (n_cond_var, n_exo) - effective Jacobian 𝐒ⁱ workspace
    jacc_buffer::Matrix{T}           # (n_cond_var, n_exo) - Jacobian for logdet
    Si2e_buffer::Matrix{T}           # (n_cond_var, n_exo^2) - 𝐒ⁱ²ᵉ workspace for 3rd order
    # First-order inversion filter buffers
    y_obs::Vector{T}                 # n_cond_var - observation prediction
    x_shocks::Vector{T}              # n_exo - recovered shocks
    state_concat::Vector{T}          # n_past + n_exo - for vcat-free concatenation in 1st order
    # Missing-data variant scratch buffers
    JJt_buf::Matrix{T}               # (n_cond_var, n_cond_var) - scratch for non-square sub-LU
    obs_sub_buf::Vector{T}           # n_cond_var - compact sub-observation buffer
    jacc_v_buf::Matrix{T}            # (n_cond_var, n_exo) - per-period sub-Jacobian scratch
    # Pruned third-order augmented state buffers
    aug_state₃::Vector{T}            # n_past+1+n_exo - third state component
    aug_state₁̂::Vector{T}           # n_past+1+n_exo - hat state (vol=0)
    state²⁻_vol::Vector{T}           # n_past+1 - second-order state with volatility slot
    # Third-order state kron buffers
    kronstate_vol³::Vector{T}        # compressed triple of state_vol
    kron_buffer2ss::Vector{T}        # compressed pair of state₁ and state₂
    kron_buffer3sv::Matrix{T}        # shock × compressed state pair × shock
    kron_buffer4sv::Matrix{T}        # compressed shock pair × state
    kron_shock_state2::Vector{T}     # shock × compressed state pair
    kron_shock2_state::Vector{T}     # compressed shock pair × state
    kronaug_state_aux::Vector{T}     # compressed augmented-state pair scratch
    
    # Pullback buffers (for reverse-mode AD in rrule)
    ∂_tmp1::Matrix{T}                # (n_exo, n_past + n_exo)
    ∂_tmp2::Matrix{T}                # (n_past, n_past + n_exo)
    ∂_tmp3::Vector{T}                # n_past + n_exo
    ∂𝐒t⁻::Matrix{T}                  # (n_past, n_past + n_exo)
    ∂data::Matrix{T}                 # (n_past, n_periods)
    # Pullback buffers for pruned second order inversion filter
    ∂𝐒ⁱ²ᵉtmp::Matrix{T}              # (n_exo, n_exo * n_obs)
    ∂𝐒ⁱ²ᵉtmp2::Matrix{T}             # (n_obs, n_exo^2)
    kronSλ::Vector{T}                # n_obs * n_exo
    kronxS::Vector{T}                # n_exo * n_obs

    # Per-period sequence buffers captured by rrule pullbacks (allocated lazily via
    # ensure_inversion_rrule_buffers!).  Each holds one inner array per time period.
    state_seq_rrule::Vector{Vector{T}}        # n_past+1 (first_order: full state copy) or n_past
    state₂_seq_rrule::Vector{Vector{T}}       # n_past   (pruned 2nd / 3rd component)
    state₃_seq_rrule::Vector{Vector{T}}       # n_past   (pruned 3rd component)
    x_seq_rrule::Vector{Vector{T}}            # n_exo
    state¹⁻_vol_seq_rrule::Vector{Vector{T}}  # n_past+1
    aug_state_seq_rrule::Vector{Vector{T}}    # n_past+1+n_exo
    aug_state₁_seq_rrule::Vector{Vector{T}}   # n_past+1+n_exo
    aug_state₂_seq_rrule::Vector{Vector{T}}   # n_past+1+n_exo
    aug_state₃_seq_rrule::Vector{Vector{T}}   # n_past+1+n_exo
    aug_state₁̂_seq_rrule::Vector{Vector{T}}  # n_past+1+n_exo
    𝐒ⁱ_full_seq_rrule::Vector{Matrix{T}}     # (n_cond, n_exo)
    𝐒ⁱ²ᵉ_full_seq_rrule::Vector{Matrix{T}}   # (n_cond, n_exo^2)
    invjac_v_seq_rrule::Vector{Matrix{T}}     # (m_t, m_t) per period — variable size, undef ok
    G_seq_rrule::Vector{Matrix{T}}            # (m_t, m_t) per period — variable size, undef ok
end


"""
Workspace for particle filter computations.

Holds the particle cloud and the per-particle scratch the filters in
`src/filter/particle.jl` reuse every period. Sized by `(nVars, nExo, n_particles)`
and lazily (re)allocated by `ensure_particle_workspace!` — inside a sampler the
likelihood is evaluated thousands of times at the same dimensions, so these
buffers are allocated once for the whole run rather than once per evaluation.

A cloud is stored as `nVars × n_particles` matrices — one per pruned state
component, so one matrix at first, second and third order, two at pruned second
order and three at pruned third order — which is what lets the whole swarm be
propagated with a handful of BLAS `gemm` calls. `pools` is a flat vector of such
matrices handed out in groups of `n_components` by `ensure_particle_pools!`; the
bootstrap filter needs the fewest groups, the tempered filter the most
(ancestors, states, Metropolis proposals, and the swap partners for each).
"""
mutable struct particle_workspace{T <: Real}
    # Dimensions (for reallocation checks)
    nVars::Int
    nExo::Int
    n_particles::Int

    # nVars × n_particles state-component buffers, handed out in groups
    pools::Vector{Matrix{T}}

    # nExo × n_particles shock clouds
    E::Matrix{T}
    E2::Matrix{T}
    Eprop::Matrix{T}

    # per-particle scratch
    W::Vector{T}          # normalised importance weights
    Wn::Vector{T}         # stage weights (tempered)
    logdens::Vector{T}    # log measurement density
    logw::Vector{T}       # log weights
    lam::Vector{T}        # first-stage weights (auxiliary)
    dv::Vector{T}         # quadratic forms (tempered)
    dv2::Vector{T}        # swap partner for dv
    bins::Vector{T}       # cumulative-weight scratch for resampling
    idx::Vector{Int}      # ancestor indices from resampling
end


"""
Workspace for Kalman filter computations.
Contains pre-allocated buffers for state estimates, covariances, and matrix operations.
Buffers are lazily allocated and resized as needed via ensure_kalman_workspaces!.
"""
mutable struct kalman_workspace{T <: Real}
    # Dimensions (for reallocation checks)
    n_obs::Int
    n_states::Int
    
    # State and observation vectors
    u::Vector{T}             # n_states - state estimate
    z::Vector{T}             # n_obs - predicted observation
    ztmp::Vector{T}          # n_obs - temp for observation
    utmp::Vector{T}          # n_states - temp for state
    
    # Matrix buffers
    Ctmp::Matrix{T}          # (n_obs, n_states) - C*P buffer
    𝐁::Matrix{T}             # (n_states, n_states) - B*B' buffer
    F::Matrix{T}             # (n_obs, n_obs) - innovation covariance
    K::Matrix{T}             # (n_states, n_obs) - Kalman gain
    tmp::Matrix{T}           # (n_states, n_states) - temp for P
    Ptmp::Matrix{T}          # (n_states, n_states) - temp for P

    # FastLapackInterface LU workspace for F factorization/solves
    fast_lu_ws_f::FastLapackInterface.LUWs
    fast_lu_dims_f::NTuple{2, Int}
    fast_lu_rhs_t_k::Matrix{T} # (n_obs, n_states) scratch for right solves

    # Per-period sequence buffers captured by the kalman rrule pullback (allocated
    # lazily via ensure_kalman_rrule_buffers!).  Each holds Tt inner arrays.
    u_seq_rrule::Vector{Vector{T}}      # n_states
    P_seq_rrule::Vector{Matrix{T}}      # (n_states, n_states)
    CP_seq_rrule::Vector{Matrix{T}}     # (n_obs, n_states)
    K_seq_rrule::Vector{Matrix{T}}      # (n_states, n_obs)
    invF_seq_rrule::Vector{Matrix{T}}   # (n_obs, n_obs)
    v_seq_rrule::Vector{Vector{T}}      # n_obs
end


mutable struct higher_order_workspace{F <: Real, G <: AbstractFloat, H <: Real}
    tmpkron0::SparseMatrixCSC{F, Int}
    tmpkron1::SparseMatrixCSC{F, Int}
    tmpkron11::SparseMatrixCSC{F, Int}
    tmpkron12::SparseMatrixCSC{F, Int}
    tmpkron2::SparseMatrixCSC{F, Int}
    tmpkron22::SparseMatrixCSC{F, Int}
    tmp_sparse_prealloc1::Tuple{Vector{Int}, Vector{Int}, Vector{F}, Vector{Int}, Vector{Int}, Vector{Int}, Vector{F}}
    tmp_sparse_prealloc2::Tuple{Vector{Int}, Vector{Int}, Vector{F}, Vector{Int}, Vector{Int}, Vector{Int}, Vector{F}}
    tmp_sparse_prealloc3::Tuple{Vector{Int}, Vector{Int}, Vector{F}, Vector{Int}, Vector{Int}, Vector{Int}, Vector{F}}
    tmp_sparse_prealloc4::Tuple{Vector{Int}, Vector{Int}, Vector{F}, Vector{Int}, Vector{Int}, Vector{Int}, Vector{F}}
    tmp_sparse_prealloc5::Tuple{Vector{Int}, Vector{Int}, Vector{F}, Vector{Int}, Vector{Int}, Vector{Int}, Vector{F}}
    tmp_sparse_prealloc6::Tuple{Vector{Int}, Vector{Int}, Vector{F}, Vector{Int}, Vector{Int}, Vector{Int}, Vector{F}}
    tmp_sparse_prealloc7::Tuple{Vector{Int}, Vector{Int}, Vector{F}, Vector{Int}, Vector{Int}, Vector{Int}, Vector{F}}
    𝐒₁::Matrix{F}
    𝐒₁₋╱𝟏ₑ::Matrix{F}
    Ŝ::Matrix{F}
    sylvester_workspace::sylvester_workspace{G, H}
    ∂∇_vec::Vector{F}          # Flattened cotangent buffer for low-level higher-order derivative pullbacks
    # Pullback gradient buffers (lazily allocated, used in rrule pullback functions)
    # Second order pullback buffers
    ∂∇₂::Matrix{F}
    ∂∇₁::Matrix{F}
    ∂𝐒₁::Matrix{F}
    ∂spinv::Matrix{F}
    ∂𝐒₁₋╱𝟏ₑ::Matrix{F}
    ∂𝐒₁₊╱𝟎::Matrix{F}
    ∂⎸𝐒₁𝐒₁₋╱𝟏ₑ⎹╱𝐒₁╱𝟏ₑ₋::Matrix{F}
    # Third order pullback buffers (only dense matrices)
    ∂∇₁_3rd::Matrix{F}  # separate from 2nd order since dimensions differ
    ∂𝐒₁_3rd::Matrix{F}  # separate from 2nd order since dimensions differ
    ∂spinv_3rd::Matrix{F}  # separate from 2nd order since dimensions differ
    ∂∇₂_3rd::Matrix{F}
    ∂∇₃_3rd::Matrix{F}
    ∂𝐒₂_3rd::Matrix{F}
    ∂𝐒₁₋╱𝟏ₑ_3rd::Matrix{F}
    ∂𝐒₁₊╱𝟎_3rd::Matrix{F}
    ∂⎸𝐒₁𝐒₁₋╱𝟏ₑ⎹╱𝐒₁╱𝟏ₑ₋_3rd::Matrix{F}
    # Third order pullback temporary buffers (reused across calls)
    ∂𝐒₂₊╱𝟎_3rd::Matrix{F}
    ∂R_c_3rd::Matrix{F}
    ∂L_c_3rd::Matrix{F}
    ∂L_d_3rd::Matrix{F}
    ∂R_d_3rd::Matrix{F}
    ∂𝐒₂₋╱𝟎_3rd::Matrix{F}
    ∂𝐒₁₋╱𝟏ₑ_t8_3rd::Matrix{F}
    ∂𝐒₁₊╱𝟎_tmp_3rd::Matrix{F}
    ∂𝐒₁₊╱𝟎_tk0_3rd::Matrix{F}
    ∂tmpkron0_σ_3rd::Matrix{F}
    ∂aux_3rd::Matrix{F}
    ∂S1S1_from_ck_3rd::Matrix{F}
    ∂S1p0_kron_sigma_3rd::Matrix{F}
    ∂S1p0_left_3rd::Matrix{F}
    ∂S1p0_right_3rd::Matrix{F}
    # Third order pullback intermediate product buffers (for mul!)
    ∂A_3rd::Matrix{F}
    ∂B_sylv_3rd::Matrix{F}
    ∂𝐗₃_3rd::Matrix{F}
    ∂𝐗₃_pre_3rd::Matrix{F}
    ∂out2_3rd::Matrix{F}
    ∂∇₁₊_3rd::Matrix{F}
    ∂∇₁₊𝐒₁➕∇₁₀_3rd::Matrix{F}
    ∇₂t_∂out2_3rd::Matrix{F}
    mul_tmp_3rd::Matrix{F}
    # Dense LU cache (FastLapackInterface getrf!) for SSS Newton iter ∂x \ Δx
    # Used by primal, rrule forward loop, and ForwardDiffExt (which strips Duals to Float64 first).
    # Safe to share across calls because the cache is only mutated during forward Newton iteration;
    # rrule pullback does not access this buffer (it builds a fresh LU on a different matrix).
    dx_lu_buffer::dense_lu_cache
    # Dense LU cache (FastLapackInterface getrf!) for the SSS common-block solve
    # tmp = (I_nPast - 𝐒₁[past, 1:nPast]); collect(tmp \ vec). Shared by primal and rrule.
    sss_tmp_lu_buffer::dense_lu_cache
    # Dedicated FastLapackInterface LU workspace for the SSS pullback transpose solve
    fast_lu_ws_sss_pullback::FastLapackInterface.LUWs
    fast_lu_dims_sss_pullback::NTuple{2, Int}
    # SSS Newton compressed-kron buffers (Float64 path; shared by primal, rrule forward loop, and ForwardDiffExt)
    x_aug_buf::Vector{F}            # length nPast+1, holds [x; 1]
    kron_x_aug_xx::Vector{F}        # compressed pair terms of x_aug with itself
    kron_x_aug_x_kron::Vector{F}    # compressed triple terms of x_aug with itself; 3rd order only
    kron_x_aug_I::Matrix{F}         # compressed pair terms of x_aug with I_nPast
    kron_x_kron_I::Matrix{F}        # compressed triple terms of x_aug with itself and I_nPast; 3rd order only
    # ForwardDiff partials buffers for stochastic steady state (accessed via model struct)
    ∂x_second_order::Matrix{H}     # For second order SSS partials
    ∂x_third_order::Matrix{H}      # For third order SSS partials
end


"""
Pre-allocated workspaces for temporary buffers across all computational routines.

Workspaces are reused across function calls to avoid repeated heap allocations.
They contain no persistent state - all values are overwritten on each use.
Most workspaces are lazily resized when dimensions change (via ensure_*_buffers! functions).

Purpose: Speed up computation by eliminating allocation overhead in hot loops.

Fields:
- `second_order/third_order`: Higher-order perturbation solution workspaces
- `custom_steady_state`: Buffer for custom steady state evaluation
- `first_order`: First-order perturbation solver workspace
- `qme_doubling`: Quadratic matrix equation doubling solver workspace
- `lyapunov_*`: Lyapunov equation solver workspaces (1st, 2nd, 3rd order)
- `sylvester_*`: Sylvester equation solver workspace
- `find_shocks`: Conditional forecast shock finding workspace
- `inversion`: Inversion filter workspace
- `kalman`: Kalman filter workspace

Relationship to other structs:
- Workspaces are sized based on values from `constants` (variable counts, etc.)
- Workspaces are used when computing values stored in `caches`
- Workspaces do NOT store results - those go in `caches`
"""
mutable struct workspaces
    # Higher-order perturbation solution workspaces
    second_order::higher_order_workspace        # Kronecker products, sparse preallocs
    third_order::higher_order_workspace         # Separate workspace for 3rd order
    # Steady state buffer
    custom_steady_state::Vector{Float64} # For custom SS function evaluation
    # Matrix equation solver workspaces
    first_order::first_order_workspace{Float64, Float64} # First-order perturbation solver
    qme_doubling::qme_doubling_workspace{Float64, Float64} # QME doubling solver
    schur::schur_workspace{Float64}                      # Schur-based QME solver
    lyapunov_1st_order::lyapunov_workspace{Float64, Float64}  # Covariance (1st order moments)
    lyapunov_2nd_order::lyapunov_workspace{Float64, Float64}  # Covariance (2nd order moments)
    lyapunov_3rd_order::lyapunov_workspace{Float64, Float64}  # Covariance (3rd order moments)
    lyapunov_block::lyapunov_workspace{Float64, Float64}      # Block-triangular inner Lyapunov
    sylvester_1st_order::sylvester_workspace{Float64, Float64} # Sylvester equation
    sylvester_block::sylvester_workspace{Float64, Float64}    # Block-triangular Sylvester
    # Filter workspaces
    find_shocks::find_shocks_workspace{Float64}  # Conditional forecast shock finding
    inversion::inversion_workspace{Float64}      # Inversion filter
    kalman::kalman_workspace{Float64}            # Kalman filter
    particle::particle_workspace{Float64}        # Particle filters
    # NSSS solver shared scratch buffers
    nsss_solver::NSSSSolverWorkspace
end



struct post_parameters_macro
    parameters_as_function_of_parameters::Vector{Symbol}
    ss_symbolic_mode::Symbol
    ss_solver_parameters_algorithm::Symbol
    ss_solver_parameters_maxtime::Float64
    guess::Dict{Symbol, Float64}
    ss_calib_list::Vector{Set{Symbol}}
    par_calib_list::Vector{Set{Symbol}}
    # ss_no_var_calib_list::Vector{Set{Symbol}}
    # par_no_var_calib_list::Vector{Set{Symbol}}
    bounds::Dict{Symbol,Tuple{Float64,Float64}}
end

struct post_complete_parameters{S <: Union{Symbol, String}}
    parameters::Vector{Symbol}
    missing_parameters::Vector{Symbol}
    dyn_var_future_idx::Vector{Int}
    dyn_var_present_idx::Vector{Int}
    dyn_var_past_idx::Vector{Int}
    dyn_ss_idx::Vector{Int}
    # shocks_ss::Vector{Int}
    diag_nVars::ℒ.Diagonal{Bool, Vector{Bool}}
    var_axis::Vector{S}
    calib_axis::Vector{S}
    exo_axis_plain::Vector{S}
    exo_axis_with_subscript::Vector{S}
    # var_has_curly::Bool
    # exo_has_curly::Bool
    SS_and_pars_names::Vector{Symbol}
    # all_variables::Vector{Symbol}
    # NSSS_labels::Vector{Symbol}
    # aux_indices::Vector{Int}
    # processed_all_variables::Vector{Symbol}
    full_NSSS_display::Vector{S}
    steady_state_expand_matrix::SparseMatrixCSC{Float64, Int}
    custom_ss_expand_matrix::SparseMatrixCSC{Float64, Int}
    vars_in_ss_equations::Vector{Symbol}
    vars_in_ss_equations_with_aux::Vector{Symbol}
    ss_var_idx_in_var_and_calib::Vector{Int}
    calib_idx_in_var_and_calib::Vector{Int}
    SS_and_pars_names_lead_lag::Vector{Symbol}
    # SS_and_pars_names_no_exo::Vector{Symbol}
    SS_and_pars_no_exo_idx::Vector{Int}
    vars_idx_excluding_aux_obc::Vector{Int}
    vars_idx_excluding_obc::Vector{Int}
    initialized::Bool
    dyn_index::UnitRange{Int}
    reverse_dynamic_order::Vector{Int}
    comb::Vector{Int}
    future_not_past_and_mixed_in_comb::Vector{Int}
    past_not_future_and_mixed_in_comb::Vector{Int}
    Ir::ℒ.Diagonal{Bool, Vector{Bool}}
    I_n::ℒ.Diagonal{Bool, Vector{Bool}}
    nabla_zero_cols::UnitRange{Int}
    nabla_minus_cols::UnitRange{Int}
    nabla_e_start::Int
    expand_future::Matrix{Bool}
    expand_past::Matrix{Bool}
    past_not_future_and_mixed_in_present_but_not_only::Vector{Int}
    # Schur QME cached indices and constant matrices
    indices_past_not_future_in_comb::Vector{Int}
    I_nPast_not_mixed::Matrix{Bool}      # I_nPast[not_mixed_in_past_idx,:]
    Ir_past_selector::Matrix{Bool}       # Ir[past_not_future_and_mixed_in_comb,:]
    schur_Z₊::Matrix{Bool}               # zeros(nMixed, nFuture_not_past_and_mixed)
    schur_I₊::Matrix{Bool}               # I(nFuture_not_past_and_mixed)[mixed_in_future_idx,:]
    schur_Z₋::Matrix{Bool}               # zeros(nMixed, nPast_not_future_and_mixed)
    schur_I₋::Matrix{Bool}               # I_nPast[mixed_in_past_idx,:]
    nsss_dependencies::Any
    nsss_n_sol::Int
    nsss_output_indices::Vector{Int}
    nsss_n_ext_params::Int
    nsss_sol_names::Vector{Symbol}
    nsss_exo_zero_indices::Vector{Int}
    nsss_param_names_ext::Vector{Symbol}
    nsss_fastest_solver_parameter_idx::Int
end

"""
Model structure constants that are fixed once @model and @parameters macros are processed.

These values describe the model's structure (variable counts, indices, auxiliary matrices)
and never change after model definition. They are computed once and reused across all
subsequent operations (solving, simulation, estimation).

Fields:
- `post_model_macro`: Variable/shock counts, indices, timing info from @model
- `post_parameters_macro`: Parameter configuration from @parameters
- `post_complete_parameters`: Computed indices, display axes, expansion matrices
- `second_order`: Auxiliary matrices and computational constants for 2nd order perturbation
- `third_order`: Auxiliary matrices and computational constants for 3rd order perturbation

Relationship to other structs:
- Constants are populated during macro expansion and early solve!() calls
- Workspaces use constants to determine buffer sizes
- Caches store results computed using constants
"""
mutable struct constants#{F <: Real, G <: AbstractFloat}
    # Model structure from @model macro (variable counts, indices, timing)
    post_model_macro::post_model_macro
    # Parameter configuration from @parameters macro
    post_parameters_macro::post_parameters_macro
    # Derived indices and display info (computed after both macros)
    post_complete_parameters::post_complete_parameters
    # Second-order perturbation auxiliary matrices and indices
    second_order::second_order_indices
    # Third-order perturbation auxiliary matrices and indices
    third_order::third_order_indices
    # NSSS solver step constants (indices, bounds, metadata)
    nsss_solver::NSSSSolverConstants
end

mutable struct solver_parameters
    # xtol::Float64 
    # ftol::Float64 
    # rel_xtol::Float64 
    # iterations::Int
    ϕ̄::Float64    
    ϕ̂::Float64    
    μ̄¹::Float64   
    μ̄²::Float64   
    p̄¹::Float64   
    p̄²::Float64   
    ρ::Float64    
    ρ¹::Float64   
    ρ²::Float64   
    ρ³::Float64   
    ν::Float64    
    λ¹::Float64   
    λ²::Float64   
    λ̂¹::Float64   
    λ̂²::Float64   
    λ̅¹::Float64   
    λ̅²::Float64   
    λ̂̅¹::Float64   
    λ̂̅²::Float64   
    starting_value::Float64
    transformation_level::Int
    shift::Float64 
    backtracking_order::Int
end

"""
Counters for steady state and perturbation solves.

Each counter tracks total attempts and failed attempts, with separate tallies
for estimation routines. Perturbation counters are split by order (1, 2, 3).
"""
mutable struct SolveCounters
    # Steady state solve counters (total = all attempts, failed = only failures)
    ss_solves_total::Int
    ss_solves_failed::Int
    ss_solves_total_estimation::Int
    ss_solves_failed_estimation::Int
    
    # First order perturbation solve counters
    first_order_solves_total::Int
    first_order_solves_failed::Int
    first_order_solves_total_estimation::Int
    first_order_solves_failed_estimation::Int
    
    # Second order perturbation solve counters
    second_order_solves_total::Int
    second_order_solves_failed::Int
    second_order_solves_total_estimation::Int
    second_order_solves_failed_estimation::Int
    
    # Third order perturbation solve counters
    third_order_solves_total::Int
    third_order_solves_failed::Int
    third_order_solves_total_estimation::Int
    third_order_solves_failed_estimation::Int
end

# Constructor with default values
SolveCounters() = SolveCounters(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)

"""
The main model struct containing all model data, organized into four categories:

1. **User-facing data**:
   - `model_name`: Name of the model (from @model macro)
   - `parameter_values`: Current parameter values (can be modified by user)
   - `equations`: Original and transformed model equations

2. **Constants** (`constants`): Model structure information that never changes
   - Variable/shock counts, indices, timing info
   - Perturbation auxiliary matrices
   - See [`constants`](@ref) for details

3. **Workspaces** (`workspaces`): Pre-allocated temporary buffers
   - Reused across function calls to avoid allocations
   - No persistent state - overwritten on each use
   - See [`workspaces`](@ref) for details

4. **Caches** (`caches`): Stored computation results
   - Perturbation solutions, steady state values
   - Invalidated when parameters change
   - See [`caches`](@ref) for details

5. **Functions** (`functions`): Compiled model functions
   - Steady state solvers, derivative evaluators
   - Policy function evaluators

Typical usage:
```julia
@model MyModel begin ... end
@parameters MyModel begin ... end
# MyModel is now a fully initialized ℳ struct
get_irf(MyModel)  # Uses constants + workspaces → caches → returns IRF
```
"""
mutable struct ℳ
    # =========================================================================
    # USER-FACING MODEL DATA
    # =========================================================================
    model_name::Any                           # Model identifier
    parameter_values::Vector{Float64}         # Current parameter values (mutable)

    # =========================================================================
    # MODEL EQUATIONS (various representations)
    # =========================================================================
    equations::equations                      # Original, dynamic, and SS equations

    # =========================================================================
    # COMPUTATION INFRASTRUCTURE (see struct documentation for details)
    # =========================================================================
    caches::caches                            # Stored results (invalidated on param change)
    constants::constants                      # Model structure (never changes after init)
    workspaces::workspaces                    # Temporary buffers (reused, no state)
    functions::model_functions                # Compiled model functions

    counters::SolveCounters                   # Solve counters (steady state and perturbation)

    revision_history::Vector{RevisionEntry}   # log of equation-modification operations
end
