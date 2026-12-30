import Zygote, FiniteDifferences, DifferentiationInterface

# if !test_higher_order
    include("../models/Guerrieri_Iacoviello_2017.jl")
    SSvals = get_SS(Guerrieri_Iacoviello_2017)

    @test isapprox(SSvals([:b,:c,:k,:r],[:Steady_state]),[3.7449, 1.01054, 16.5337, 1.01005],rtol = 1e-4)

    var_dec = get_var_decomp(Guerrieri_Iacoviello_2017)

    @test isapprox(var_dec([:dw,:k,:b],:eps_j) * 100, [0.38, 1.66, 83.52],rtol = 1e-3)
    @test isapprox(var_dec([:y,:r,:c],:eps_r) * 100, [7.35, 31.93, 0.59],rtol = 1e-3)

    write_to_dynare_file(Guerrieri_Iacoviello_2017)
    translate_dynare_file("Guerrieri_Iacoviello_2017.mod")
    include("Guerrieri_Iacoviello_2017.jl")
    # get_solution(Guerrieri_Iacoviello_2017)
    Guerrieri_Iacoviello_2017 = nothing


    include("models/SW07_nonlinear.jl")
    SSvals = get_SS(SW07_nonlinear)

    @test isapprox(SSvals([:robs, :y, :kflex, :ygap],[:Steady_state]),[1.62996, 1.36422, 7.55624, 0],rtol = 1e-4)

    var_dec = get_var_decomp(SW07_nonlinear)

    @test isapprox(var_dec([:y,:yflex,:labobs],:ea) * 100, [10.10, 89.47, 0.53],rtol = 1e-3)
    @test isapprox(var_dec([:y,:r,:c],:epinf) * 100, [36.42, 29.30, 22.62],rtol = 1e-3)

    model = SW07_nonlinear
    
    observables = [:k,:c,:y]

    Random.seed!(1)
    simulated_data = simulate(model)

    get_loglikelihood(model, simulated_data(observables, :, :simulate), model.parameter_values, verbose = true)

    back_grad = DifferentiationInterface.gradient(x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), functionality_test_ad(config = nothing), model.parameter_values)
    zygote_back_grad = Zygote.gradient(x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), model.parameter_values)[1]
    
    # fin_grad = FiniteDifferences.grad(FiniteDifferences.central_fdm(3,1), x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = false), model.parameter_values)
        
    for i in 1:100        
        local fin_grad = FiniteDifferences.grad(FiniteDifferences.central_fdm(4,1),x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x), model.parameter_values)
        if isfinite(ℒ.norm(fin_grad))
            println("Finite differences worked after $i iterations")
            @test isapprox(back_grad, fin_grad[1], rtol = 1e-6)
            @test isapprox(zygote_back_grad, fin_grad[1], rtol = 1e-6)
            break
        end
    end

    # @test isapprox(back_grad, fin_grad[1], rtol = 1e-6)

    write_to_dynare_file(SW07_nonlinear)
    translate_dynare_file("SW07_nonlinear.mod")
    include("SW07_nonlinear.jl")
    get_solution(SW07_nonlinear)
    SW07_nonlinear = nothing


    include("models/Backus_Kehoe_Kydland_1992.jl")
    SSvals = get_SS(Backus_Kehoe_Kydland_1992)

    @test isapprox(SSvals(["A{F}","K{H}","L{F}","LGM"],["Steady_state"]),[0.606436, 11.0148, 0.696782, 0.278732],rtol = 1e-4)

    var_dec = get_var_decomp(Backus_Kehoe_Kydland_1992)

    @test isapprox(var_dec(["K{F}","Y{H}","Z{F}"],"E{F}") * 100, [51.34, 42.44, 52.59],rtol = 1e-3)
    @test isapprox(var_dec(["K{F}","Y{H}","Z{F}"],"E{H}") * 100, [48.66, 57.56, 47.41],rtol = 1e-3)

    model = Backus_Kehoe_Kydland_1992

    observables = ["C{F}","C{H}"]

    Random.seed!(1)
    simulated_data = simulate(model)

    get_loglikelihood(model, simulated_data(observables, :, :simulate), model.parameter_values, verbose = true)

    back_grad = DifferentiationInterface.gradient(x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), functionality_test_ad(config = nothing), model.parameter_values)
    zygote_back_grad = Zygote.gradient(x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), model.parameter_values)[1]

    # fin_grad = FiniteDifferences.grad(FiniteDifferences.central_fdm(4,1),x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), model.parameter_values)

    for i in 1:100        
        local fin_grad = FiniteDifferences.grad(FiniteDifferences.central_fdm(4,1),x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x), model.parameter_values)
        if isfinite(ℒ.norm(fin_grad))
            println("Finite differences worked after $i iterations")
            @test isapprox(back_grad, fin_grad[1], rtol = 1e-6)
            @test isapprox(zygote_back_grad, fin_grad[1], rtol = 1e-6)
            break
        end
    end
    
    # @test isapprox(back_grad, fin_grad[1], rtol = 1e-6)

    write_to_dynare_file(Backus_Kehoe_Kydland_1992)
    translate_dynare_file("Backus_Kehoe_Kydland_1992.mod")
    include("Backus_Kehoe_Kydland_1992.jl")
    get_solution(Backus_Kehoe_Kydland_1992)
    Backus_Kehoe_Kydland_1992 = nothing


    include("../models/NAWM_EAUS_2008.jl")
    SSvals = get_SS(NAWM_EAUS_2008)

    @test isapprox(SSvals([:EAUS_RER,:EA_Y,:EA_K,:EA_C,:US_Y,:US_K],[:Steady_state]),[0.937577, 3.62701, 33.4238, 2.18955, 3.92449, 33.6712],rtol = 1e-5)

    var_dec = get_var_decomp(NAWM_EAUS_2008)

    @test isapprox(var_dec(:EAUS_RER,[:EA_EPSR,:EA_EPSRP,:US_EPSTAUN]) * 100, [22.15, 54.99, 0.03],rtol = 1e-3)
    @test isapprox(var_dec(:EA_Y,[:EA_EPSR,:EA_EPSZ,:US_EPSZ]) * 100, [50.02, 13.54, 4.35],rtol = 1e-3)
    @test isapprox(var_dec(:US_K,[:EA_EPSRP,:US_EPSR,:US_EPSZ]) * 100, [17.48, 26.83, 27.76],rtol = 1e-3)

    model = NAWM_EAUS_2008

    observables = [:EA_R, :US_R, :EA_PI, :US_PI, :EA_YGAP, :US_YGAP]

    Random.seed!(1)
    simulated_data = simulate(model)

    get_loglikelihood(model, simulated_data(observables, :, :simulate), model.parameter_values, verbose = true)

    back_grad = DifferentiationInterface.gradient(x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), vcat(x,model.parameter_values[11:end]), verbose = true), functionality_test_ad(config = nothing), model.parameter_values[1:10])
    zygote_back_grad = Zygote.gradient(x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), vcat(x,model.parameter_values[11:end]), verbose = true), model.parameter_values[1:10])[1]

    # fin_grad = FiniteDifferences.grad(FiniteDifferences.central_fdm(4,1, max_range = 1e-3),x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), vcat(x,model.parameter_values[11:end]), verbose = true), model.parameter_values[1:10])

    for i in 1:100        
        local fin_grad = FiniteDifferences.grad(FiniteDifferences.central_fdm(4,1, max_range = 1e-3),x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), vcat(x,model.parameter_values[11:end])), model.parameter_values[1:10])
        if isfinite(ℒ.norm(fin_grad))
            println("Finite differences worked after $i iterations")
            @test isapprox(back_grad, fin_grad[1], rtol = 1e-2)
            @test isapprox(zygote_back_grad, fin_grad[1], rtol = 1e-2)
            break
        end
    end
    
    # @test isapprox(back_grad, fin_grad[1], rtol = 1e-2)

    write_to_dynare_file(NAWM_EAUS_2008)
    translate_dynare_file("NAWM_EAUS_2008.mod")
    include("NAWM_EAUS_2008.jl")
    get_solution(NAWM_EAUS_2008)
    NAWM_EAUS_2008 = nothing




    include("../models/Baxter_King_1993.jl")
    moments = get_moments(Baxter_King_1993, derivatives = false)
    
    @test isapprox(moments[:non_stochastic_steady_state][end-1:end],[0.334599,5.29504],rtol = 1e-3)
    
    corrr = get_correlation(Baxter_King_1993)
    
    @test isapprox(corrr(:k,:l),0.8553,rtol = 1e-3)
    @test isapprox(corrr(:r,:w),-0.9898,rtol = 1e-3)
    
    model = Baxter_King_1993

    observables = [:k]

    Random.seed!(1)
    simulated_data = simulate(model)

    get_loglikelihood(model, simulated_data(observables, :, :simulate), model.parameter_values, verbose = true)

    back_grad = DifferentiationInterface.gradient(x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), functionality_test_ad(config = nothing), model.parameter_values)
    zygote_back_grad = Zygote.gradient(x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), model.parameter_values)[1]

    # fin_grad = FiniteDifferences.grad(FiniteDifferences.central_fdm(4,1),x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), model.parameter_values)

    for i in 1:100        
        local fin_grad = FiniteDifferences.grad(FiniteDifferences.central_fdm(4,1),x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x), model.parameter_values)
        if isfinite(ℒ.norm(fin_grad))
            println("Finite differences worked after $i iterations")
            @test isapprox(back_grad, fin_grad[1], rtol = 1e-6)
            @test isapprox(zygote_back_grad, fin_grad[1], rtol = 1e-6)
            break
        end
    end

    # @test isapprox(back_grad, fin_grad[1], rtol = 1e-6)

    write_to_dynare_file(Baxter_King_1993)
    translate_dynare_file("Baxter_King_1993.mod")
    include("Baxter_King_1993.jl")
    get_solution(Baxter_King_1993)
    Baxter_King_1993 = nothing
    

    include("../models/Ireland_2004.jl")
    moments = get_moments(Ireland_2004, derivatives = false)

    @test isapprox(moments[:standard_deviation],[0.0709,0.0015,0.0077,0.0153,0.0075,0.0163,0.0062],atol = 1e-4)

    var_dec = get_variance_decomposition(Ireland_2004)

    @test isapprox(var_dec(:π̂,:) * 100, [4.51, 0.91, 87.44, 7.14],rtol = 1e-4)

    model = Ireland_2004

    observables = [:ŷ, :π̂]

    Random.seed!(1)
    simulated_data = simulate(model)

    get_loglikelihood(model, simulated_data(observables, :, :simulate), model.parameter_values, verbose = true)

    back_grad = DifferentiationInterface.gradient(x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), functionality_test_ad(config = nothing), model.parameter_values)
    zygote_back_grad = Zygote.gradient(x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), model.parameter_values)[1]

    # fin_grad = FiniteDifferences.grad(FiniteDifferences.central_fdm(4,1),x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), model.parameter_values)

    for i in 1:100        
        local fin_grad = FiniteDifferences.grad(FiniteDifferences.central_fdm(4,1),x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x), model.parameter_values)
        if isfinite(ℒ.norm(fin_grad))
            println("Finite differences worked after $i iterations")
            @test isapprox(back_grad, fin_grad[1], rtol = 1e-6)
            @test isapprox(zygote_back_grad, fin_grad[1], rtol = 1e-6)
            break
        end
    end

    # @test isapprox(back_grad, fin_grad[1], rtol = 1e-6)

    write_to_dynare_file(Ireland_2004)
    translate_dynare_file("Ireland_2004.mod")
    include("Ireland_2004.jl")
    get_solution(Ireland_2004)
    Ireland_2004 = nothing




    include("../models/QUEST3_2009.jl")
    moments = get_moments(QUEST3_2009, derivatives = false)

    @test isapprox(moments[:non_stochastic_steady_state]([:E_BGYN,:E_LUCYN,:E_LIGSN,:E_VL,:E_LCY],:),[2.4,4.99556,-3.68888,19.0693,-0.538115],rtol = 1e-5)

    var_dec = get_var_decomp(QUEST3_2009)

    @test isapprox(var_dec(:E_BGYN,:) * 100, [3.00, 0.23, 0.54, 0.01, 0.08, 0.38, 0.14, 0.10, 83.60, 3.28, 1.11, 3.36, 0.01, 1.56, 0.17, 0.17, 0.00, 2.24, 0.01], rtol = 1e-3)

    model = QUEST3_2009

    observables = [:outputgap, :inflation, :interest]

    Random.seed!(1)
    simulated_data = simulate(model)

    get_loglikelihood(model, simulated_data(observables, :, :simulate), model.parameter_values, verbose = true)

    back_grad = DifferentiationInterface.gradient(x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), functionality_test_ad(config = nothing), model.parameter_values)
    zygote_back_grad = Zygote.gradient(x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), model.parameter_values)[1]
    
    # fin_grad = FiniteDifferences.grad(FiniteDifferences.central_fdm(3,1, max_range = 1e-5), x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = false), model.parameter_values)
        
    for i in 1:100        
        local fin_grad = FiniteDifferences.grad(FiniteDifferences.central_fdm(4,1, max_range = 1e-5), x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x), model.parameter_values)
        if isfinite(ℒ.norm(fin_grad))
            println("Finite differences worked after $i iterations")
            @test isapprox(back_grad, fin_grad[1], rtol = 1e-4)
            @test isapprox(zygote_back_grad, fin_grad[1], rtol = 1e-4)
            break
        end
    end

    # @test isapprox(back_grad, fin_grad[1], rtol = 1e-5)

    write_to_dynare_file(QUEST3_2009)
    translate_dynare_file("QUEST3_2009.mod") # fix BGADJ1 = 0.001BGADJ2;
    include("QUEST3_2009.jl")
    get_solution(QUEST3_2009)
    QUEST3_2009 = nothing




    include("../models/GNSS_2010.jl")
    moments = get_moments(GNSS_2010, derivatives = false)

    @test isapprox(moments[:non_stochastic_steady_state]([:x,:C,:Y,:D,:BE,:BH,:B],:),exp.([0.182322,0.1305,0.273583,1.04257,0.674026,0.144027,1.13688]),rtol = 1e-5)

    var_dec = get_var_decomp(GNSS_2010)

    @test isapprox(var_dec(:B,:) * 100, [42.97, 19.31, 11.70,  0.36,  4.45,  1.41,  0.70,  0.00,  0.61,  12.54, 2.85, 2.72,  0.38],rtol = 1e-3)

    model = GNSS_2010

    observables = [:C,:Y,:D,:BE]

    Random.seed!(1)
    simulated_data = simulate(model)

    get_loglikelihood(model, simulated_data(observables, :, :simulate), model.parameter_values, verbose = true)

    back_grad = DifferentiationInterface.gradient(x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), functionality_test_ad(config = nothing), model.parameter_values)
    zygote_back_grad = Zygote.gradient(x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), model.parameter_values)[1]

    # fin_grad = FiniteDifferences.grad(FiniteDifferences.central_fdm(4,1, max_range = 1e-4),x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), model.parameter_values)

    for i in 1:100        
        local fin_grad = FiniteDifferences.grad(FiniteDifferences.forward_fdm(4,1, max_range = 1e-4),x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x), model.parameter_values)
        if isfinite(ℒ.norm(fin_grad))
            println("Finite differences worked after $i iterations")
            @test isapprox(back_grad, fin_grad[1], rtol = 1e-4)
            @test isapprox(zygote_back_grad, fin_grad[1], rtol = 1e-4)
            break
        end
    end

    # @test isapprox(back_grad, fin_grad[1], rtol = 1e-5)

    write_to_dynare_file(GNSS_2010)
    translate_dynare_file("GNSS_2010.mod")
    include("GNSS_2010.jl")
    get_solution(GNSS_2010)
    GNSS_2010 = nothing


    include("../models/Gali_Monacelli_2005_CITR.jl")
    moments = get_moments(Gali_Monacelli_2005_CITR, derivatives = false)
    
    @test isapprox(moments[:standard_deviation]([:a,:r,:s,:pi],:),[2.2942, 0.4943, 2.7590, 0.3295],atol = 1e-4)
    
    var_dec = get_var_decomp(Gali_Monacelli_2005_CITR)
    
    @test isapprox(var_dec(:pih,:) * 100, [62.06, 37.94],rtol = 1e-3)
    @test isapprox(var_dec(:x,:) * 100, [56.22, 43.78],rtol = 1e-3)
    
    model = Gali_Monacelli_2005_CITR

    observables = [:pi]

    Random.seed!(1)
    simulated_data = simulate(model)

    get_loglikelihood(model, simulated_data(observables, :, :simulate), model.parameter_values, verbose = true)

    back_grad = DifferentiationInterface.gradient(x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), functionality_test_ad(config = nothing), model.parameter_values)
    zygote_back_grad = Zygote.gradient(x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), model.parameter_values)[1]

    # fin_grad = FiniteDifferences.grad(FiniteDifferences.central_fdm(4,1),x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), model.parameter_values)

    for i in 1:100        
        local fin_grad = FiniteDifferences.grad(FiniteDifferences.central_fdm(4,1),x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x), model.parameter_values)
        if isfinite(ℒ.norm(fin_grad))
            println("Finite differences worked after $i iterations")
            @test isapprox(back_grad, fin_grad[1], rtol = 1e-6)
            @test isapprox(zygote_back_grad, fin_grad[1], rtol = 1e-6)
            break
        end
    end

    # @test isapprox(back_grad, fin_grad[1], rtol = 1e-6)

    write_to_dynare_file(Gali_Monacelli_2005_CITR)
    translate_dynare_file("Gali_Monacelli_2005_CITR.mod")
    # include("Gali_Monacelli_2005_CITR.jl") # cannot do this because the model contains Gamma
    # get_solution(Gali_Monacelli_2005_CITR)
    Gali_Monacelli_2005_CITR = nothing
    
    
    include("../models/Ascari_Sbordone_2014.jl")
    moments = get_moments(Ascari_Sbordone_2014, derivatives = false)
    
    @test isapprox(log.(moments[:non_stochastic_steady_state]([:i,:y,:psi,:phi],:)),[-4.59512, -1.09861, 1.25138, 1.35674],rtol = 1e-4)
    
    var_dec = get_var_decomp(Ascari_Sbordone_2014)
    
    @test isapprox(var_dec(:w,:) * 100, [2.02, 95.18, 2.80],rtol = 1e-3)
    @test isapprox(var_dec(:y,:) * 100, [0.47, 99.41, 0.12],rtol = 1e-3)
    
    model = Ascari_Sbordone_2014

    observables = [:y,:psi]

    Random.seed!(1)
    simulated_data = simulate(model)

    get_loglikelihood(model, simulated_data(observables, :, :simulate), model.parameter_values, verbose = true)
    
    # SS(model, parameters = [:alpha => 0.1, :trend_inflation => 1.5, :var_rho => 0.01]) # avoid the NaN error for finitediff in tests

    back_grad = DifferentiationInterface.gradient(x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), functionality_test_ad(config = nothing), model.parameter_values)
    zygote_back_grad = Zygote.gradient(x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), model.parameter_values)[1]
    
    # use forward_cdm so that parameter values stay positive. they would return NaN otherwise
    # fin_grad = FiniteDifferences.grad(FiniteDifferences.central_fdm(4,1, max_range = 1e-4),x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x), model.parameter_values)
    
    # if !isfinite(ℒ.norm(fin_grad))
        for i in 1:100        
            local fin_grad = FiniteDifferences.grad(FiniteDifferences.forward_fdm(4,1, max_range = 1e-4),x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x), model.parameter_values)
            if isfinite(ℒ.norm(fin_grad))
                println("Finite differences worked after $i iterations")
                @test isapprox(back_grad, fin_grad[1], rtol = 1e-4)
                @test isapprox(zygote_back_grad, fin_grad[1], rtol = 1e-4)
                break
            end
        end
    # end

    # @test isapprox(back_grad, fin_grad[1], rtol = 1e-4)

    write_to_dynare_file(Ascari_Sbordone_2014)
    translate_dynare_file("Ascari_Sbordone_2014.mod")
    include("Ascari_Sbordone_2014.jl")
    get_solution(Ascari_Sbordone_2014)
    Ascari_Sbordone_2014 = nothing
        
# end

include("../models/SGU_2003_debt_premium.jl")
moments = get_moments(SGU_2003_debt_premium, derivatives = false)

@test isapprox(moments[:non_stochastic_steady_state][4:8],[0.7442,exp(0.00739062),exp(-1.07949),exp(1.22309),exp(-3.21888)],rtol = 1e-5)

corrr = get_correlation(SGU_2003_debt_premium)

@test isapprox(corrr(:i,:r),0.0114,rtol = 1e-3)
@test isapprox(corrr(:i,:k),0.4645,rtol = 1e-3)

# if test_higher_order
    mean_2nd = get_mean(SGU_2003_debt_premium, algorithm = :pruned_second_order, derivatives = false)
    autocorr_3rd = get_autocorrelation(SGU_2003_debt_premium, algorithm = :pruned_third_order)

    @test isapprox(mean_2nd(:r),exp(-3.2194),rtol = 1e-3)
    @test isapprox(autocorr_3rd(:c,5),0.4784,rtol = 1e-3)
# end

model = SGU_2003_debt_premium

observables = [:r]

Random.seed!(1)
simulated_data = simulate(model)

get_loglikelihood(model, simulated_data(observables, :, :simulate), model.parameter_values, verbose = true)

back_grad = DifferentiationInterface.gradient(x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), functionality_test_ad(config = nothing), model.parameter_values)
zygote_back_grad = Zygote.gradient(x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), model.parameter_values)[1]

# fin_grad = FiniteDifferences.grad(FiniteDifferences.central_fdm(4,1, max_range = 1e-4),x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), model.parameter_values)

for i in 1:100        
    local fin_grad = FiniteDifferences.grad(FiniteDifferences.central_fdm(4,1, max_range = 1e-4),x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x), model.parameter_values)
    if isfinite(ℒ.norm(fin_grad))
        println("Finite differences worked after $i iterations")
        @test isapprox(back_grad, fin_grad[1], rtol = 1e-6)
        @test isapprox(zygote_back_grad, fin_grad[1], rtol = 1e-6)
        break
    end
end

# @test isapprox(back_grad, fin_grad[1], rtol = 1e-6)

write_to_dynare_file(SGU_2003_debt_premium)
translate_dynare_file("SGU_2003_debt_premium.mod")
include("SGU_2003_debt_premium.jl")
get_solution(SGU_2003_debt_premium)
SGU_2003_debt_premium = nothing



include("../models/JQ_2012_RBC.jl")
moments = get_moments(JQ_2012_RBC, derivatives = false)

@test isapprox(moments[:non_stochastic_steady_state][1:6],[1.01158,3.63583,0.811166,0.114801,0.251989,10.0795],rtol = 1e-5)

var_dec = get_variance_decomposition(JQ_2012_RBC)

@test isapprox(var_dec(:R,:) * 100, [67.43,32.57],rtol = 1e-4)
@test isapprox(var_dec(:k,:) * 100, [17.02,82.98],rtol = 1e-4)
@test isapprox(var_dec(:c,:) * 100, [13.12,86.88],rtol = 1e-4)

# if test_higher_order
    mean_2nd = get_mean(JQ_2012_RBC, algorithm = :pruned_second_order, derivatives = false)
    autocorr_3rd = get_autocorrelation(JQ_2012_RBC, algorithm = :pruned_third_order)

    @test isapprox(mean_2nd(:k),10.0762,rtol = 1e-3)
    @test isapprox(autocorr_3rd(:r,5),0.2927,rtol = 1e-3)
# end

model = JQ_2012_RBC

observables = [:R,:k]

Random.seed!(1)
simulated_data = simulate(model)

get_loglikelihood(model, simulated_data(observables, :, :simulate), model.parameter_values, verbose = true)

back_grad = DifferentiationInterface.gradient(x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), functionality_test_ad(config = nothing), model.parameter_values)
zygote_back_grad = Zygote.gradient(x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), model.parameter_values)[1]

# fin_grad = FiniteDifferences.grad(FiniteDifferences.central_fdm(4,1),x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), model.parameter_values)

for i in 1:100        
    local fin_grad = FiniteDifferences.grad(FiniteDifferences.central_fdm(4,1),x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x), model.parameter_values)
    if isfinite(ℒ.norm(fin_grad))
        println("Finite differences worked after $i iterations")
        @test isapprox(back_grad, fin_grad[1], rtol = 1e-6)
        @test isapprox(zygote_back_grad, fin_grad[1], rtol = 1e-6)
        break
    end
end

# @test isapprox(back_grad, fin_grad[1], rtol = 1e-6)

write_to_dynare_file(JQ_2012_RBC)
translate_dynare_file("JQ_2012_RBC.mod")
include("JQ_2012_RBC.jl")
get_solution(JQ_2012_RBC)
JQ_2012_RBC = nothing






include("../models/Gali_2015_chapter_3_nonlinear.jl")
moments = get_moments(Gali_2015_chapter_3_nonlinear, derivatives = false)

@test isapprox(moments[:non_stochastic_steady_state]([:C,:N,:M_real,:Y],:),[0.95058, 0.934655, 0.915236, 0.95058],rtol = 1e-5)

var_dec = get_var_decomp(Gali_2015_chapter_3_nonlinear)

@test isapprox(var_dec(:C,:) * 100, [27.53, 0.72,  71.76],rtol = 1e-3)
@test isapprox(var_dec(:R,:) * 100, [15.37, 0.23, 84.40],rtol = 1e-3)
@test isapprox(var_dec(:Y,:) * 100, [27.53, 0.72, 71.76],rtol = 1e-3)

# if test_higher_order
    mean_2nd = get_mean(Gali_2015_chapter_3_nonlinear, algorithm = :pruned_second_order, derivatives = false)

    @test isapprox(mean_2nd(:C),0.9156,rtol = 1e-3)
# end

model = Gali_2015_chapter_3_nonlinear

observables = [:N,:Y]

Random.seed!(1)
simulated_data = simulate(model)

get_loglikelihood(model, simulated_data(observables, :, :simulate), model.parameter_values)

back_grad = DifferentiationInterface.gradient(x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), functionality_test_ad(config = nothing), model.parameter_values)
zygote_back_grad = Zygote.gradient(x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), model.parameter_values)[1]

# fin_grad = FiniteDifferences.grad(FiniteDifferences.central_fdm(4,1),x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), model.parameter_values)

for i in 1:100        
    local fin_grad = FiniteDifferences.grad(FiniteDifferences.central_fdm(4,1),x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x), model.parameter_values)
    if isfinite(ℒ.norm(fin_grad))
        println("Finite differences worked after $i iterations")
        @test isapprox(back_grad, fin_grad[1], rtol = 1e-6)
        @test isapprox(zygote_back_grad, fin_grad[1], rtol = 1e-6)
        break
    end
end

# @test isapprox(back_grad, fin_grad[1], rtol = 1e-6)

write_to_dynare_file(Gali_2015_chapter_3_nonlinear)
translate_dynare_file("Gali_2015_chapter_3_nonlinear.mod")
include("Gali_2015_chapter_3_nonlinear.jl")
get_solution(Gali_2015_chapter_3_nonlinear)
Gali_2015_chapter_3_nonlinear = nothing




include("../models/Ghironi_Melitz_2005.jl")
moments = get_moments(Ghironi_Melitz_2005, derivatives = false)

@test isapprox(moments[:non_stochastic_steady_state]([:Nd,:Nd̄,:Ne,:Nē,:Nx,:Nx̄],:),[7.50695, 7.50695,0.192486, 0.192486, 1.57988, 1.57988],rtol = 1e-5)

var_dec = get_var_decomp(Ghironi_Melitz_2005)

@test isapprox(var_dec(:z̃x,:) * 100, [96.05, 3.95],rtol = 1e-3)
@test isapprox(var_dec(:C,:) * 100, [99.86, 0.14],rtol = 1e-3)
@test isapprox(var_dec(:Nx,:) * 100, [29.27, 70.73],rtol = 1e-3)


# if test_higher_order
    mean_2nd = get_mean(Ghironi_Melitz_2005, algorithm = :pruned_second_order, derivatives = false)
    autocorr_3rd = get_autocorrelation(Ghironi_Melitz_2005, algorithm = :pruned_third_order)

    @test isapprox(mean_2nd(:w),3.1434,rtol = 1e-3)
    @test isapprox(autocorr_3rd(:C,5),0.9178,rtol = 1e-3)
# end

model = Ghironi_Melitz_2005

observables = [:C,:Nx]

Random.seed!(1)
simulated_data = simulate(model)

get_loglikelihood(model, simulated_data(observables, :, :simulate), model.parameter_values, verbose = true)

back_grad = DifferentiationInterface.gradient(x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), functionality_test_ad(config = nothing), model.parameter_values)
zygote_back_grad = Zygote.gradient(x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), model.parameter_values)[1]

# fin_grad = FiniteDifferences.grad(FiniteDifferences.central_fdm(4,1),x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), model.parameter_values)

for i in 1:100        
    local fin_grad = FiniteDifferences.grad(FiniteDifferences.central_fdm(4,1),x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x), model.parameter_values)
    if isfinite(ℒ.norm(fin_grad))
        println("Finite differences worked after $i iterations")
        @test isapprox(back_grad, fin_grad[1], rtol = 1e-6)
        @test isapprox(zygote_back_grad, fin_grad[1], rtol = 1e-6)
        break
    end
end

# @test isapprox(back_grad, fin_grad[1], rtol = 1e-6)

write_to_dynare_file(Ghironi_Melitz_2005)
translate_dynare_file("Ghironi_Melitz_2005.mod")
include("Ghironi_Melitz_2005.jl")
get_solution(Ghironi_Melitz_2005)
Ghironi_Melitz_2005 = nothing




include("../models/Caldara_et_al_2012.jl")
moments = get_moments(Caldara_et_al_2012, derivatives = false)

@test isapprox(moments[:non_stochastic_steady_state]([:Rᵏ,:V,:c,:i],:),[0.00908174, 0.687139, 0.724731, 0.18689],rtol = 1e-5)

@test isapprox(moments[:standard_deviation]([:Rᵏ,:V,:c,:i],:),[0.0022, 0.0061, 0.0566, 0.0528],atol = 1e-4)

# if test_higher_order
    autocorr_3rd = get_autocorrelation(Caldara_et_al_2012, algorithm = :pruned_third_order)

    @test isapprox(autocorr_3rd(:c,5),0.9424,rtol = 1e-3)
# end

model = Caldara_et_al_2012

observables = [:c]

Random.seed!(1)
simulated_data = simulate(model)

get_loglikelihood(model, simulated_data(observables, :, :simulate), model.parameter_values)

back_grad = DifferentiationInterface.gradient(x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), functionality_test_ad(config = nothing), model.parameter_values)
zygote_back_grad = Zygote.gradient(x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), model.parameter_values)[1]

# fin_grad = FiniteDifferences.grad(FiniteDifferences.central_fdm(4,1, max_range = 1e-4),x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), model.parameter_values)

for i in 1:100        
    local fin_grad = FiniteDifferences.grad(FiniteDifferences.central_fdm(4,1, max_range = 1e-4),x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x), model.parameter_values)
    if isfinite(ℒ.norm(fin_grad))
        println("Finite differences worked after $i iterations")
        @test isapprox(back_grad, fin_grad[1], rtol = 1e-3)
        @test isapprox(zygote_back_grad, fin_grad[1], rtol = 1e-3)
        break
    end
end

# @test isapprox(back_grad, fin_grad[1], rtol = 1e-3)

write_to_dynare_file(Caldara_et_al_2012)
translate_dynare_file("Caldara_et_al_2012.mod")
include("Caldara_et_al_2012.jl")
get_solution(Caldara_et_al_2012)
Caldara_et_al_2012 = nothing





include("../models/Aguiar_Gopinath_2007.jl")
moments = get_moments(Aguiar_Gopinath_2007, derivatives = false)

@test isapprox(moments[:non_stochastic_steady_state]([:b,:c,:u,:ul],:),[0.0645177, 0.496156, -1.66644, -1.597],rtol = 1e-5)

var_dec = get_var_decomp(Aguiar_Gopinath_2007)

@test isapprox(var_dec(:c,:) * 100, [0.02, 99.98],rtol = 1e-3)
@test isapprox(var_dec(:i_y,:) * 100, [0.31, 99.69],rtol = 1e-3)

# if test_higher_order
    mean_2nd = get_mean(Aguiar_Gopinath_2007, algorithm = :pruned_second_order, derivatives = false)
    autocorr_3rd = get_autocorrelation(Aguiar_Gopinath_2007, algorithm = :pruned_third_order)
    
    @test isapprox(mean_2nd(:k),2.5946,rtol = 1e-3)
    @test isapprox(autocorr_3rd(:c,5),0.9299,rtol = 1e-3)
# end

model = Aguiar_Gopinath_2007

observables = [:c,:u]

Random.seed!(1)
simulated_data = simulate(model)

get_loglikelihood(model, simulated_data(observables, :, :simulate), verbose = true, model.parameter_values)

back_grad = DifferentiationInterface.gradient(x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), functionality_test_ad(config = nothing), model.parameter_values)
zygote_back_grad = Zygote.gradient(x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), model.parameter_values)[1]

# fin_grad = FiniteDifferences.grad(FiniteDifferences.central_fdm(4,1, max_range = 1e-4),x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x, verbose = true), model.parameter_values)

for i in 1:100        
    local fin_grad = FiniteDifferences.grad(FiniteDifferences.central_fdm(4,1, max_range = 1e-4),x-> get_loglikelihood(model, simulated_data(observables, :, :simulate), x), model.parameter_values)
    if isfinite(ℒ.norm(fin_grad))
        println("Finite differences worked after $i iterations")
        @test isapprox(back_grad, fin_grad[1], rtol = 1e-6)
        @test isapprox(zygote_back_grad, fin_grad[1], rtol = 1e-6)
        break
    end
end

# @test isapprox(back_grad, fin_grad[1], rtol = 1e-6)

write_to_dynare_file(Aguiar_Gopinath_2007)
translate_dynare_file("Aguiar_Gopinath_2007.mod")
include("Aguiar_Gopinath_2007.jl")
get_solution(Aguiar_Gopinath_2007)
Aguiar_Gopinath_2007 = nothing


include("../models/FRBUS.jl")
SSvals = get_SS(FRBUS, derivatives = false)

# FRBUS is linearized around zero: all steady-state values should be zero
@test all(SSvals .== 0)

# Test first-order solution shape and coefficients
sol = get_solution(FRBUS, algorithm = :first_order)

@test size(sol) == (433, 428)
@test :Steady_state in axiskeys(sol, 1)
@test :rff₍₋₁₎ in axiskeys(sol, 1)
@test :fiscal_aerr₍ₓ₎ in axiskeys(sol, 1)
@test :rff in axiskeys(sol, 2)
@test :eco_l in axiskeys(sol, 2)

@test isapprox(sol(:rff₍₋₁₎, :rff), 0.84575710864915, rtol = 1e-5)
@test isapprox(sol(:eco_l₍₋₁₎, :eco_l), 1.1848016760901816, rtol = 1e-5)
@test isapprox(sol(:ebfi_l₍₋₁₎, :ebfi_l), 1.27660626172, rtol = 1e-5)
@test isapprox(sol(:ex_l₍₋₁₎, :ex_l), 0.892272127137, rtol = 1e-5)

# Test impulse responses to fiscal shock (impact and propagation)
irf_result = get_irf(FRBUS, algorithm = :first_order, shocks = [:fiscal_aerr], periods = 5)

@test isapprox(irf_result(:rff, 1, :fiscal_aerr), 0.0144267064, rtol = 1e-4)
@test isapprox(irf_result(:xgap2, 1, :fiscal_aerr), 0.0961780423, rtol = 1e-4)
@test isapprox(irf_result(:eco_l, 1, :fiscal_aerr), 0.0010262957, rtol = 1e-4)
@test isapprox(irf_result(:debt_to_gdp, 1, :fiscal_aerr), 0.0065268971, rtol = 1e-4)

@test isapprox(irf_result(:rff, 5, :fiscal_aerr), 0.1445122073, rtol = 1e-4)
@test isapprox(irf_result(:xgap2, 5, :fiscal_aerr), 0.3546553714, rtol = 1e-4)
@test isapprox(irf_result(:debt_to_gdp, 5, :fiscal_aerr), 0.0685009926, rtol = 1e-4)

# Variance decomposition and loglikelihood tests are skipped for FRBUS:
# the Lyapunov equation does not converge (covariance matrix not found),
# so get_var_decomp, get_moments with standard deviations, and
# get_loglikelihood are not applicable for this model.

write_to_dynare_file(FRBUS)
translate_dynare_file("FRBUS.mod")
FRBUS = nothing


# Published models taken over from the Rust implementation (thorek1/MacroModelling).
# Steady states of the large models come from Dynare; the other reference values come from the Rust implementation.
include("../models/EACZ_GEM03.jl")
SSvals = get_SS(EACZ_GEM03, derivatives = false)

@test isapprox(SSvals([:GDPF, :GDPH, :RNOMF]), [2.41500497257461, 2.90512477822209, 1.03752229232945], rtol = 1e-6)

irf_result = get_irf(EACZ_GEM03, shocks = :fiscal_, periods = 1)

@test isapprox(irf_result([:output, :inflation, :interest], 1, :fiscal_), [0.0006768368644931128, 7.75339450157031e-6, 3.181753912121981e-5], rtol = 1e-6)

EACZ_GEM03 = nothing


include("../models/NK_GK13.jl")
SSvals = get_SS(NK_GK13, derivatives = false)

@test isapprox(SSvals([:K, :N, :R, :Q]), zeros(4), atol = 1e-8)

irf_result = get_irf(NK_GK13, shocks = :e_a, periods = 1)

@test isapprox(irf_result([:outputgap, :inflation, :N], 1, :e_a), [0.0015613789467936183, 0.0002284725044555483, -0.08013559403583442], rtol = 1e-6)

NK_GK13 = nothing


include("../models/US_CMR14.jl")
SSvals = get_SS(US_CMR14, derivatives = false)

@test isapprox(SSvals([:c, :i, :kbar, :omegabar]), [1.5707474282476959, 0.7983228196193779, 24.12710048890509, 0.5009705666631029], rtol = 1e-6)

irf_result = get_irf(US_CMR14, shocks = :e_zetac, periods = 1)

@test isapprox(irf_result([:ly, :inflation, :Re], 1, :e_zetac), [0.1752946310101191, 0.059499625158982924, 0.0002515158568409948], rtol = 1e-6)

US_CMR14 = nothing


include("../models/G2_SIGMA08.jl")
SSvals = get_SS(G2_SIGMA08, derivatives = false)

@test isapprox(collect(SSvals), zeros(length(SSvals)), atol = 1e-8)

irf_result = get_irf(G2_SIGMA08, shocks = :interest_, periods = 1)

@test isapprox(irf_result([:output, :inflation, :interest], 1, :interest_), [-0.03285422432604343, -0.004341661074835394, 0.3102247307164289], rtol = 1e-6)

G2_SIGMA08 = nothing


include("../models/King_Plosser_Rebelo_1988.jl")
SSvals = get_SS(King_Plosser_Rebelo_1988, derivatives = false)

@test isapprox(SSvals([:c, :k, :N, :R]), [0.34194354166421415, 1.1395298359348376, 0.3257680680277998, 1.0262626262626546], rtol = 1e-8)

irf_result = get_irf(King_Plosser_Rebelo_1988, periods = 1)

@test isapprox(irf_result([:c, :k, :N], 1, :ϵᶻ), [0.0023208007294705656, 0.0037552582275564577, 0.0013364473156610146], rtol = 1e-8)

King_Plosser_Rebelo_1988 = nothing


include("../models/Ramsey_Cass_Koopmans_1965.jl")
SSvals = get_SS(Ramsey_Cass_Koopmans_1965, derivatives = false)

@test isapprox(SSvals([:c, :k, :R]), [0.9919686671193568, 2.617139511538759, 1.0562023360918393], rtol = 1e-8)

irf_result = get_irf(Ramsey_Cass_Koopmans_1965, periods = 1)

@test isapprox(irf_result([:c, :k, :R], 1, :ϵᶻ), [0.006585504309247654, 0.006641807720151508, 0.001562023360918397], rtol = 1e-8)

Ramsey_Cass_Koopmans_1965 = nothing


include("../models/Solow_Swan_1956.jl")
SSvals = get_SS(Solow_Swan_1956, derivatives = false)

@test isapprox(SSvals([:c, :k, :k_y]), [0.9615765176753588, 1.9021047014384598, 1.5824884792626652], rtol = 1e-8)

irf_result = get_irf(Solow_Swan_1956, periods = 1)

@test isapprox(irf_result([:c, :k, :k_y], 1, :ϵᶻ), [0.009615765176753588, 0.0024039412941883973, -0.013824884792626653], rtol = 1e-8)

Solow_Swan_1956 = nothing


include("../models/G7_TAY93.jl")
SSvals = get_SS(G7_TAY93, derivatives = false)

@test isapprox(SSvals([:output, :inflation, :interest]), zeros(3), atol = 1e-8)

irf_result = get_irf(G7_TAY93, periods = 1)

@test isapprox(irf_result([:output, :inflation, :interest], 1, :interest_), [-0.0016219309825356003, -5.419161253941079e-5, 0.009809195214774748], rtol = 1e-6)
@test isapprox(irf_result([:output, :inflation, :interest], 1, :fiscal_), [0.013138078689843886, 0.00040163274566545144, 0.001520963857387546], rtol = 1e-6)

G7_TAY93 = nothing


include("../models/Fernandez_Villaverde_Rubio_Ramirez_2006.jl")
SSvals = get_SS(Fernandez_Villaverde_Rubio_Ramirez_2006, derivatives = false)

@test isapprox(SSvals([:output_d, :inflation, :wage]), [0.9286154861635365, 1.0, 1.78294173343399], rtol = 1e-7)

irf_result = get_irf(Fernandez_Villaverde_Rubio_Ramirez_2006, periods = 1)

@test isapprox(irf_result([:output_d, :inflation, :wage], 1, :eps_A), [-0.005663901502339669, -0.0010517330912729892, -0.015183265922286799], rtol = 1e-7)
@test isapprox(irf_result([:output_d, :inflation, :wage], 1, :eps_m), [-0.0041607208267975026, -0.00043400127727019817, -0.0004413648695253259], rtol = 1e-7)

Fernandez_Villaverde_Rubio_Ramirez_2006 = nothing


include("../models/Ireland_2004_nonlinear.jl")
SSvals = get_SS(Ireland_2004_nonlinear, derivatives = false)

@test isapprox(SSvals([:Y, :Π, :R]), [0.9894630245500081, 1.0, 1.0101010101010102], rtol = 1e-7)

irf_result = get_irf(Ireland_2004_nonlinear, periods = 1)

@test isapprox(irf_result([:Y, :Π, :R], 1, :ϵᶻ), [-0.004252591815690934, -0.0012458555703514463, 0.0006362861329344354], rtol = 1e-7)
@test isapprox(irf_result([:Y, :Π, :R], 1, :ϵʳ), [-0.00337852033932999, -0.0009897842461082877, 0.0005055048156328512], rtol = 1e-7)

Ireland_2004_nonlinear = nothing


include("../models/Gali_Monacelli_2005_CITR_nonlinear.jl")
SSvals = get_SS(Gali_Monacelli_2005_CITR_nonlinear, derivatives = false)

@test isapprox(SSvals([:Y, :S, :Πᴴ]), [1.0, 1.0, 1.0], rtol = 1e-7)

irf_result = get_irf(Gali_Monacelli_2005_CITR_nonlinear, periods = 1)

@test isapprox(irf_result([:Y, :S, :Πᴴ], 1, :ϵ_a), [0.00449326713382362, 0.00449326713382362, -0.0016364445948918174], rtol = 1e-7)
@test isapprox(irf_result([:Y, :S, :Πᴴ], 1, :ϵ_star), [0.0025915310220261264, -0.005208468977973881, 0.0003976423567689169], rtol = 1e-7)

Gali_Monacelli_2005_CITR_nonlinear = nothing


include("../models/Iacoviello_2005_nonlinear.jl")
SSvals = get_SS(Iacoviello_2005_nonlinear, derivatives = false)

@test isapprox(SSvals([:Y, :q, :c]), [1.0, 1.0, 0.12179477800530424], rtol = 1e-7)

irf_result = get_irf(Iacoviello_2005_nonlinear, periods = 1)

@test isapprox(irf_result([:Y, :q, :c], 1, :eR̂), [-0.011415388300848782, -0.005126987153982082, -0.003959278724897655], rtol = 1e-7)
@test isapprox(irf_result([:Y, :q, :c], 1, :eĵ), [0.00794779289161973, 0.014335917778464722, 0.007729163376048746], rtol = 1e-7)

Iacoviello_2005_nonlinear = nothing


include("../models/GPM6_IMF13.jl")
SSvals = get_SS(GPM6_IMF13, derivatives = false)

@test isapprox(SSvals([:BLT_BAR_US, :G_EU, :PIE_US, :E4_PIE4_EU]), [10.65, 2.2614, 2.5, 1.9], rtol = 1e-6)

irf_result = get_irf(GPM6_IMF13, shocks = :innovation_9, periods = 1)

@test isapprox(irf_result([:output, :inflation, :interest], 1, :innovation_9), [0.02777034320934728, -0.34771518094932136, -0.22677454738267974], rtol = 1e-6)

GPM6_IMF13 = nothing


include("../models/EA_QR14.jl")
SSvals = get_SS(EA_QR14, derivatives = false)

@test isapprox(SSvals([:c, :varrho_s_borr, :XD2_s, :ydf_s]), [0.6477152608538311, 0.2457984693982196, -0.7793837827650393, -2.285678746778875], rtol = 1e-6)

irf_result = get_irf(EA_QR14, shocks = :e_techd_s, periods = 1)

@test isapprox(irf_result([:output, :inflation, :interest], 1, :e_techd_s), [4.2646672495974026e-05, -1.1414929992479584e-05, 2.8650689483139806e-06], rtol = 1e-6)

EA_QR14 = nothing


include("../models/DEREA_GEAR16.jl")
SSvals = get_SS(DEREA_GEAR16, derivatives = false)

@test isapprox(SSvals([:y_a_t, :wr_a_t, :tausc_b_t, :pi_ac_t]), [0.9406201187174589, 0.8927068842371578, 0.2459, 1.00475], rtol = 1e-6)

irf_result = get_irf(DEREA_GEAR16, shocks = :nub_ethetaw, periods = 1)

@test isapprox(irf_result([:output, :inflation, :interest], 1, :nub_ethetaw), [-0.0007261876837260493, 1.725685574781232e-05, -5.8063648898320876e-05], rtol = 1e-6)

DEREA_GEAR16 = nothing


include("../models/ESREA_FIMOD12.jl")
SSvals = get_SS(ESREA_FIMOD12, derivatives = false)

@test isapprox(SSvals([:Ctot, :lambdart, :fCt, :fWprot]), [0.6015215666671571, 3.053969243511614, 0.7173338331800421, 0.6526150984061461], rtol = 1e-6)

irf_result = get_irf(ESREA_FIMOD12, shocks = :fiscal_, periods = 1)

@test isapprox(irf_result([:output, :inflation, :interest], 1, :fiscal_), [0.575759781208423, 0.405912596996253, 0.32258627952424246], rtol = 1e-6)

ESREA_FIMOD12 = nothing


include("../models/EA_PV16.jl")
SSvals = get_SS(EA_PV16, derivatives = false)

@test isapprox(SSvals([:ea_b, :ea_gs, :ea_vl, :r_f]), [2.40776283974303, 0.18, 0.24722342935734593, 9.808040651512203], rtol = 1e-6)

irf_result = get_irf(EA_PV16, shocks = :interest_, periods = 1)

@test isapprox(irf_result([:output, :inflation, :interest], 1, :interest_), [-0.0837766245900763, -0.043074479685729174, 0.9657148664102083], rtol = 1e-6)

EA_PV16 = nothing


include("../models/EA_PV17.jl")
SSvals = get_SS(EA_PV17, derivatives = false)

@test isapprox(SSvals([:ea_b, :ea_f, :ea_vl, :r_ex_l]), [2.4233653151545607, 9.823639494983277, 0.24722789065415218, 0.6564341277559698], rtol = 1e-6)

irf_result = get_irf(EA_PV17, shocks = :interest_, periods = 1)

@test isapprox(irf_result([:output, :inflation, :interest], 1, :interest_), [-0.0839572529107706, -0.043171161996632124, 0.9656384994590401], rtol = 1e-6)

EA_PV17 = nothing


include("../models/CA_ToTEM10.jl")
SSvals = get_SS(CA_ToTEM10, derivatives = false)

@test isapprox(SSvals([:den_w, :lhawc, :llc, :lqinv_r]), [0.8374904265123311, -1.2081242520371605, -1.2081242520371602, 0.1895456698562489], rtol = 1e-6)

irf_result = get_irf(CA_ToTEM10, shocks = :lyrow_shk, periods = 1)

@test isapprox(irf_result([:output, :inflation, :interest], 1, :lyrow_shk), [0.2686812179055267, 0.08184049915057476, 0.07923264730458694], rtol = 1e-6)

CA_ToTEM10 = nothing


include("../models/EA_DKR11.jl")
SSvals = get_SS(EA_DKR11, derivatives = false)

@test isapprox(SSvals([:MC, :ZW1_C, :LEV, :Debtf]), [0.7692307692307692, 0.4889904988606717, 11.11111111111111, 5.573005809977901], rtol = 1e-6)

irf_result = get_irf(EA_DKR11, shocks = :fiscal_, periods = 1)

@test isapprox(irf_result([:output, :inflation, :interest], 1, :fiscal_), [0.7478545748683685, 0.05062928913596828, 0.05666825326431058], rtol = 1e-6)

EA_DKR11 = nothing
