#  Methods 

# Throughout simulations assume that 

using Gurobi
using Empirikos
using JuMP
using Distributions
using MultipleTesting

struct OracleEvalues end 
struct ZTestEvalues end 
struct TTestEvalues end 
struct TTestPvalues end 
struct OneSidedTTestPvalues end
struct UniversalInferenceEvalues end 
struct PluginMixtureEvalues end 
struct FLocalizedMixtureEvalues end 




function (::ZTestEvalues)(Zs, α, effect_size; Ĝ=nothing, 𝒢=nothing,G_oracle=nothing,σs=nothing)
    Zs_normal = NormalSample.(getproperty.(Zs, :Z), σs)
    
    evals = pdf.(Dirac.(effect_size .* σs), Zs_normal) ./ pdf.(Dirac(0), Zs_normal)

    adjusted_evals = adjust(min.(1 ./ evals, 1), BenjaminiHochberg())
    rjs_idx = adjusted_evals .<= α
    (evalues=evals, rjs_idx=rjs_idx)
end 

function (::OracleEvalues)(Zs, α, effect_size; Ĝ=nothing, 𝒢=nothing,G_oracle=nothing,σs=nothing)
    denominator_dbn = product_distribution((λ=Dirac(0.0), σ²=G_oracle))
    numerator_dbn = product_distribution((λ=Dirac(effect_size), σ²=G_oracle))
    mixture_evalue = Empirikos.MixtureEValue(numerator_dbn, denominator_dbn)
    evals = mixture_evalue.(Zs)

    adjusted_evals = adjust(min.(1 ./ evals, 1), BenjaminiHochberg())
    rjs_idx = adjusted_evals .<= α
    (evalues=evals, rjs_idx=rjs_idx)
end 

function (::PluginMixtureEvalues)(Zs, α, effect_size; Ĝ=nothing, 𝒢=nothing,G_oracle=nothing,σs=nothing)
    if isa(effect_size, Number) 
        effect_size = Dirac(effect_size)
    end
    denominator_dbn = product_distribution((λ=Dirac(0.0), σ²=Ĝ))
    numerator_dbn = product_distribution((λ=effect_size, σ²=Ĝ))
    mixture_evalue = Empirikos.MixtureEValue(numerator_dbn, denominator_dbn)
    evals = mixture_evalue.(Zs)

    adjusted_evals = adjust(min.(1 ./ evals, 1), BenjaminiHochberg())
    rjs_idx = adjusted_evals .<= α
    (evalues=evals, rjs_idx=rjs_idx)
end 

function (::TTestEvalues)(Zs, α, effect_size; Ĝ=nothing, 𝒢=nothing, G_oracle=nothing, σs=nothing)
    if isa(effect_size, Number) 
        effect_size = Dirac(effect_size)
    end
    Ts = Empirikos.NoncentralTSample.(Zs)

    mixture_evalue_T = Empirikos.MixtureEValue(effect_size, Dirac(0.0))
    evals = mixture_evalue_T.(Ts)

    adjusted_evals = adjust(min.(1 ./ evals, 1), BenjaminiHochberg())
    rjs_idx = adjusted_evals .<= α
    (evalues=evals, rjs_idx=rjs_idx)
end 

function (::TTestPvalues)(Zs, α, effect_size; Ĝ=nothing, 𝒢=nothing, G_oracle=nothing, σs=nothing)
    sim_ttest = Empirikos.SimultaneousTTest(;α=α)
    sim_ttest_fit = fit(sim_ttest, Zs) 
    # not really evalues but just to keep it consistent
    (evalues=1 ./ sim_ttest_fit.pvalue, rjs_idx=sim_ttest_fit.rj_idx)
end 

function (::OneSidedTTestPvalues)(Zs, α, effect_size; kwargs...)
    pvalues = [ccdf(TDist(z.ν), z.tstat) for z in Zs]
    rjs_idx = adjust(pvalues, BenjaminiHochberg()) .<= α
    # Reciprocal p-values only satisfy the legacy output interface; they are not e-values.
    (evalues=1 ./ pvalues, rjs_idx=rjs_idx)
end

function (::UniversalInferenceEvalues)(Zs, α, effect_size; Ĝ=nothing, 𝒢=nothing, G_oracle=nothing, σs=nothing)
    if isa(effect_size, Number) 
        effect_size = Dirac(effect_size)
    end
    numerator_dbn = product_distribution((λ=effect_size, σ²=Ĝ))

    universal_evalue = Empirikos.MixtureUniversalEValue(numerator_dbn)
    evals = universal_evalue.(Zs)

    adjusted_evals = adjust(min.(1 ./ evals, 1), BenjaminiHochberg())
    rjs_idx = adjusted_evals .<= α
    (evalues=evals, rjs_idx=rjs_idx)
end 

function (::FLocalizedMixtureEvalues)(Zs, α, effect_size; Ĝ=nothing, 𝒢=nothing, G_oracle=nothing, σs=nothing, optimizer=Gurobi.Optimizer)

    evals_plugin = PluginMixtureEvalues()(Zs, α, effect_size; Ĝ=Ĝ, 𝒢=𝒢, G_oracle=G_oracle, σs=σs).evalues


    numerator_dbn = product_distribution((λ=Dirac(effect_size), σ²=Ĝ))

    eval_cui_numerators = pdf.(Ref(numerator_dbn), Zs)
    eval_cui_denominators = zero(eval_cui_numerators)
    evals = zero(eval_cui_numerators)

    # FLOC
    dkw = DvoretzkyKieferWolfowitz(α * 0.1 / exp(1)) #COMPOUND
    S² = ScaledChiSquareSample.(Zs)
    fitted_dkw = fit(dkw, S²)

    # The NPMLE must satisfy the grid and DKW constraints before screening.
    fitted_cdf = cdf.(Ref(Ĝ), collect(keys(fitted_dkw.summary)))
    screen = issubset(support(Ĝ), support(𝒢)) &&
        all(abs.(fitted_cdf .- collect(values(fitted_dkw.summary))) .<= fitted_dkw.band)

    model = Model(optimizer)
    set_optimizer_attribute(model, "OutputFlag", 0)

    G = Empirikos.prior_variable!(model, 𝒢)
    Empirikos.flocalization_constraint!(model, fitted_dkw, G)
    #    @showprogress dt = 1 desc = "floc_iters" for i in eachindex(Zs)

    for i in eachindex(Zs)
        screen && (evals_plugin[i] < 1 / α) && continue
        Z_tmp = Zs[i]
        Msq = Empirikos.ScaledChiSquareSample(Z_tmp.mean_squares, Z_tmp.mean_squares_dof)
        @objective(model, Max,  pdf(G, Msq))
        optimize!(model)
        status = termination_status(model)
        if status == MOI.INFEASIBLE_OR_UNBOUNDED
            set_optimizer_attribute(model, "DualReductions", 0)
            optimize!(model)
            status = termination_status(model)
        end
        # All hypotheses share the same feasible set.
        if status == MOI.INFEASIBLE && !screen && i == firstindex(Zs)
            return (evalues=zero(evals), rjs_idx=falses(length(Zs)))
        end
        (status == MOI.OPTIMAL && primal_status(model) == MOI.FEASIBLE_POINT) ||
            error("CUI LP failed for hypothesis $i: termination=$status, primal=$(primal_status(model)), raw=$(raw_status(model))")
        G_cui_var = G()
        eval_cui_denominators[i] = pdf(product_distribution((λ=Dirac(0), σ²=G_cui_var)), Z_tmp)
        evals[i] = eval_cui_numerators[i] / eval_cui_denominators[i]
    end

    adjusted_evals = adjust(min.(1 ./ evals, 1), BenjaminiHochberg())
    rjs_idx = adjusted_evals .<= α * 0.9
    (evalues=evals, rjs_idx=rjs_idx)
end
