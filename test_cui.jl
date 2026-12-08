using Test
using Distributions
using StatsBase
using MosekTools

include(joinpath(@__DIR__, "methods.jl"))

# Solve every program independently of the screening code.
function unscreened_cui(Zs, α, effect_size, Ĝ, 𝒢)
    model = Model(Gurobi.Optimizer)
    set_silent(model)
    G = Empirikos.prior_variable!(model, 𝒢)
    dkw = fit(DvoretzkyKieferWolfowitz(α * 0.1 / exp(1)), ScaledChiSquareSample.(Zs))
    Empirikos.flocalization_constraint!(model, dkw, G)
    numerator = product_distribution((λ=Dirac(effect_size), σ²=Ĝ))
    map(Zs) do Z
        densities = [pdf(product_distribution((λ=Dirac(0.0), σ²=Dirac(v))), Z) for v in support(𝒢)]
        @objective(model, Max, sum(G.finite_param .* densities))
        optimize!(model)
        @assert termination_status(model) == MOI.OPTIMAL
        pdf(numerator, Z) / objective_value(model)
    end
end

function mock_solver(statuses...)
    () -> begin
        mock = MOI.Utilities.MockOptimizer(MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Float64}()))
        callbacks = map(statuses) do status
            opt -> begin
                MOI.Utilities.mock_optimize!(opt, status)
                MOI.set(opt, MOI.RawStatusString(), string(status))
            end
        end
        MOI.Utilities.set_mock_optimize!(mock, callbacks...)
        mock
    end
end

@testset "CUI screening and solver status" begin
    α, effect_size = 0.1, 4.0
    n = 100
    variances = quantile.(Gamma(2, 0.5), ((1:n) .- 0.5) ./ n)
    Zs = NormalChiSquareSample.([isodd(i) ? 0.0 : 4.0 for i in 1:n], variances, 4)
    𝒢 = DiscretePriorClass([0.25, 1.0, 4.0])
    npmle = NPMLE(𝒢, optimizer_with_attributes(Mosek.Optimizer, "QUIET" => true))
    Ĝ = fit(npmle, ScaledChiSquareSample.(Zs)).prior

    @testset "Feasible NPMLE preserves discoveries" begin
        full = unscreened_cui(Zs, α, effect_size, Ĝ, 𝒢)
        result = FLocalizedMixtureEvalues()(Zs, α, effect_size; Ĝ, 𝒢)
        kept = .!iszero.(result.evalues)
        @test any(kept) && any(.!kept)
        @test result.evalues[kept] ≈ full[kept]
        @test all(full[.!kept] .<= 1 / α)
        @test result.rjs_idx == (adjust(min.(1 ./ full, 1), BenjaminiHochberg()) .<= 0.9α)
    end

    @testset "Infeasible NPMLE disables screening" begin
        bad_prior = DiscreteNonParametric([100.0], [1.0])
        grid = DiscretePriorClass([1.0, 100.0])
        plugin = PluginMixtureEvalues()(Zs, α, effect_size; Ĝ=bad_prior).evalues
        @test all(plugin .<= 1 / α)
        result = FLocalizedMixtureEvalues()(Zs, α, effect_size; Ĝ=bad_prior, 𝒢=grid)
        @test all(result.evalues .> 0)
        @test result.evalues ≈ unscreened_cui(Zs, α, effect_size, bad_prior, grid)
    end

    @testset "Prior outside the grid disables screening" begin
        prior = DiscreteNonParametric([1.0], [1.0])
        grid = DiscretePriorClass([0.9, 1.1])
        result = FLocalizedMixtureEvalues()(Zs, α, effect_size; Ĝ=prior, 𝒢=grid)
        @test all(result.evalues .> 0)
        @test result.evalues ≈ unscreened_cui(Zs, α, effect_size, prior, grid)
    end

    @testset "Empty localization returns zeros" begin
        prior = DiscreteNonParametric([100.0], [1.0])
        grid = DiscretePriorClass([100.0])
        result = FLocalizedMixtureEvalues()(Zs, α, effect_size; Ĝ=prior, 𝒢=grid)
        @test all(iszero, result.evalues)
        @test !any(result.rjs_idx)
    end

    @testset "Solver failures do not return e-values" begin
        for status in (MOI.NUMERICAL_ERROR, MOI.TIME_LIMIT, MOI.OPTIMAL)
            @test_throws r"CUI LP failed" FLocalizedMixtureEvalues()(Zs, α, effect_size;
                Ĝ, 𝒢, optimizer=mock_solver(status))
        end
        # A feasible NPMLE contradicts a reported empty feasible set.
        @test_throws r"CUI LP failed" FLocalizedMixtureEvalues()(Zs, α, effect_size;
            Ĝ, 𝒢, optimizer=mock_solver(MOI.INFEASIBLE))
        @test_throws r"CUI LP failed" FLocalizedMixtureEvalues()(Zs, α, effect_size;
            Ĝ, 𝒢, optimizer=mock_solver(MOI.INFEASIBLE_OR_UNBOUNDED, MOI.NUMERICAL_ERROR))
        result = FLocalizedMixtureEvalues()(Zs, α, effect_size;
            Ĝ=DiscreteNonParametric([100.0], [1.0]), 𝒢=DiscretePriorClass([100.0]),
            optimizer=mock_solver(MOI.INFEASIBLE_OR_UNBOUNDED, MOI.INFEASIBLE))
        @test all(iszero, result.evalues) && !any(result.rjs_idx)
    end
end
