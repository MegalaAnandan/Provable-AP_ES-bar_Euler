"""
Nonlinear implicit scheme for barotropic Euler equations (1D, periodic).
Newton iteration on the nonlinear density equation.

Problems: standard periodic, colliding acoustic waves, Riemann problem.
Energy runs and EOC studies are saved as CSV files in results_nonlinear/.

THE SCHEME:
  A       = I - λ·dx·dt·Δ_h
  ρ̂       = ρⁿ - dt·A⁻¹·∂_h(ρu) + dt²·A⁻¹·∂_h∂_h(ρu²)
  LINEAR:   B·ρⁿ⁺¹ = ρ̂,  B = A - (dt/ε)²·p'(ρ₀)·A⁻¹·∂_h∂_h
  NONLINEAR F(r) = A·r - (dt²/ε²)·A⁻¹·∂_h∂_h·p(r) - ρ̂ = 0
  F'(r)   = A - (dt²/ε²)·A⁻¹·∂_h∂_h·diag(p'(r))
  Newton:   rᵏ⁺¹ = rᵏ - [F'(rᵏ)]⁻¹ F(rᵏ)
  Momentum: (ρu)ⁿ⁺¹ = A⁻¹[ ρu - dt·∂_h(ρu²) - (dt/ε²)·∂_h·p(ρⁿ⁺¹) ]

Usage:
  julia barotropic_euler_1D.jl
"""

using LinearAlgebra
using Printf
using CSV
using DataFrames
using Statistics: mean

# ─────────────────────────────────────────────
# Newton solver parameters
# ─────────────────────────────────────────────
const NEWTON_MAX = 30
const NEWTON_TOL = 1e-12

# ─────────────────────────────────────────────
# Helper: clean filename string for ε
# ─────────────────────────────────────────────
function eps_str(eps::Float64)
    if eps >= 0.1
        return replace(@sprintf("%.1f", eps), "." => "p")  # "0p5", "0p1"
    elseif eps >= 0.01
        return replace(@sprintf("%.2f", eps), "." => "p")  # "0p05"
    else
        # scientific: 1e-4 → "1em4"
        s = @sprintf("%.0e", eps)                          # "1e-04"
        s = replace(s, "e-0" => "em")                     # "1em4"
        s = replace(s, "e-"  => "em")                     # fallback
        return s
    end
end

# ─────────────────────────────────────────────
# Build discrete operators (periodic, uniform)
# ─────────────────────────────────────────────
function build_ops(Nx::Int, dx::Float64)
    Id = Matrix{Float64}(I, Nx, Nx)

    # Lap_1: (1, -2, 1)/dx² with periodic BCs
    Lap = zeros(Nx, Nx)
    for i in 1:Nx
        Lap[i, i]               = -2.0
        Lap[i, mod(i-2,Nx)+1]  =  1.0
        Lap[i, mod(i,  Nx)+1]  =  1.0
    end
    Lap ./= dx^2

    # Central difference: (φ_{i+1} - φ_{i-1}) / (2dx) with periodic BCs
    Cen = zeros(Nx, Nx)
    for i in 1:Nx
        Cen[i, mod(i,  Nx)+1] =  1.0
        Cen[i, mod(i-2,Nx)+1] = -1.0
    end
    Cen ./= (2*dx)

    Lap2 = Cen * Cen   # wide stencil (1, 0, -2, 0, 1)/(4dx²)

    return Id, Lap, Cen, Lap2
end

# ─────────────────────────────────────────────
# λ_diff: numerical diffusion from formula (58) of the paper.
# Evaluated at time level n (current rho, u) as an explicit approximation
# of the n+1 quantities that appear in the theoretical formula.
# thresh: minimum jump size to activate the formula.
# ─────────────────────────────────────────────
function compute_lam(rho, u, Nx, kappa, gamma; thresh=1e-8)
    P  = kappa .* rho .^ gamma ./ (gamma - 1)
    Pd = kappa .* gamma .* rho .^ (gamma-1) ./ (gamma - 1)

    lam1 = 0.0;  lam2 = 0.0
    for i in 1:Nx
        im1 = mod(i-2, Nx)+1
        dr  = rho[i] - rho[im1]
        du  = u[i]   - u[im1]

        if abs(dr) >= thresh
            dPd = Pd[i] - Pd[im1]
            if abs(dPd) > 1e-14
                CL = 2*(P[i]-P[im1]   - Pd[im1]*dr)
                CK = 2*(P[im1]-P[i]   - Pd[i]*(-dr))
                l1 = (CL*u[i] - CK*u[im1]) / (4*dPd*dr)
                lam1 = max(lam1, abs(l1))
            end
        end

        if abs(du) >= thresh
            num = ( -0.25*(rho[i]*u[i] + rho[im1]*u[im1])*(u[i]^2 - u[im1]^2)
                   + 0.5*du*(rho[i]*u[i]^2 + rho[im1]*u[im1]^2) )
            den = 0.5*(rho[i]+rho[im1])*du^2
            if abs(den) > 1e-14
                lam2 = max(lam2, abs(num/den))
            end
        end
    end
    return max(lam1, lam2)
end

# ─────────────────────────────────────────────
# One time step: Newton on ρ, linear solve for ρu
# ─────────────────────────────────────────────
function step_newton!(rho, u, dt, dx, eps, Nx, Id, Lap, Cen, Lap2,
                      kappa, gamma, lam_diff)

    A    = Id .- (lam_diff * dx * dt) .* Lap
    Afac = factorize(A)

    # ── ρ̂ (explicit terms, evaluated at old time level) ──
    adv_mass    = -dt  .* (Afac \ (Cen * (rho .* u)))
    diff_momadv =  dt^2 .* (Afac \ (Lap2 * (rho .* u.^2)))
    rho_hat     = rho .+ adv_mass .+ diff_momadv

    # ── Precompute A⁻¹∂_h∂_h (used repeatedly in Newton) ──
    AinvLap = Afac \ Matrix(Lap2)   # Nx × Nx
    coeff   = dt^2 / eps^2

    # ── Initial guess: linear solution (B·r = ρ̂) ──
    rho0_ref   = mean(rho)
    pdrho0_ref = kappa * gamma * rho0_ref^(gamma-1)
    B_lin      = A .- (coeff * pdrho0_ref) .* AinvLap
    r          = B_lin \ rho_hat

    # ── Newton iterations ──
    residual = Inf
    n_iter   = 0
    updated  = false   # track whether line search found a valid step

    for it in 1:NEWTON_MAX
        n_iter = it
        p_r    = kappa .* r .^ gamma
        dp_r   = kappa .* gamma .* r .^ (gamma-1)

        F        = A * r .- coeff .* (AinvLap * p_r) .- rho_hat
        residual = norm(F, Inf)
        residual < NEWTON_TOL && break

        # Jacobian F'(r) = A - coeff * A⁻¹Δ_h · diag(p'(r))
        J     = A .- coeff .* (AinvLap .* dp_r')
        delta = J \ (-F)

        # Backtracking line search: enforce ρ > 0
        alpha   = 1.0
        updated = false
        for _ in 1:30
            r_try = r .+ alpha .* delta
            if all(r_try .> 0.0)
                r       = r_try
                updated = true
                break
            end
            alpha *= 0.5
        end
        # Fallback: take tiny step rather than doing nothing
        if !updated
            r .+= 1e-10 .* delta
        end
    end

    if residual > 1e-6
        @printf("  [WARN] Newton res=%.2e after %d iters (eps=%.1e)\n",
                residual, n_iter, eps)
    end

    # ── Momentum solve (linear, with nonlinear pressure p(ρⁿ⁺¹)) ──
    p_new    = kappa .* r .^ gamma
    adv_mom  = -dt .* (Cen * (rho .* u.^2))
    grad_p   = -(dt / eps^2) .* (Cen * p_new)
    rhou_hat = rho .* u .+ adv_mom .+ grad_p
    rhou_new = Afac \ rhou_hat
    u_new    = rhou_new ./ r

    return r, u_new, n_iter, residual
end

# ─────────────────────────────────────────────
# Total energy  E = KE + PE
# KE = ½ ρ|u|²,   PE = κ ρ^γ / (ε²(γ-1))
# ─────────────────────────────────────────────
function total_energy(rho, u, dx, eps, kappa, gamma)
    ke = dx * sum(0.5 .* rho .* u.^2)
    pe = dx * sum(kappa .* rho .^ gamma ./ ((eps^2)*(gamma-1)))
    return ke, pe
end

# ─────────────────────────────────────────────
# Main solver loop
# ─────────────────────────────────────────────
"""
run(problem, Nx, eps; ...)

Arguments
  problem    : :periodic | :acoustic | :riemann
  Nx         : number of grid cells
  eps        : Mach number parameter ε
  T          : final time
  CFL        : CFL number
  lam_scale  : multiplier on computed λ_diff  (1.0 for all ε by default)
  lam_min    : floor on λ_diff
  lam_thresh : |jump| threshold in λ formula
  save_E     : accumulate energy arrays
  verbose    : print progress
"""
function run(problem::Symbol, Nx::Int, eps::Float64;
             T          = 0.1,
             CFL        = 0.5,
             lam_scale  = 1.0,
             lam_min    = 0.0,
             lam_thresh = 1e-8,
             save_E     = true,
             verbose    = false)

    # ── Problem parameters ──
    if problem == :periodic || problem == :riemann
        domain_L = 0.0;  domain_R = 1.0
        kappa = 1.0;     gamma = 2.0
    elseif problem == :acoustic
        domain_L = -1.0; domain_R = 1.0
        kappa = 1.0;     gamma = 1.4
    else
        error("Unknown problem: $problem. Choose :periodic, :acoustic, or :riemann.")
    end

    dx = (domain_R - domain_L) / Nx
    x  = [domain_L + (i-1)*dx  for i in 1:Nx]
    Id, Lap, Cen, Lap2 = build_ops(Nx, dx)

    # ── Initial conditions ──
    rho = zeros(Nx);  u = zeros(Nx)
    if problem == :periodic
        # ρ = 1 + ε²·sin(2πx),  u = 1 + ε·sin(2πx)
        rho .= 1.0 .+ eps^2 .* sin.(2π .* x)
        u   .= 1.0 .+ eps   .* sin.(2π .* x)

    elseif problem == :acoustic
        # ρ = 0.955 + 0.5ε(1 − cos(2πx)),  u = −sign(x)·√γ·(1 − cos(2πx))
        rho .= 0.955 .+ 0.5*eps .* (1.0 .- cos.(2π .* x))
        u   .= -sign.(x) .* sqrt(gamma) .* (1.0 .- cos.(2π .* x))

    elseif problem == :riemann
        # Piecewise IC with ε-scaled jumps in density and velocity
        for i in 1:Nx
            xi = x[i]
            if xi <= 0.2 || xi >= 0.8
                rho[i] = 1.0;        u[i] = 1.0 - 0.5*eps^2
            elseif 0.2 < xi <= 0.3
                rho[i] = 1.0+eps^2;  u[i] = 1.0/(1.0+eps^2)
            elseif 0.3 < xi <= 0.7
                rho[i] = 1.0;        u[i] = 1.0 + 0.5*eps^2
            elseif 0.7 < xi <= 0.8
                rho[i] = 1.0-eps^2;  u[i] = 1.0/(1.0-eps^2)
            end
        end
    end

    # ── Time integration ──
    t = 0.0;  step = 0
    t_arr  = Float64[]
    KE_arr = Float64[]
    PE_arr = Float64[]

    while T - t > 1e-12
        # CFL time step (same formula for all ε)
        max_u   = maximum(abs.(u))
        lam_cfl = max(max_u, CFL)
        dt      = min(CFL * dx / lam_cfl,  T - t)

        # Diffusion coefficient: formula (58) evaluated at time level n,
        # scaled by lam_scale to approximate the n+1 value as in Python code.
        raw_lam  = compute_lam(rho, u, Nx, kappa, gamma; thresh=lam_thresh)
        lam_diff = max(lam_scale * raw_lam, lam_min)

        # Newton time step
        rho, u, iters, resid = step_newton!(
            rho, u, dt, dx, eps, Nx, Id, Lap, Cen, Lap2, kappa, gamma, lam_diff)

        t    += dt
        step += 1

        if save_E
            ke, pe = total_energy(rho, u, dx, eps, kappa, gamma)
            push!(t_arr,  t)
            push!(KE_arr, ke)
            push!(PE_arr, pe)
        end

        if verbose && (step <= 3 || step % 200 == 0)
            ke, pe = total_energy(rho, u, dx, eps, kappa, gamma)
            @printf("  step=%5d  t=%.4f  TE=%.8f  λ=%.4f  Newton=%2d  min_ρ=%.6f\n",
                    step, t, ke+pe, lam_diff, iters, minimum(rho))
        end

        if minimum(rho) <= 0.0
            @warn "ρ non-positive at step=$step, t=$t — run aborted."
            break
        end
    end

    return x, rho, u, t_arr, KE_arr, PE_arr
end

# ─────────────────────────────────────────────
# EOC computation
# Uses Nref as reference; Nx_list must divide Nref exactly.
# ─────────────────────────────────────────────
"""
eoc(problem, eps, Nx_list, Nref; ...)

Computes L¹ errors against a reference solution on Nref cells,
then prints and returns the EOC table.
All Nx in Nx_list must divide Nref exactly.
"""
function eoc(problem::Symbol, eps::Float64,
             Nx_list::Vector{Int}, Nref::Int;
             T          = 0.1,
             CFL        = 0.5,
             lam_scale  = 1.0,
             lam_min    = 0.0,
             lam_thresh = 1e-8)

    @printf("\n=== EOC  %-9s  ε=%.1e  T=%.4f  CFL=%.2f ===\n",
            problem, eps, T, CFL)

    L = (problem == :acoustic) ? 2.0 : 1.0

    # Verify divisibility
    for Nx in Nx_list
        @assert Nref % Nx == 0  "Nref=$Nref must be divisible by Nx=$Nx"
    end

    # Reference solution
    @printf("  Reference Nx=%d ... ", Nref);  flush(stdout);  t0 = time()
    _, rho_r, u_r, _, _, _ = run(problem, Nref, eps;
        T=T, CFL=CFL, lam_scale=lam_scale, lam_min=lam_min,
        lam_thresh=lam_thresh, save_E=false, verbose=false)
    @printf("done (%.1f s)\n", time()-t0)

    e_rho = Float64[];  e_u = Float64[];  dxs = Float64[]

    for Nx in Nx_list
        @printf("  Nx=%5d ... ", Nx);  flush(stdout);  t0 = time()
        _, rho_h, u_h, _, _, _ = run(problem, Nx, eps;
            T=T, CFL=CFL, lam_scale=lam_scale, lam_min=lam_min,
            lam_thresh=lam_thresh, save_E=false, verbose=false)
        @printf("done (%.1f s)\n", time()-t0)

        # Coarsen reference to Nx by block-averaging
        ratio = Nref ÷ Nx
        rho_c = [mean(rho_r[(i-1)*ratio+1 : i*ratio]) for i in 1:Nx]
        u_c   = [mean(u_r[(i-1)*ratio+1   : i*ratio]) for i in 1:Nx]

        dxh = L / Nx
        push!(e_rho, dxh * sum(abs.(rho_h .- rho_c)))
        push!(e_u,   dxh * sum(abs.(u_h   .- u_c)))
        push!(dxs,   dxh)
    end

    # Print table
    println()
    println("  Nx     | dx        | err_ρ      | EOC_ρ  | err_u      | EOC_u")
    println("  -------|-----------|------------|--------|------------|-------")
    eoc_rho_vals = fill(NaN, length(Nx_list))
    eoc_u_vals   = fill(NaN, length(Nx_list))
    for i in 1:length(Nx_list)
        if i > 1
            eoc_rho_vals[i] = log(e_rho[i-1]/e_rho[i]) / log(dxs[i-1]/dxs[i])
            eoc_u_vals[i]   = log(e_u[i-1]/e_u[i])     / log(dxs[i-1]/dxs[i])
            @printf("  %6d | %.5f   | %.4e | %+.4f | %.4e | %+.4f\n",
                    Nx_list[i], dxs[i], e_rho[i], eoc_rho_vals[i], e_u[i], eoc_u_vals[i])
        else
            @printf("  %6d | %.5f   | %.4e |   ---  | %.4e |   ---\n",
                    Nx_list[i], dxs[i], e_rho[i], e_u[i])
        end
    end

    return Nx_list, dxs, e_rho, e_u, eoc_rho_vals, eoc_u_vals
end

# ─────────────────────────────────────────────
# I/O helpers
# ─────────────────────────────────────────────
function save_energy(fname, t_arr, KE, PE)
    TE = KE .+ PE
    CSV.write(fname, DataFrame(t=t_arr, KE=KE, PE=PE, TE=TE))
    println("  → $fname")
end

function save_profile(fname, x, rho, u)
    CSV.write(fname, DataFrame(x=x, rho=rho, u=u))
    println("  → $fname")
end

function save_eoc(fname, Nx_list, dxs, e_rho, e_u, eoc_rho, eoc_u)
    df = DataFrame(Nx=Nx_list, dx=dxs,
                   err_rho=e_rho, eoc_rho=eoc_rho,
                   err_u=e_u,    eoc_u=eoc_u)
    CSV.write(fname, df)
    println("  → $fname")
end

# ─────────────────────────────────────────────
# Checkpoint helpers
# A run is considered done if its energy CSV already exists (energy runs),
# or its EOC CSV already exists (EOC runs).
# Re-running the script after an interruption will skip completed runs
# and resume from the first missing output file.
# ─────────────────────────────────────────────
done_energy(out, tag) = isfile(joinpath(out, "$(tag)_energy.csv"))
done_eoc(out, tag)    = isfile(joinpath(out, "$(tag)_eoc.csv"))

function run_all()
    out = "results_nonlinear"
    mkpath(out)

    # Print a summary of already-completed runs so the user can see
    # exactly where the resume starts.
    existing = filter(f -> endswith(f, ".csv"), readdir(out))
    if !isempty(existing)
        println("\n  [Checkpoint] Found $(length(existing)) existing CSV(s) in $out/ — skipping those runs.")
        for f in sort(existing); println("    ✓  $f"); end
    end

    # ═══════════════════════════════════════════════════════
    # PROBLEM 1: Standard periodic
    # γ=2, κ=1, domain [0,1]
    # IC: ρ=1+ε²sin(2πx), u=1+ε·sin(2πx)
    # ═══════════════════════════════════════════════════════
    println("\n" * "="^65)
    println("PROBLEM 1: Standard periodic  [0,1]  γ=2  κ=1")
    println("="^65)

    eps_periodic = [0.8, 0.3, 0.05, 1e-4]
    for eps in eps_periodic
        tag = "periodic_eps$(eps_str(eps))"
        if done_energy(out, tag)
            @printf("  [SKIP] %s_energy.csv already exists\n", tag)
            continue
        end
        @printf("\n  [Energy] eps=%.1e  T=10  Nx=500\n", eps)
        x, rho, u, ta, ke, pe = run(:periodic, 500, eps;
            T=10.0, CFL=0.1, lam_scale=1.0, lam_min=0.0, lam_thresh=1e-3,
            save_E=true, verbose=true)
        save_energy( joinpath(out, "$(tag)_energy.csv"),  ta, ke, pe)
        save_profile(joinpath(out, "$(tag)_profile.csv"), x, rho, u)
    end

    println("\n  [EOC] periodic")
    Nxp    = [25, 50, 100, 200, 400, 800, 1600]
    Nref_p = 3200
    for (eps, lam_sc, cfl) in [(0.8, 40.0, 0.8), (0.3, 40.0, 0.8), (1e-4, 1.0, 0.1)]
        tag = "periodic_eps$(eps_str(eps))"
        if done_eoc(out, tag)
            @printf("  [SKIP] %s_eoc.csv already exists\n", tag)
            continue
        end
        Nl, dxl, er, eu, eocr, eocu = eoc(:periodic, eps, Nxp, Nref_p;
            T=0.1, CFL=cfl, lam_scale=lam_sc, lam_min=0.0, lam_thresh=1e-3)
        save_eoc(joinpath(out, "$(tag)_eoc.csv"), Nl, dxl, er, eu, eocr, eocu)
    end

    # ═══════════════════════════════════════════════════════
    # PROBLEM 2: Colliding acoustic waves
    # γ=1.4, κ=1, domain [-1,1]
    # IC: ρ=0.955+0.5ε(1−cos(2πx)), u=−sign(x)√γ(1−cos(2πx))
    # ═══════════════════════════════════════════════════════
    println("\n" * "="^65)
    println("PROBLEM 2: Colliding acoustic waves  [-1,1]  γ=1.4  κ=1")
    println("="^65)

    eps_acoustic = [0.1, 0.01, 1e-4]
    for eps in eps_acoustic
        tag = "acoustic_eps$(eps_str(eps))"
        if done_energy(out, tag)
            @printf("  [SKIP] %s_energy.csv already exists\n", tag)
            continue
        end
        @printf("\n  [Energy] eps=%.1e  T=1  Nx=500\n", eps)
        x, rho, u, ta, ke, pe = run(:acoustic, 500, eps;
            T=1.0, CFL=0.9, lam_scale=1.0, lam_min=0.0, lam_thresh=1e-8,
            save_E=true, verbose=true)
        save_energy( joinpath(out, "$(tag)_energy.csv"),  ta, ke, pe)
        save_profile(joinpath(out, "$(tag)_profile.csv"), x, rho, u)
    end

    println("\n  [EOC] acoustic")
    Nxa    = [25, 50, 100, 200, 400, 800, 1600]
    Nref_a = 3200
    for eps in [0.1, 0.01, 1e-4]
        tag = "acoustic_eps$(eps_str(eps))"
        if done_eoc(out, tag)
            @printf("  [SKIP] %s_eoc.csv already exists\n", tag)
            continue
        end
        Nl, dxl, er, eu, eocr, eocu = eoc(:acoustic, eps, Nxa, Nref_a;
            T=0.08, CFL=0.9, lam_scale=1.0, lam_min=0.0, lam_thresh=1e-8)
        save_eoc(joinpath(out, "$(tag)_eoc.csv"), Nl, dxl, er, eu, eocr, eocu)
    end

    # ═══════════════════════════════════════════════════════
    # PROBLEM 3: Riemann problem
    # γ=2, κ=1, domain [0,1]
    # Piecewise IC with ε-scaled density and velocity jumps
    # ═══════════════════════════════════════════════════════
    println("\n" * "="^65)
    println("PROBLEM 3: Riemann problem  [0,1]  γ=2  κ=1")
    println("="^65)

    eps_riemann = [0.8, 0.3, 0.05, 1e-4]
    for eps in eps_riemann
        tag = "riemann_eps$(eps_str(eps))"
        if done_energy(out, tag)
            @printf("  [SKIP] %s_energy.csv already exists\n", tag)
            continue
        end
        @printf("\n  [Energy] eps=%.1e  T=0.5  Nx=500\n", eps)
        x, rho, u, ta, ke, pe = run(:riemann, 500, eps;
            T=0.5, CFL=0.1, lam_scale=10.0, lam_min=0.0, lam_thresh=1e-5,
            save_E=true, verbose=true)
        save_energy( joinpath(out, "$(tag)_energy.csv"),  ta, ke, pe)
        save_profile(joinpath(out, "$(tag)_profile.csv"), x, rho, u)
    end

    println("\n  [EOC] Riemann")
    Nxr    = [25, 50, 100, 200, 400, 800, 1600]
    Nref_r = 3200
    for (eps, lam_sc, cfl) in [(0.3, 1.0, 0.5), (0.05, 5.0, 0.5), (1e-4, 5.0, 0.5)]
        tag = "riemann_eps$(eps_str(eps))"
        if done_eoc(out, tag)
            @printf("  [SKIP] %s_eoc.csv already exists\n", tag)
            continue
        end
        Nl, dxl, er, eu, eocr, eocu = eoc(:riemann, eps, Nxr, Nref_r;
            T=0.05, CFL=cfl, lam_scale=lam_sc, lam_min=0.0, lam_thresh=1e-5)
        save_eoc(joinpath(out, "$(tag)_eoc.csv"), Nl, dxl, er, eu, eocr, eocu)
    end

    println("\n✓  All runs complete.  Results saved in  $out/")
end

run_all()