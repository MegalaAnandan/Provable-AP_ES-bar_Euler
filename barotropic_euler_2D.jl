using LinearAlgebra
using SparseArrays
using Printf
using LaTeXStrings
using Plots
using HDF5

# -----------------------------------------------------------------------
# Parameters
# -----------------------------------------------------------------------
const N       = 100
const Nx      = N
const Ny      = N
const dx      = 2.0 / Nx
const dy      = 2.0 / Ny
const epsilon = 1.0           # set to 1e-4 for incompressible test
const kappa   = 1.0
const gamma_  = 1.0           # isothermal: p(rho) = rho
const C_CFL   = 0.5

# Target snapshot times (for figures)
# For epsilon=1  (compressible):  save at 0.1, 0.25, 0.45
# For epsilon=1e-4 (incompressible): save at 0.05
const TARGET_TIMES = [0.05, 0.1, 0.25, 0.45]
const T_END        = 0.45     # set to 0.05 for incompressible test


const HDF5_FILE    = "cylindrical_explosion_eps$(epsilon).h5"

# -----------------------------------------------------------------------
# Grid  [-1,1]^2
# -----------------------------------------------------------------------
const x_grid = [-1.0 + (i - 0.5) * dx for i in 1:Nx]   # cell centres
const y_grid = [-1.0 + (j - 0.5) * dy for j in 1:Ny]

# -----------------------------------------------------------------------
# Sparse periodic 1-D operators
# -----------------------------------------------------------------------
function make_Cen(n::Int, h::Float64)
    rows = Int[]; cols = Int[]; vals = Float64[]
    c = 1.0 / (2h)
    for i in 1:n
        ip = mod(i,   n) + 1
        im = mod(i-2, n) + 1
        push!(rows, i, i); push!(cols, ip, im); push!(vals, c, -c)
    end
    return sparse(rows, cols, vals, n, n)
end

function make_Lap1(n::Int, h::Float64)
    rows = Int[]; cols = Int[]; vals = Float64[]
    c = 1.0 / h^2
    for i in 1:n
        ip = mod(i,   n) + 1
        im = mod(i-2, n) + 1
        push!(rows, i, i, i)
        push!(cols, i, ip, im)
        push!(vals, -2c, c, c)
    end
    return sparse(rows, cols, vals, n, n)
end

function make_Lap2(n::Int, h::Float64)
    rows = Int[]; cols = Int[]; vals = Float64[]
    c = 1.0 / (4h^2)
    for i in 1:n
        ip2 = mod(i+1, n) + 1
        im2 = mod(i-3, n) + 1
        push!(rows, i, i, i)
        push!(cols, i, ip2, im2)
        push!(vals, -2c, c, c)
    end
    return sparse(rows, cols, vals, n, n)
end

const Cen1D   = make_Cen( Nx, dx)
const Lap1_1D = make_Lap1(Nx, dx)
const Lap2_1D = make_Lap2(Nx, dx)

const Id2D   = sparse(I, Nx, Nx)
const Ax_2D  = kron(Id2D, Lap1_1D)
const Ay_2D  = kron(Lap1_1D, Id2D)
const Lap_2D = dropzeros(kron(Id2D, Lap2_1D) .+ kron(Lap2_1D, Id2D))
const Id_2D  = sparse(I, Nx*Ny, Nx*Ny)

# -----------------------------------------------------------------------
# Directional derivative helpers
# -----------------------------------------------------------------------
@inline Dx(F)  = Cen1D  * F
@inline Dy(F)  = (Cen1D  * F')'
@inline Dx2(F) = Lap2_1D * F
@inline Dy2(F) = (Lap2_1D * F')'

# -----------------------------------------------------------------------
# Initial condition  (cylindrical explosion, Arun-Ghorai-Kar 2022, Sec 7.4)
# -----------------------------------------------------------------------
function IC()
    rho = zeros(Nx, Ny)
    ux  = zeros(Nx, Ny)
    uy  = zeros(Nx, Ny)

    @inbounds for j in 1:Ny, i in 1:Nx
        X = x_grid[i]
        Y = y_grid[j]
        r = sqrt(X^2 + Y^2)

        # High density inside cylinder of radius 0.5, background outside
        rho[i,j] = r^2 <= 0.25 ? 1.0 + epsilon^2 : 1.0

        # Inward-pointing velocity field, smooth near origin
        if r > 1e-15
            alpha   = max(0.0, 1.0 - r) * (1.0 - exp(-16.0 * r^2))
            ux[i,j] = -(alpha / rho[i,j]) * (X / r)
            uy[i,j] = -(alpha / rho[i,j]) * (Y / r)
        end
    end

    # p(rho) = rho  =>  p'(rho) = 1
    pdrho0 = 1.0
    return rho, ux, uy, pdrho0
end

# -----------------------------------------------------------------------
# Entropy-viscosity coefficient
# -----------------------------------------------------------------------
function Lam_diff(rho::Matrix{Float64}, ux::Matrix{Float64}, uy::Matrix{Float64})
    lam1x = 0.0; lam2x = 0.0; lam1y = 0.0; lam2y = 0.0
    thr_r = 1e-5; thr_u = 1e-5

    for j in 1:Ny, i in 1:Nx
        im = (i == 1) ? Nx : i-1
        jm = (j == 1) ? Ny : j-1

        ρi   = rho[i,j];  ρim = rho[im,j];  ρjm = rho[i,jm]
        Pi   = kappa*ρi^gamma_
        Pim  = kappa*ρim^gamma_;  Pjm = kappa*ρjm^gamma_
        Pdi  = kappa*gamma_*ρi^(gamma_-1)
        Pdim = kappa*gamma_*ρim^(gamma_-1)
        Pdjm = kappa*gamma_*ρjm^(gamma_-1)

        Δρ = ρi - ρim
        if abs(Δρ) >= thr_r
            ΔPd = Pdi - Pdim
            if abs(ΔPd) > 1e-14
                CL = 2*((Pi-Pim) - Pdim*Δρ)
                CK = 2*((Pim-Pi) + Pdi*Δρ)
                lam1x = max(lam1x, abs((CL*ux[i,j]-CK*ux[im,j])/(4*ΔPd*Δρ)))
            end
        end
        Δu = ux[i,j]-ux[im,j];  Δv = uy[i,j]-uy[im,j]
        den = 0.5*(ρi+ρim)*(Δu^2+Δv^2)
        if Δu^2+Δv^2 >= thr_u && abs(den) > 1e-14
            num = (-0.25*(ρi*ux[i,j]+ρim*ux[im,j])*
                        ((ux[i,j]^2+uy[i,j]^2)-(ux[im,j]^2+uy[im,j]^2))
                   +0.5*Δu*(ρi*ux[i,j]^2+ρim*ux[im,j]^2)
                   +0.5*Δv*(ρi*uy[i,j]*ux[i,j]+ρim*uy[im,j]*ux[im,j]))
            lam2x = max(lam2x, abs(num/den))
        end

        Δρy = ρi - ρjm
        if abs(Δρy) >= thr_r
            ΔPdy = Pdi - Pdjm
            if abs(ΔPdy) > 1e-14
                CL = 2*((Pi-Pjm) - Pdjm*Δρy)
                CK = 2*((Pjm-Pi) + Pdi*Δρy)
                lam1y = max(lam1y, abs((CL*uy[i,j]-CK*uy[i,jm])/(4*ΔPdy*Δρy)))
            end
        end
        Δu2 = ux[i,j]-ux[i,jm];  Δv2 = uy[i,j]-uy[i,jm]
        den2 = 0.5*(ρi+ρjm)*(Δu2^2+Δv2^2)
        if Δu2^2+Δv2^2 >= thr_u && abs(den2) > 1e-14
            num2 = (-0.25*(ρi*uy[i,j]+ρjm*uy[i,jm])*
                         ((ux[i,j]^2+uy[i,j]^2)-(ux[i,jm]^2+uy[i,jm]^2))
                    +0.5*Δu2*(ρi*ux[i,j]*uy[i,j]+ρjm*ux[i,jm]*uy[i,jm])
                    +0.5*Δv2*(ρi*uy[i,j]^2      +ρjm*uy[i,jm]^2))
            lam2y = max(lam2y, abs(num2/den2))
        end
    end

    return 0.1 * max(lam1x, lam2x, lam1y, lam2y)
end

# -----------------------------------------------------------------------
# Flux functions
# -----------------------------------------------------------------------
function Adv_mass(F_sub, rho, ux, uy, dt)
    M = Dx(rho.*ux) .+ Dy(rho.*uy)
    return reshape(-dt .* (F_sub \ vec(M)), Nx, Ny)
end

function Diff_momadv(F_sub, rho, ux, uy, dt)
    M = Dx2(rho.*ux.*ux) .+ Dy(Dx(rho.*ux.*uy)) .+
        Dx(Dy(rho.*ux.*uy)) .+ Dy2(rho.*uy.*uy)
    return reshape(dt^2 .* (F_sub \ vec(M)), Nx, Ny)
end

@inline Adv_mom_x(rho, ux, uy, dt) =
    -dt .* (Dx(rho.*ux.*ux) .+ Dy(rho.*ux.*uy))

@inline Adv_mom_y(rho, ux, uy, dt) =
    -dt .* (Dx(rho.*uy.*ux) .+ Dy(rho.*uy.*uy))

@inline Grad_p_x(rho_new, pdrho0, dt) =
    -(dt/epsilon^2) .* pdrho0 .* Dx(rho_new)

@inline Grad_p_y(rho_new, pdrho0, dt) =
    -(dt/epsilon^2) .* pdrho0 .* Dy(rho_new)

# -----------------------------------------------------------------------
# Potential energy: Helmholtz free energy psi_gamma
#   gamma = 1 (isothermal):  psi_1(rho) = kappa * rho * log(rho)
#   gamma > 1:               psi_gamma(rho) = kappa * rho^gamma / (gamma - 1)
# PE = (1/eps^2) * sum_{i,j} psi_gamma(rho_{i,j}) * dx * dy
# -----------------------------------------------------------------------
function potential_energy(rho::Matrix{Float64})
    if any(rho .<= 0.0)
        @warn "Non-positive density detected; potential energy set to NaN"
        return NaN
    end
    if gamma_ == 1.0
        # psi_1(rho) = kappa * rho * log(rho)
        return dx * dy / epsilon^2 * sum(kappa .* rho .* log.(rho))
    else
        # psi_gamma(rho) = kappa * rho^gamma / (gamma - 1)
        return dx * dy / (epsilon^2 * (gamma_ - 1)) *
               sum(kappa .* rho .^ gamma_)
    end
end

# -----------------------------------------------------------------------
# Divergence of velocity (for incompressible check)
# -----------------------------------------------------------------------
div_u(ux, uy) = Dx(ux) .+ Dy(uy)

# -----------------------------------------------------------------------
# Radial velocity  u_r = u*x/r + v*y/r
# -----------------------------------------------------------------------
function radial_velocity(ux::Matrix{Float64}, uy::Matrix{Float64})
    ur = zeros(Nx, Ny)
    for j in 1:Ny, i in 1:Nx
        r = sqrt(x_grid[i]^2 + y_grid[j]^2)
        if r > 1e-15
            ur[i,j] = ux[i,j] * x_grid[i]/r + uy[i,j] * y_grid[j]/r
        end
    end
    return ur
end

# -----------------------------------------------------------------------
# HDF5 initialisation and snapshot save
# -----------------------------------------------------------------------
snap_count = 0

function init_hdf5!()
    global snap_count
    snap_count = 0
    h5open(HDF5_FILE, "w") do fid
        fid["x"]       = x_grid
        fid["y"]       = y_grid
        fid["epsilon"] = epsilon
        # Extendable datasets for fields
        create_dataset(fid, "rho", Float64,
                       ((Nx,Ny,1),(Nx,Ny,-1)), chunk=(Nx,Ny,1))
        create_dataset(fid, "ux", Float64,
                       ((Nx,Ny,1),(Nx,Ny,-1)), chunk=(Nx,Ny,1))
        create_dataset(fid, "uy", Float64,
                       ((Nx,Ny,1),(Nx,Ny,-1)), chunk=(Nx,Ny,1))
        create_dataset(fid, "snap_times", Float64,
                       ((1,),(-1,)), chunk=(1,))
    end
end

function save_snapshot!(t_snap::Float64, rho::Matrix{Float64},
                        ux::Matrix{Float64}, uy::Matrix{Float64})
    global snap_count
    snap_count += 1
    h5open(HDF5_FILE, "r+") do fid
        n = snap_count
        HDF5.set_extent_dims(fid["rho"],        (Nx, Ny, n))
        HDF5.set_extent_dims(fid["ux"],         (Nx, Ny, n))
        HDF5.set_extent_dims(fid["uy"],         (Nx, Ny, n))
        HDF5.set_extent_dims(fid["snap_times"], (n,))
        fid["rho"][:,:,n]    = rho
        fid["ux"][:,:,n]     = ux
        fid["uy"][:,:,n]     = uy
        fid["snap_times"][n] = t_snap
    end
    @printf("  [snapshot %d saved at t = %.4f]\n", snap_count, t_snap)
end

# -----------------------------------------------------------------------
# Main simulation
# -----------------------------------------------------------------------
function run_simulation()

    rho, ux, uy, pdrho0 = IC()

    t       = 0.0
    count   = 0
    lam_max = 0.0
    lam_min = 1e10

    time_arr = Float64[]
    KE_arr   = Float64[]
    PE_arr   = Float64[]

    # Sorted list of target save times not yet reached
    targets_remaining = sort(filter(s -> s <= T_END, TARGET_TIMES))

    init_hdf5!()
    save_snapshot!(t, rho, ux, uy)    # save t=0

    println("Cylindrical explosion: $(Nx)x$(Ny),  epsilon = $epsilon")
    println("T_end = $T_END")
    println("Target snapshot times: $targets_remaining")
    println("="^70)

    t_start = time()

    while T_END - t > 1e-10

        # ------------------------------------------------------------------
        # Time step: CFL based on max advection speed
        # ------------------------------------------------------------------
        umax = max(maximum(abs.(ux)), maximum(abs.(uy)), 1e-8)
        dt   = C_CFL * min(dx, dy) / umax

        # If a target snapshot time is within reach, snap dt to hit it exactly
        if !isempty(targets_remaining) && t + dt >= targets_remaining[1] - 1e-10
            dt = targets_remaining[1] - t
        end
        dt = min(dt, T_END - t)
        dt = max(dt, 1e-12)

        # ------------------------------------------------------------------
        # Entropy viscosity
        # ------------------------------------------------------------------
        lam_diff = Lam_diff(rho, ux, uy)
        lam_max  = max(lam_max, lam_diff)
        lam_min  = min(lam_min, lam_diff)

        # ------------------------------------------------------------------
        # Sparse factors
        # ------------------------------------------------------------------
        A_sp  = Id_2D .- lam_diff*dt*(dx .* Ax_2D .+ dy .* Ay_2D)
        F_sub = lu(A_sp)

        alpha  = (dt/epsilon)^2 * pdrho0
        A2_sp  = A_sp * A_sp
        C_sp   = dropzeros(A2_sp .- alpha .* Lap_2D)
        F_main = lu(C_sp)

        # ------------------------------------------------------------------
        # Density update
        # ------------------------------------------------------------------
        rho_hat = rho .+ Adv_mass(F_sub, rho, ux, uy, dt) .+
                          Diff_momadv(F_sub, rho, ux, uy, dt)
        rhs_rho = A_sp * vec(rho_hat)
        rho_new = reshape(F_main \ rhs_rho, Nx, Ny)

        # ------------------------------------------------------------------
        # Momentum update
        # ------------------------------------------------------------------
        rhoux_hat = rho.*ux .+ Adv_mom_x(rho, ux, uy, dt) .+ Grad_p_x(rho_new, pdrho0, dt)
        rhoux_new = reshape(F_sub \ vec(rhoux_hat), Nx, Ny)

        rhouy_hat = rho.*uy .+ Adv_mom_y(rho, ux, uy, dt) .+ Grad_p_y(rho_new, pdrho0, dt)
        rhouy_new = reshape(F_sub \ vec(rhouy_hat), Nx, Ny)

        rho .= rho_new
        ux  .= rhoux_new ./ rho
        uy  .= rhouy_new ./ rho

        t     += dt
        count += 1

        # ------------------------------------------------------------------
        # Energy save (every step)
        # ------------------------------------------------------------------
        ke = dx*dy * 0.5 * sum(rho .* (ux.^2 .+ uy.^2))
        pe = potential_energy(rho)
        push!(time_arr, t)
        push!(KE_arr,   ke)
        push!(PE_arr,   pe)

        # ------------------------------------------------------------------
        # Snapshot save at target times
        # ------------------------------------------------------------------
        if !isempty(targets_remaining) && abs(t - targets_remaining[1]) < 1e-10
            save_snapshot!(t, rho, ux, uy)
            popfirst!(targets_remaining)
        end

        # ------------------------------------------------------------------
        # Progress
        # ------------------------------------------------------------------
        if count % 200 == 0
            elapsed   = time() - t_start
            est_total = t > 0 ? elapsed / t * T_END : 0.0
            @printf("step %6d  t=%.4f  dt=%.2e  lam=%.3f  elapsed=%.1fs  ETA=%.1fs\n",
                    count, t, dt, lam_diff, elapsed, est_total - elapsed)
        end
    end

    # Final snapshot (in case T_END was not a target time)
    save_snapshot!(t, rho, ux, uy)

    elapsed = time() - t_start
    println("\n", "="^70)
    @printf("Done. steps=%d  t_final=%.5f  wall=%.1fs\n", count, t, elapsed)
    @printf("lam: min=%.4f  max=%.4f\n", lam_min, lam_max)
    @printf("Energy snapshots: %d   Field snapshots: %d  ->  %s\n",
            length(time_arr), snap_count, HDF5_FILE)

    return rho, ux, uy, time_arr, KE_arr, PE_arr
end

# -----------------------------------------------------------------------
# Run
# -----------------------------------------------------------------------
rho, ux, uy, time_arr, KE_arr, PE_arr = run_simulation()

# Save energy arrays for Python plotting script
using DelimitedFiles
writedlm("CE_energy_eps$(epsilon).txt", hcat(time_arr, KE_arr, PE_arr))
println("Energy data saved to CE_energy_eps$(epsilon).txt")

# -----------------------------------------------------------------------
# Produce publication-quality figures matching the style of arXiv:2511.19679
# -----------------------------------------------------------------------
println("\nGenerating figures...")

using Plots.PlotMeasures
gr()

# ── Style constants ───────────────────────────────────────────────────────
const LW       = 1.5               # line width
const FS       = 14                # axis label / title font size
const LS       = 12                # legend font size
const PW       = 500               # figure width  (px)
const PH       = 420               # figure height (px)
const TOLS     = 1e-3              # snapshot time matching tolerance
# Three snapshot times: black, blue, red (as in the paper)
const T_COLORS = [:black, :blue, :red]
const T_STYLES = [:solid, :dash, :dot]
const plot_targets = [0.1, 0.25, 0.45]   # use [0.05] for epsilon=1e-4

nearest(times, t) = argmin(abs.(times .- t))

# Common keyword bundle — generous margins to prevent text clipping
function kw(; extra...)
    return (
        tickfontsize   = FS - 2,
        guidefontsize  = FS,
        legendfontsize = LS,
        framestyle     = :box,
        grid           = false,
        left_margin    = 12mm,
        right_margin   = 8mm,
        bottom_margin  = 10mm,
        top_margin     = 6mm,
        size           = (PW, PH),
        extra...
    )
end

fid        = h5open(HDF5_FILE, "r")
snap_times = read(fid["snap_times"])
x          = read(fid["x"])
y          = read(fid["y"])

TE_arr = KE_arr .+ PE_arr
eps_str = replace("$(epsilon)", "." => "_")   # e.g. "1_0" or "0_0001"

# =========================================================================
# Figure E1 – Total energy vs time
# =========================================================================
fig_te = plot(time_arr, TE_arr;
              xlabel = L"t", ylabel = L"TE",
              lw = LW, color = :black, legend = false,
              kw()...)
savefig(fig_te, "CE_TE_eps$(eps_str).pdf")
println("Saved: CE_TE_eps$(eps_str).pdf")

# =========================================================================
# Figure E2 – Kinetic energy vs time
# =========================================================================
fig_ke = plot(time_arr, KE_arr;
              xlabel = L"t", ylabel = L"KE",
              lw = LW, color = :black, legend = false,
              kw()...)
savefig(fig_ke, "CE_KE_eps$(eps_str).pdf")
println("Saved: CE_KE_eps$(eps_str).pdf")

# =========================================================================
# Figure E3 – Potential energy vs time
# =========================================================================
fig_pe = plot(time_arr, PE_arr;
              xlabel = L"t", ylabel = L"PE",
              lw = LW, color = :black, legend = false,
              kw()...)
savefig(fig_pe, "CE_PE_eps$(eps_str).pdf")
println("Saved: CE_PE_eps$(eps_str).pdf")

# =========================================================================
# Figure C – 1-D density cut along y = 0, all three times overlaid
# =========================================================================
jmid  = argmin(abs.(y))
fig_c = plot(; xlabel = L"x", ylabel = "Density", kw()...)
for (k, Ttarget) in enumerate(plot_targets)
    idx = nearest(snap_times, Ttarget)
    abs(snap_times[idx] - Ttarget) > TOLS && continue
    rho_cut = read(fid["rho"])[:, jmid, idx]
    tval    = @sprintf("%.2f", snap_times[idx])
    plot!(fig_c, x, rho_cut;
          lw = LW, color = T_COLORS[k], linestyle = T_STYLES[k],
          label = "t = $(tval)")
end
savefig(fig_c, "CE_den_1Dcut_eps$(eps_str).pdf")
println("Saved: CE_den_1Dcut_eps$(eps_str).pdf")

# =========================================================================
# Figure R – 1-D radial velocity along y = 0, x >= 0, all three times
# =========================================================================
imid  = argmin(abs.(x))
r_cut = x[imid:end]

fig_r = plot(; xlabel = L"r", ylabel = "Radial velocity", kw()...)
for (k, Ttarget) in enumerate(plot_targets)
    idx = nearest(snap_times, Ttarget)
    abs(snap_times[idx] - Ttarget) > TOLS && continue
    ux_k = read(fid["ux"])[:,:,idx]
    uy_k = read(fid["uy"])[:,:,idx]
    ur_k = zeros(Nx, Ny)
    for jj in 1:Ny, ii in 1:Nx
        r = sqrt(x[ii]^2 + y[jj]^2)
        if r > 1e-15
            ur_k[ii,jj] = ux_k[ii,jj]*x[ii]/r + uy_k[ii,jj]*y[jj]/r
        end
    end
    ur_cut = ur_k[imid:end, jmid]
    tval   = @sprintf("%.2f", snap_times[idx])
    plot!(fig_r, r_cut, ur_cut;
          lw = LW, color = T_COLORS[k], linestyle = T_STYLES[k],
          label = "t = $(tval)")
end
savefig(fig_r, "CE_radvel_eps$(eps_str).pdf")
println("Saved: CE_radvel_eps$(eps_str).pdf")

close(fid)
println("\nAll figures saved.")

# =========================================================================
# MESH REFINEMENT COMPARISON  (N=100 vs N=1000)
# Run this block after you have produced both HDF5 files:
#   cylindrical_explosion_eps1.0.h5        (N=100  run)
#   cylindrical_explosion_eps1.0_N1000.h5  (N=1000 run)
#
# The N=1000 run uses the same code with N=1000 at the top, and the HDF5
# file renamed before running the N=100 simulation.
#
# This block produces one comparison figure per snapshot time per quantity.
# =========================================================================

# Runs only if both HDF5 files are available.

file_coarse = "cylindrical_explosion_eps1.0.h5"
file_fine   = "cylindrical_explosion_eps1.0_N1000.h5"

if isfile(file_coarse) && isfile(file_fine)
    fid_c = h5open(file_coarse, "r")
    fid_f = h5open(file_fine,   "r")

    times_c = read(fid_c["snap_times"])
    times_f = read(fid_f["snap_times"])
    x_c     = read(fid_c["x"])
    x_f     = read(fid_f["x"])
    y_c     = read(fid_c["y"])
    y_f     = read(fid_f["y"])

    jmid_c  = argmin(abs.(y_c))
    jmid_f  = argmin(abs.(y_f))
    imid_c  = argmin(abs.(x_c))
    imid_f  = argmin(abs.(x_f))

    for Ttarget in [0.1, 0.25, 0.45]
        idx_c = argmin(abs.(times_c .- Ttarget))
        idx_f = argmin(abs.(times_f .- Ttarget))
        abs(times_c[idx_c] - Ttarget) > TOLS && continue
        abs(times_f[idx_f] - Ttarget) > TOLS && continue

        # ── Density cut ───────────────────────────────────────────────────
        rho_c = read(fid_c["rho"])[:, jmid_c, idx_c]
        rho_f = read(fid_f["rho"])[:, jmid_f, idx_f]
        tval  = @sprintf("%.2f", Ttarget)

        fig_cmp_rho = plot(; xlabel = L"x", ylabel = "Density", kw()...)
        plot!(fig_cmp_rho, x_f, rho_f;
              lw = LW, color = :red,   linestyle = :solid,
              label = L"N_x = 1000")
        plot!(fig_cmp_rho, x_c, rho_c;
              lw = LW, color = :blue,  linestyle = :dashdot,
              label = L"N_x = 100")
        fname = "CE_den_cmp_t$(replace(tval, '.' => 'p')).pdf"
        savefig(fig_cmp_rho, fname)
        println("Saved: $fname")

        # ── Radial velocity cut ───────────────────────────────────────────
        ux_c = read(fid_c["ux"])[:,:,idx_c];  uy_c = read(fid_c["uy"])[:,:,idx_c]
        ux_f = read(fid_f["ux"])[:,:,idx_f];  uy_f = read(fid_f["uy"])[:,:,idx_f]

        ur_c = zeros(length(x_c), length(y_c))
        for jj in axes(ur_c,2), ii in axes(ur_c,1)
            r = sqrt(x_c[ii]^2 + y_c[jj]^2)
            r > 1e-15 && (ur_c[ii,jj] = ux_c[ii,jj]*x_c[ii]/r + uy_c[ii,jj]*y_c[jj]/r)
        end
        ur_f = zeros(length(x_f), length(y_f))
        for jj in axes(ur_f,2), ii in axes(ur_f,1)
            r = sqrt(x_f[ii]^2 + y_f[jj]^2)
            r > 1e-15 && (ur_f[ii,jj] = ux_f[ii,jj]*x_f[ii]/r + uy_f[ii,jj]*y_f[jj]/r)
        end

        fig_cmp_ur = plot(; xlabel = L"r", ylabel = "Radial velocity", kw()...)
        plot!(fig_cmp_ur, x_f[imid_f:end], ur_f[imid_f:end, jmid_f];
              lw = LW, color = :red,  linestyle = :solid,   label = L"N_x = 1000")
        plot!(fig_cmp_ur, x_c[imid_c:end], ur_c[imid_c:end, jmid_c];
              lw = LW, color = :blue, linestyle = :dashdot,  label = L"N_x = 100")
        fname = "CE_radvel_cmp_t$(replace(tval, '.' => 'p')).pdf"
        savefig(fig_cmp_ur, fname)
        println("Saved: $fname")
    end

    close(fid_c)
    close(fid_f)
end
