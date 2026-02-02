import numpy as np
import math as m

#Gresho Vortex problem
def problem_GV_2D(x, y, Nx, Ny, kappa, gamma, epsilon):
    rho = np.zeros((Nx, Ny))
    ux = np.zeros_like(rho)
    uy = np.zeros_like(rho)
    p = np.zeros_like(rho)
    U = np.zeros((Nx, Ny, 3))
    Gx = np.zeros_like(U)
    Gy = np.zeros_like(U)

    rhoinf, uxinf, uyinf = 1, 0.1, 0
    pinf = kappa * (rhoinf) ** gamma
    x0, y0, R = 0.5, 0.5, 0.4

    X, Y = np.meshgrid(x, y, indexing='ij')
    r = np.sqrt((X - x0) ** 2 + (Y - y0) ** 2)

    # Vectorized calculations
    mask_inner = r < R / 2
    mask_outer = (r >= R / 2) & (r < R)
    mask_outside = r >= R

    utheta = np.zeros_like(r)
    utheta[mask_inner] = 2 * r[mask_inner] / R
    utheta[mask_outer] = 2 * (1 - r[mask_outer] / R)

    p[...][mask_inner] = pinf + (epsilon ** 2) * (2 * (r[mask_inner] / R) ** 2 + 2 - np.log(16))
    p[...][mask_outer] = pinf + (epsilon ** 2) * (2 * (r[mask_outer] / R) ** 2 - 8 * (r[mask_outer] / R) +
                                                        4 * np.log(r[mask_outer] / R) + 6)
    p[...][mask_outside] = pinf

    rho[...] = ( p[...] - pinf )/( gamma ) + rhoinf
    rho[...][mask_outside] = rhoinf

    mask = (r != 0) 

    ux[mask] = uxinf - (Y[mask] - y0) * utheta[mask] / r[mask]
    uy[mask] = (X[mask] - x0) * utheta[mask] / r[mask]

    ux[~mask] = uxinf
    uy[~mask] = 0
    
    U[..., 0] = rho[...]
    U[..., 1] = rho[...] * ux[...]
    U[..., 2] = rho[...] * uy[...]

    Gx[..., 0] = U[..., 1]
    Gx[..., 1] = rho[...] * ux[...] ** 2 + p[...]/(epsilon**2)
    Gx[..., 2] = rho[...] * ux[...] * uy[...]

    Gy[..., 0] = U[..., 2]
    Gy[..., 1] = Gx[..., 2]
    Gy[..., 2] = rho[...] * uy[...] ** 2 + p[...]/(epsilon**2)

    rho0, p0 = rhoinf, pinf
    pdrho0 = kappa * gamma * (rho0) ** (gamma - 1)

    T=(1*R*m.pi)

    return rho, ux, uy, p, U, Gx, Gy, rho0, p0, pdrho0, T

#Travelling Vortex problem
def problem_TV_2D(x, y, Nx, Ny, kappa, gamma, epsilon):
    rho = np.zeros((Nx, Ny))
    ux = np.zeros_like(rho)
    uy = np.zeros_like(rho)
    p = np.zeros_like(rho)
    U = np.zeros((Nx, Ny, 3))
    Gx = np.zeros_like(U)
    Gy = np.zeros_like(U)

    X, Y = np.meshgrid(x, y, indexing='ij')
    rc = 4 * np.pi * np.sqrt((X - 0.5)**2 + (Y - 0.5)**2)

    # Vectorized calculations
    k1 = (2 * np.cos(np.pi) + 2 * np.pi * np.sin(np.pi) +
            (1 / 8) * np.cos(2 * np.pi) + (1 / 4) * np.pi * np.sin(2 * np.pi) +
            (3 / 4) * (np.pi)**2)
    k2 = (2 * np.cos(rc) + 2 * rc * np.sin(rc) +
            (1 / 8) * np.cos(2 * rc) + (1 / 4) * rc * np.sin(2 * rc) +
            (3 / 4) * rc**2)
    Drc = np.where(rc < np.pi, 1, 0)

    rho[...] =  110 + ( (epsilon**2) * (1.5 / (4 * np.pi))**2) * Drc * (k2 - k1)
    ux[...] = 0.6 + 1.5 * (1 + np.cos(rc)) * Drc * (0.5 - Y)
    uy[...] = 0.0 + 1.5 * (1 + np.cos(rc)) * Drc * (X - 0.5)
    p[...] = kappa * (rho[...]) ** (gamma)

    U[..., 0] = rho[...]
    U[..., 1] = rho[...] * ux[...]
    U[..., 2] = rho[...] * uy[...]

    Gx[..., 0] = U[..., 1]
    Gx[..., 1] = rho[...] * ux[...] ** 2 + p[...]/(epsilon**2)
    Gx[..., 2] = rho[...] * ux[...] * uy[...]

    Gy[..., 0] = U[..., 2]
    Gy[..., 1] = Gx[..., 2]
    Gy[..., 2] = rho[...] * uy[...] ** 2 + p[...] /(epsilon**2)                          

    rho0 = 110
    p0 = kappa * (rho0) ** (gamma)
    pdrho0 = kappa * gamma * (rho0) ** (gamma - 1)

    T=1/0.6

    return rho, ux, uy, p, U, Gx, Gy, rho0, p0, pdrho0, T

#Standard Periodic Problem
def problem_SPP_1D(x, Nx, kappa, gamma, epsilon):
    rho=[0 for k in range(0,Nx)]
    u=[0 for k in range(0,Nx)]
    p=[0 for k in range(0,Nx)]
    U=[[0 for z in range(0,2)]for k in range(0,Nx)]
    Gx=[[0 for z in range(0,2)]for k in range(0,Nx)]
    for k in range(0,Nx):
        rho[k]=1+(epsilon**2)*(m.sin(2*m.pi*x[k]))
        u[k]=1+epsilon*m.sin(2*m.pi*x[k])
        p[k]=kappa*rho[k]**gamma
        U[k][0]=rho[k]
        U[k][1]=rho[k]*u[k]
        Gx[k][0]=rho[k]*u[k]
        Gx[k][1]=rho[k]*u[k]**2+p[k]/epsilon**2
    rho0=1
    p0=kappa*(rho0)**gamma
    pdrho0=kappa*gamma*(rho0)**(gamma-1)

    T=0.1

    return rho,u,p,U,Gx,rho0,p0,pdrho0,T

#Colliding Acoustic Waves problem
def problem_CAW_1D(x, Nx, kappa, gamma, epsilon):
    rho=[0 for k in range(0,Nx)]
    u=[0 for k in range(0,Nx)]
    p=[0 for k in range(0,Nx)]
    U=[[0 for z in range(0,2)]for k in range(0,Nx)]
    Gx=[[0 for z in range(0,2)]for k in range(0,Nx)]
    for k in range(0,Nx):
        rho[k]=0.955+0.5*(epsilon**1)*(1-m.cos(2*m.pi*x[k]))
        u[k]=-np.sign(x[k])*m.sqrt(gamma)*(1-m.cos(2*m.pi*x[k]))
        p[k]=kappa*rho[k]**gamma
        U[k][0]=rho[k]
        U[k][1]=rho[k]*u[k]
        Gx[k][0]=rho[k]*u[k]
        Gx[k][1]=rho[k]*u[k]**2+p[k]/epsilon**2
    rho0=0.955
    p0=kappa*(rho0)**gamma
    pdrho0=kappa*gamma*(rho0)**(gamma-1)

    T=0.08

    return rho,u,p,U,Gx,rho0,p0,pdrho0,T

#Riemann Problem
def problem_RP_1D(x, Nx, kappa, gamma, epsilon):
    rho=[0 for k in range(0,Nx)]
    u=[0 for k in range(0,Nx)]
    p=[0 for k in range(0,Nx)]
    U=[[0 for z in range(0,2)]for k in range(0,Nx)]
    Gx=[[0 for z in range(0,2)]for k in range(0,Nx)]
    for k in range(0,Nx):
        if x[k]<=0.2 or x[k]>=0.8:
            rho[k]=1
            u[k]=1-0.5*epsilon**2
        if x[k]>0.2 and x[k]<=0.3:
            rho[k]=1+epsilon**2
            u[k]=1/(1+epsilon**2)
        if x[k]>0.3 and x[k]<=0.7:
            rho[k]=1
            u[k]=1+0.5*epsilon**2
        if x[k]>0.7 and x[k]<=0.8:
            rho[k]=1-epsilon**2
            u[k]=1/(1-epsilon**2)
        p[k]=kappa*rho[k]**gamma
        U[k][0]=rho[k]
        U[k][1]=rho[k]*u[k]
        Gx[k][0]=rho[k]*u[k]
        Gx[k][1]=rho[k]*u[k]**2+p[k]/epsilon**2
    rho0=1
    p0=kappa*(rho0)**gamma
    pdrho0=kappa*gamma*(rho0)**(gamma-1)

    T=0.05

    return rho,u,p,U,Gx,rho0,p0,pdrho0,T



