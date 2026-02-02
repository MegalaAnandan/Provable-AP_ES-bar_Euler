from parameters import parameters_2D,parameters_1D 
from test_problems import problem_GV_2D,problem_TV_2D,problem_SPP_1D,problem_CAW_1D,problem_RP_1D
from solvers import solve_2D,solve_1D

#Two dimensional simulation
def run_2D():
    Nx,Ny,dx,dy,x,y,epsilon,kappa,gamma = parameters_2D()
    rho, ux, uy, p, U, Gx, Gy, rho0, p0, pdrho0, T = problem_GV_2D(x, y, Nx, Ny, kappa, gamma, epsilon) #problem_TV_2D 
    time,rho,ux,uy,PE,KE,TE = solve_2D(Nx,Ny,dx,dy,epsilon,kappa,gamma,rho,ux,uy,p,U,Gx,Gy,rho0, p0, pdrho0, T)
    return time,PE,KE,TE

#One dimensional simulation
def run_1D():
    Nx,dx,x,epsilon,kappa,gamma = parameters_1D()
    rho,u,p,U,Gx,rho0,p0,pdrho0,T = problem_SPP_1D(x, Nx, kappa, gamma, epsilon) #problem_CAW_1D,problem_RP_1D
    time,rho,u,PE,KE,TE = solve_1D(Nx,dx,epsilon,kappa,gamma,rho,u,p,U,Gx,rho0, p0, pdrho0, T)
    return time,PE,KE,TE

time,PE,KE,TE = run_1D() #run_2D()

import matplotlib.pyplot as plt
fig1 = plt.figure()
plt.plot(time,KE)
plt.xlabel('$t$',fontsize=15)
plt.ylabel('$KE$',fontsize=15)
plt.show()

fig2 = plt.figure()
plt.plot(time,PE)
plt.xlabel('$t$',fontsize=15)
plt.ylabel('$PE$',fontsize=15)
plt.show()

fig3 = plt.figure()
plt.plot(time,TE)
plt.xlabel('$t$',fontsize=15)
plt.ylabel('$TE$',fontsize=15)
plt.show()