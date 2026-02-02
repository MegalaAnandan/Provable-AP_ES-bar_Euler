import numpy as np
import math as m

def solve_2D(Nx,Ny,dx,dy,epsilon,kappa,gamma,rho,ux,uy,p,U,Gx,Gy,rho0, p0, pdrho0, T):
    t=0

    #Space discretisation matrices
    inv_dx = 1 / dx
    inv_dx2 = 1 / (dx**2)
    inv_2dx = 1 / (2 * dx)

    Lap_1 = np.zeros((Nx, Nx))
    np.fill_diagonal(Lap_1, -2 * inv_dx2)
    np.fill_diagonal(Lap_1[1:], inv_dx2)
    np.fill_diagonal(Lap_1[:, 1:], inv_dx2)
    Lap_1[0, -1] = inv_dx2
    Lap_1[-1, 0] = inv_dx2

    Lap_2=[[0 for j in range(0,Nx)]for i in range(0,Nx)]
    for i in range(0,Nx):
        Lap_2[i][i]=-2
        if i!=0 and i!=1:
            Lap_2[i][i-2] = 1
        if i!=Nx-1 and i!=Nx-2:
            Lap_2[i][i+2] = 1
    Lap_2[0][Nx-2]=1
    Lap_2[1][Nx-1]=1
    Lap_2[Nx-2][0]=1
    Lap_2[Nx-1][1]=1
    Lap_2=[[(1/(4*dx**2))*Lap_2[i][j] for j in range(0,Nx)]for i in range(0,Nx)]

    Cen = np.zeros((Nx, Nx))
    np.fill_diagonal(Cen[1:], -inv_2dx)
    np.fill_diagonal(Cen[:, 1:], inv_2dx)
    Cen[-1, 0] = inv_2dx
    Cen[0, -1] = -inv_2dx

    Idty = np.eye((Nx) * (Ny))

    Ax = np.zeros(((Nx) * (Ny), (Nx) * (Ny)))
    for i in range(0,(Nx)*(Ny)):
        Ax[i][i]=-2*inv_dx2
        if i%(Nx)!=0:
            Ax[i][i-1]=1*inv_dx2
        else:
            Ax[i][i+(Nx-1)]=1*inv_dx2
        if i%(Nx)!=Nx-1:
            Ax[i][i+1]=1*inv_dx2
        else:
            Ax[i][i-(Nx-1)]=1*inv_dx2

    Ay = np.zeros(((Nx) * (Ny), (Nx) * (Ny)))
    for i in range(0,(Nx)*(Ny)):
        Ay[i][i]=-2*inv_dx2
        if i>=(Nx):
            Ay[i][i-(Nx)]=1*inv_dx2
        else:
            Ay[i][(((Nx)**2)-1)-((Nx-1)-i)]=1*inv_dx2
        if i<=(((Nx)**2)-(Nx))-1:
            Ay[i][i+(Nx)]=1*inv_dx2
        else:
            Ay[i][i-(((Nx)**2)-(Nx))]=1*inv_dx2

    Lap = [[Ax[i][j]+Ay[i][j] for j in range(0,(Nx)*(Ny))]for i in range(0,(Nx)*(Ny))]

    ##########--------------------------------------------------------------------#############

    def Adv_mass(Inv_sub,rho,ux,uy):
        Mx = [[rho[i][j]*ux[i][j] for j in range(0,Ny)]for i in range(0,Nx)]
        Mx = np.dot(Cen,Mx)
        
        My = [[rho[j][i]*uy[j][i] for j in range(0,Ny)]for i in range(0,Nx)]
        My = np.dot(Cen,My)
        
        M = [[Mx[i][j]+My[j][i] for j in range(0,Ny)]for i in range(0,Nx)]
        M = [M[i][j] for j in range(len(M[0])) for i in range(len(M))] #Each column corresponds to a fixed value of y
        M = np.dot(Inv_sub,M)
        M = [-dt*M[i] for i in range(0,(Nx)*(Ny))]
        M = np.reshape(M,(Nx,Ny),'F')
        return M

    def Diff_momadv(Inv_sub,rho,ux,uy):
        Mxx = [[rho[i][j]*ux[i][j]*ux[i][j] for j in range(0,Ny)]for i in range(0,Nx)]
        Mxx = np.dot(Lap_2,Mxx)

        Myy = [[rho[j][i]*uy[j][i]*uy[j][i] for j in range(0,Ny)]for i in range(0,Nx)]
        Myy = np.dot(Lap_2,Myy)

        Mxy = [[rho[j][i]*ux[j][i]*uy[j][i] for j in range(0,Ny)]for i in range(0,Nx)]
        Mxy = np.dot(Cen,Mxy)
        Mxy = [[Mxy[j][i] for j in range(0,Ny)]for i in range(0,Nx)]
        Mxy = np.dot(Cen,Mxy)

        Myx = [[rho[i][j]*uy[i][j]*ux[i][j] for j in range(0,Ny)]for i in range(0,Nx)]
        Myx = np.dot(Cen,Myx)
        Myx = [[Myx[j][i] for j in range(0,Ny)]for i in range(0,Nx)]
        Myx = np.dot(Cen,Myx)

        M = [[Mxx[i][j]+Mxy[i][j]+Myx[j][i]+Myy[j][i] for j in range(0,Ny)]for i in range(0,Nx)]
        M = [M[i][j] for j in range(len(M[0])) for i in range(len(M))]
        M = np.dot(Inv_sub,M)
        M = [(dt**2)*M[i] for i in range(0,(Nx)*(Ny))]
        M = np.reshape(M,(Nx,Ny),'F')
        return M

    def Adv_mom_x(rho,ux,uy):
        Mx = [[rho[i][j]*ux[i][j]*ux[i][j] for j in range(0,Ny)]for i in range(0,Nx)]
        Mx = np.dot(Cen,Mx)
        Mx = [[-dt*Mx[i][j] for j in range(0,Ny)]for i in range(0,Nx)]

        My = [[rho[j][i]*ux[j][i]*uy[j][i] for j in range(0,Ny)]for i in range(0,Nx)]
        My = np.dot(Cen,My)
        My = [[-dt*My[j][i] for j in range(0,Ny)]for i in range(0,Nx)]

        M = [[Mx[i][j]+My[i][j] for j in range(0,Ny)]for i in range(0,Nx)]
        return M

    def Grad_p_x(rho):
        M = [[rho[i][j] for j in range(0,Ny)]for i in range(0,Nx)]
        M = np.dot(Cen,M)
        M = [[-(dt/epsilon**2)*pdrho0*M[i][j] for j in range(0,Ny)]for i in range(0,Nx)]
        return M

    def Adv_mom_y(rho,ux,uy):
        Mx = [[rho[i][j]*uy[i][j]*ux[i][j] for j in range(0,Ny)]for i in range(0,Nx)]
        Mx = np.dot(Cen,Mx)
        Mx = [[-dt*Mx[i][j] for j in range(0,Ny)]for i in range(0,Nx)]

        My = [[rho[j][i]*uy[j][i]*uy[j][i] for j in range(0,Ny)]for i in range(0,Nx)]
        My = np.dot(Cen,My)
        My = [[-dt*My[j][i] for j in range(0,Ny)]for i in range(0,Nx)]

        M = [[Mx[i][j]+My[i][j] for j in range(0,Ny)]for i in range(0,Nx)]
        return M

    def Grad_p_y(rho):
        M = [[rho[j][i] for j in range(0,Ny)]for i in range(0,Nx)]
        M = np.dot(Cen,M)
        M = [[-(dt/epsilon**2)*pdrho0*M[j][i] for j in range(0,Ny)]for i in range(0,Nx)]
        return M


    ##########--------------------------------------------------------------------#############

    lam_diff = 1
    time = []
    KE = []
    PE = []
    count = 0

    while T-t>10**(-5):

        C=0.1
        lam=max(np.max(np.abs(ux[:][:])), np.max(np.abs(uy[:][:])), C)
        dt = C * min(dx, dy) / lam

        A = [[Idty[i][j] - lam_diff*dt*(dx*Ax[i][j]+dy*Ay[i][j]) for j in range(0,(Nx)*(Ny))]for i in range(0,(Nx)*(Ny))]
        Inv_sub = np.linalg.inv(A)
        interm = np.dot(Inv_sub,Lap)
        B = [[A[i][j] - ((dt/epsilon)**2)*pdrho0*interm[i][j] for j in range(0,(Nx)*(Ny))]for i in range(0,(Nx)*(Ny))]
        Inv_main = np.linalg.inv(B)

        adv_mass = Adv_mass(Inv_sub,rho,ux,uy)
        diff_momadv = Diff_momadv(Inv_sub,rho,ux,uy)
        rho_hat = [[rho[i][j] + adv_mass[i][j] + diff_momadv[i][j] for j in range(0,Ny)]for i in range(0,Nx)]
        rho_hat = [rho_hat[i][j] for j in range(len(rho_hat[0])) for i in range(len(rho_hat))]
        rho_new = np.dot(Inv_main,rho_hat)
        rho_new = np.reshape(rho_new,(Nx,Ny),'F')

        adv_mom_x = Adv_mom_x(rho,ux,uy)
        grad_p_x = Grad_p_x(rho_new)
        rhoux_hat = [[rho[i][j]*ux[i][j] + adv_mom_x[i][j] + grad_p_x[i][j] for j in range(0,Ny)]for i in range(0,Nx)]
        rhoux_hat = [rhoux_hat[i][j] for j in range(len(rhoux_hat[0])) for i in range(len(rhoux_hat))]
        rhoux_new = np.dot(Inv_sub,rhoux_hat)
        rhoux_new = np.reshape(rhoux_new,(Nx,Ny),'F')

        adv_mom_y = Adv_mom_y(rho,ux,uy)
        grad_p_y = Grad_p_y(rho_new)
        rhouy_hat = [[rho[i][j]*uy[i][j] + adv_mom_y[i][j] + grad_p_y[i][j] for j in range(0,Ny)]for i in range(0,Nx)]
        rhouy_hat = [rhouy_hat[i][j] for j in range(len(rhouy_hat[0])) for i in range(len(rhouy_hat))]
        rhouy_new = np.dot(Inv_sub,rhouy_hat)
        rhouy_new = np.reshape(rhouy_new,(Nx,Ny),'F')

        rho = [[rho_new[i][j] for j in range(0,Ny)]for i in range(0,Nx)]
        ux = [[rhoux_new[i][j]/rho[i][j] for j in range(0,Ny)]for i in range(0,Nx)]
        uy = [[rhouy_new[i][j]/rho[i][j] for j in range(0,Ny)]for i in range(0,Nx)]

        ke = 0
        pe = 0
        for i in range(0,Nx):
            for j in range(0,Ny):
                ke = ke + dx*0.5*rho[i][j]*(ux[i][j]**2+uy[i][j]**2)
                pe = pe + dx*kappa*(rho[i][j]**gamma)/((epsilon**2)*(gamma-1))
        KE.append(ke)
        PE.append(pe)

        t = t+dt
        count = count+1
        print(count)
        time.append(t)
    TE = [KE[k] + PE[k] for k in range(0,len(time))]
    return time,rho,ux,uy,PE,KE,TE

def solve_1D(Nx,dx,epsilon,kappa,gamma,rho,u,p,U,Gx,rho0, p0, pdrho0, T):
    t = 0

    #Space discretisation matrices
    Idty=[[0 for j in range(0,Nx)]for i in range(0,Nx)]
    for i in range(0,Nx):
        Idty[i][i]=1

    Lap_1=[[0 for j in range(0,Nx)]for i in range(0,Nx)]
    for i in range(0,Nx):
        Lap_1[i][i]=-2
        if i!=0:
            Lap_1[i][i-1]=1
        if i!=Nx-1:
            Lap_1[i][i+1]=1
    Lap_1[0][Nx-1]=1
    Lap_1[Nx-1][0]=1
    Lap_1=[[(1/dx**2)*Lap_1[i][j] for j in range(0,Nx)]for i in range(0,Nx)]

    Lap_2=[[0 for j in range(0,Nx)]for i in range(0,Nx)]
    for i in range(0,Nx):
        Lap_2[i][i]=-2
        if i!=0 and i!=1:
            Lap_2[i][i-2] = 1
        if i!=Nx-1 and i!=Nx-2:
            Lap_2[i][i+2] = 1
    Lap_2[0][Nx-2]=1
    Lap_2[1][Nx-1]=1
    Lap_2[Nx-2][0]=1
    Lap_2[Nx-1][1]=1
    Lap_2=[[(1/(4*dx**2))*Lap_2[i][j] for j in range(0,Nx)]for i in range(0,Nx)]

    Cen=[[0 for j in range(0,Nx)]for i in range(0,Nx)]
    for i in range(0,Nx):
        Cen[i][i]=0
        if i!=0:
            Cen[i][i-1]=-1
        if i!=Nx-1:
            Cen[i][i+1]=1
    Cen[Nx-1][0]=1
    Cen[0][Nx-1]=-1
    Cen=[[(1/(2*dx))*Cen[i][j] for j in range(0,Nx)]for i in range(0,Nx)]

    ##########--------------------------------------------------------------------#############

    def Adv_mass(Inv_sub,rho,u):
        M = [rho[i]*u[i] for i in range(0,Nx)]
        M = np.dot(Cen,M)
        M = np.dot(Inv_sub,M)
        M = [-dt*M[i] for i in range(0,Nx)]
        return M

    def Diff_momadv(Inv_sub,rho,u):
        M = [rho[i]*u[i]*u[i] for i in range(0,Nx)]
        M = np.dot(Lap_2,M)
        M = np.dot(Inv_sub,M)
        M = [(dt**2)*M[i] for i in range(0,Nx)]
        return M

    def Adv_mom(rho,u):
        M = [rho[i]*u[i]*u[i] for i in range(0,Nx)]
        M = np.dot(Cen,M)
        M = [-dt*M[i] for i in range(0,Nx)]
        return M

    def Grad_p(rho):
        M = [rho[i] for i in range(0,Nx)]
        M = np.dot(Cen,M)
        M = [-(dt/epsilon**2)*pdrho0*M[i] for i in range(0,Nx)]
        return M

    ##########--------------------------------------------------------------------#############

    lam_diff = 1
    time = []
    KE = []
    PE = []
    count = 0

    while T-t>10**(-5):

        lam=0
        for k in range(0,Nx):
            if lam<abs(u[k]):
                lam=abs(u[k])
        C=0.5
        if lam<C:
            lam=1
        dt=C*dx/lam

        A = [[Idty[i][j] - lam_diff*dx*dt*Lap_1[i][j] for j in range(0,Nx)]for i in range(0,Nx)]
        Inv_sub = np.linalg.inv(A)
        interm = np.dot(Inv_sub,Lap_1)
        B = [[A[i][j] - ((dt/epsilon)**2)*pdrho0*interm[i][j] for j in range(0,Nx)]for i in range(0,Nx)]
        Inv_main = np.linalg.inv(B)

        adv_mass = Adv_mass(Inv_sub,rho,u)
        diff_momadv = Diff_momadv(Inv_sub,rho,u)
        rho_hat = [rho[i] + adv_mass[i] + diff_momadv[i] for i in range(0,Nx)]
        rho_new = np.dot(Inv_main,rho_hat)

        adv_mom = Adv_mom(rho,u)
        grad_p = Grad_p(rho_new)
        rhou_hat = [rho[i]*u[i] + adv_mom[i] + grad_p[i] for i in range(0,Nx)]
        rhou_new = np.dot(Inv_sub,rhou_hat)

        rho = [rho_new[i] for i in range(0,Nx)]
        u = [rhou_new[i]/rho[i] for i in range(0,Nx)]

        ke = 0
        pe = 0
        for k in range(0,Nx):
            ke = ke + dx*0.5*rho[k]*u[k]**2
            pe = pe + dx*kappa*(rho[k]**gamma)/((epsilon**2)*(gamma-1))
        KE.append(ke)
        PE.append(pe)

        t = t+dt
        count = count+1
        print(count)
        time.append(t)
    TE = [KE[k] + PE[k] for k in range(0,len(time))]
    return time,rho,u,PE,KE,TE