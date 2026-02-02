def parameters_2D():
    N= 20
    Nx, Ny = N, N
    dx, dy = 1 / (Nx), 1 / (Ny)
    x = [0+i*dx for i in range(0,Nx)]
    y = [0+i*dy for i in range(0,Ny)]
    epsilon=1*10**(-1)
    kappa=1
    gamma=1.4
    return Nx,Ny,dx,dy,x,y,epsilon,kappa,gamma

def parameters_1D():
    N= 20
    Nx = N
    dx = 1 / (Nx)
    x = [0+i*dx for i in range(0,Nx)]
    epsilon=1*10**(-1)
    kappa=1
    gamma=1.4
    return Nx,dx,x,epsilon,kappa,gamma