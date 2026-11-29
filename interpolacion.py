import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

        
        
def _lagrange(x, X, Y, n = None):
    if n is None:
        n = 1
    else:
        n = n
    
    fn = 0 #sumatoria
    for i in range(0, n + 1, 1):
        Li = 1 #productorio
        j = 0
        for j in range(0, n + 1, 1):
            if i == j:
                continue
            Li *= (x - X[j])/(X[i] - X[j])
        fn += Li*Y[i]
        
    return fn

def poly(x, X, Y, n = None):
    if n is None:
        n = 1
    else:
        n = n
        
    X = np.asarray(X, dtype = float)
    Y = np.asarray(Y, dtype = float)
        
    if X.size != Y.size:
        raise ValueError(f'El tamaño de los datos no coinciden: X = ({X.size}, 1), Y = ({Y.size}, 1)')
        
    m = X.size #10 puntos en mi ejemplo y n = 1
    P = np.full(x.shape, np.nan)
    for i in range(0, m - 1, 1): 
        mascara = (x >= X[i]) & (x < X[i + 1])
        
        inicio = min(i, m - n - 1)
        
        if i == m - 2:
            mascara = (x >= X[i]) & (x <= X[i + 1])

        XI = X[inicio:inicio + n + 1]
        YI = Y[inicio:inicio + n + 1]

        # Guardamos cada resultado en la posición que le corresponde
        P[mascara] = _lagrange(x[mascara], XI, YI, n=n)
        
    return P.flatten()
    
    
            
    
# fx = lambda x : np.exp(-x)*x
# X = np.linspace(0, 5, 10)
# Y = fx(X)
# xdense = np.linspace(0, 5, 100)

# P = poly(xdense, X, Y, 3)
# Ppoly = interp1d(X, Y, kind = 'cubic')

# fig = plt.figure(figsize = (14, 7), dpi = 140)
# plt.grid()

# plt.scatter(X, Y)
# plt.plot(xdense, P, label = 'Lagrange')
# plt.scatter(xdense, Ppoly(xdense), color = 'orange', label = 'interp1d')

# plt.legend()
