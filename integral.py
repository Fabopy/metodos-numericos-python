import numpy as np
from scipy import integrate 

def lagrange(x, X, Y, n):
    X = np.asarray(X, dtype = float)
    Y = np.asarray(Y, dtype = float)
    if X.size != Y.size:
        raise ValueError(f'El tamaño de los datos no coinciden: X = ({X.size}, 1), Y = ({Y.size}, 1)')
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

f = lambda x : np.log(x)
X = [1, 4, 6]
Y = f(X)
x = 2

f1 = lagrange(2, X, Y, 2)
 
    