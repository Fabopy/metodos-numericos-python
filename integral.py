import numpy as np
from scipy import integrate 
from scipy.integrate import romb


def trapecio(X, Y):
    n = X.size
    a = np.min(X) ; b = np.max(X)
    if n == float(1):
        return (b-a)*Y[0]
    h = (b - a)/(n - 1)
    I = h/2*(Y[0] + Y[n - 1])
    for i in range(1, n - 1, 1):
        I += h*Y[i]
        
    return I

def simpson13(X, Y):
    n = X.size
    a = np.min(X) ; b = np.max(X)
    h = (b - a)/(n - 1)
    if (n - 1) % 2 != 0:
        raise ValueError(f'Se necesita un número par de segmentos o número impar de puntos: {n}')
    I = h/3*(Y[0] + Y[-1])
    for i in range(1, n - 1, 1):
        if i % 2 == 0:
            I += h/3*2*Y[i]
        else:
            I += h/3*4*Y[i]
    
    return I

def Richardson(X, Y):
    #Para h1
    X1 = X[::2]
    Y1 = Y[::2]
    
    #Para h2
    X2 = X
    Y2 = Y
    
    I1 = trapecio(X1, Y1)
    I2 = trapecio(X2, Y2)
    Im = 4/3*I2 - 1/3*I1
    
    return 16/15*Im - 1/15*I2

def romberg(X, Y):
    #Para h1
    X1 = X[::2]
    Y1 = Y[::2]
    
    #Para h2
    X2 = X
    Y2 = Y
    
    def Ik(Im, Il, k):
        return (4**(k - 1)*Im - Il)/(4**(k - 1) - 1)
    
    k = 2
    j = 0
    es = 1e-14
    ea = 100
    Il = trapecio(X1, Y1)
    Im = trapecio(X2, Y2)
    jmax = 100
    
    while es < ea and j < jmax:
        Ij = Ik(Im, Il, k)
        ea = np.abs((Ij - Im)/Ij*100)
        Il = Im
        Im = Ij
        j += 1
        k += 1
    
    return Ij
        
        
fx = lambda x : 0.2 + 25*x - 200*x**2 + 675*x**3 - 900*x**4 + 400*x**5
a = 0 ; b = 0.8
x = np.linspace(a, b, 4 + 1)    
y = fx(x)
#VALOR REAL
I, _ = integrate.quad(fx, a, b)

trap = trapecio(x, y)
richard = Richardson(x, y)
rombergg = romberg(x, y)
print(rombergg)

print(f'{"Trapecio":^12}{"Richardson":^12}{"Real":^12}{"Error":^12}\n')
print(f'{trap:^12.4f}{richard:^12.6f}{I:^12.4f}{(I - richard)/I*100:^12.4f}')







 
    