#%%
import numpy as np
import matplotlib.pyplot as plt
from scipy.differentiate import derivative


def d_func4(y, i, h):
    '''
    Derivada primera de orden 4
    '''
    return (-y[i + 2] + 8*y[i + 1] - 8*y[i - 1] + y[i - 2])/(12*h)

def d_func2(y, i, h):
    '''
    Derivada primera de orden 2
    '''
    return (y[i + 1] - y[i - 1])/(2*h)


def d_funcInterpolacion(x, y, i, I):
    '''
    Se sigue la siguiente fórmula:
        a = x_{i - 1}
        b = x_i
        c = x_{i + 1}
        
        f'(x) = f(a) * (2*x - b - c) / [(a - b)*(a - c)] + f(b) * (2*x - a - c) / [(b - a)*(b - c)] + f(c)*(2*x - a - b)/[(c - a)*(c - b)]
    '''
    a, b, c = I
    A = (2*x[i] - b - c)/((a - b)*(a - c))
    B = (2*x[i] - a - c)/((b - a)*(b - c))
    C = (2*x[i] - a - b)/((c - a)*(c - b))
    
    return y[i - 1] * A + y[i] * B + y[i+1] * C




#Diferencias finitas centradas
def derO4(x, y):
    n = x.size
    f = np.array([])
    h = x[1] - x[0]
    for i in range(2, n - 2, 1):
        D = d_func4(y, i, h)
        f = np.append(f, D)
        
    malla = x[2:-2]
    
    return malla, f

def derO2(x, y):
    n = x.size
    f = np.array([])
    h = x[1] - x[0]
    for i in range(1, n - 1, 1):
        D = d_func2(y, i, h)
        f = np.append(f, D)
        
    malla = x[1:-1]
    
    return malla, f
    
def derInterpolacion(x, y):
    n = x.size
    f = np.array([])
    for i in range(1, n - 1, 1):
        I = (x[i - 1], x[i], x[i + 1])
        D = d_funcInterpolacion(x, y, i, I)
        f = np.append(f, D)
        
    malla = x[1:-1]
    
    return malla, f


if __name__ == '__main__':

    alpha = np.arange(-6, 20, 2)
    Cl = np.array([-0.425, -0.212, 0.002, 0.218, 0.435, 0.651, 0.862, 1.061, 1.232, 1.371, 1.435, 1.352, 1.193])

    #Determinamos la pendiente
    diff4 = derO4(alpha, Cl)
    diff2 = derO2(alpha, Cl)
    diffinter = derInterpolacion(alpha, Cl)

    fig = plt.figure(figsize = (14, 7), dpi = 180)
    plt.grid(linestyle = '--')
    plt.plot(alpha, Cl, label = r'$C_l$')
    plt.plot(diff4[0], diff4[1])
    plt.plot(diff2[0], diff2[1])
    plt.plot(diffinter[0], diffinter[1])

    plt.legend()