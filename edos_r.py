import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from Metodos_Chapra.edos import _fun_wrapped, _argumentos, RKF

def eulerIm(rhs, y0, t_eval, a):
    '''
    Parámetros
    ----------
    rhs : callable
        ecuación. Es necesario que como primer parámetro se pase la variable independiente (t, x, etcétera)
        
    y0 : lista o tupla
        condiciones iniciales.
        
    t_eval : ndarray
        malla de integración.
        
    a : float
        parte homogénea de la EDO


    Se considera el tipo de ecuación del estilo: f(t, y) = a*y(t) + q(t) 
    https://en.wikipedia.org/wiki/Backward_Euler_method
    
    
    Retorno
    -------
    X : ndarray
        solución a la ecuación o sistema de ecuaciones diferenciales.
    '''
    m, n, h = _argumentos(y0, t_eval)
    
    X = np.zeros((n, m)) ; X[:, 0] = y0
    
    for i, ti in enumerate(t_eval[1:]):
        yi = X[:, i]
        qt = _fun_wrapped(rhs, ti, yi) - a*yi
        X[:, i + 1] =  (yi + h*qt)/ (1 - a*h)
    
    return X

######################################################
'''
La fórmula del predictor es:
    y_{i + 1} = y_{i - 1} + 2hf(x_i, y_i)
    
    
Esto se obtiene de Newton-Cotes para n = 1

Utilizo la variable t como independiente. Para hacer una distinción cuándo usar y_{i - 1} y y_{i + 1} voy a seguir la siguiente regla:
    y_{i - 1} = yi_1
    y_{i + 1} = yi1
    
Si tiene un underscore (_) entonces se lee como "y sub i menos 1" y si no tiene nada se lee como "y sub más 1"

Si necesito j puntos por detrás del valor i, entonces yi_j.
'''
######################################################
def _predictor(f, ti, yi, yi_1, h):
    return yi_1 + _fun_wrapped(f, ti, yi)*2*h

def _corrector(f, ti, yi, ti1, yi1, h):
    return yi + (_fun_wrapped(f, ti, yi) + _fun_wrapped(f, ti1, yi1))/2 * h

def _error(yi, yi_1):
    '''
    Calcular el error proporciona una buena forma de ajustar el tamaño de paso, durante el proceso de cada cálculo (página 594)
    '''
    return np.abs((yi - yi_1)/yi)*100


def heunIm(rhs, y0, t_eval):
    '''
    Fórmula de integración abierta (método de punto medio)
    '''
    m, n, h = _argumentos(y0, t_eval)
    
    X = np.zeros((n, m)) ; X[:, 0] = y0
    
    #Tolerancia relativa
    atol = 1e-3
    
    #Máximas iteraciones
    imax = 100
    
    #Para usar Heun Implícito necesito y_{i - 1}, para eso utilizo el método RKF para calcular la solución después de y0. Entonces yi <- y1 y yi_1 <- y0
    y1 = RKF(rhs, y0, t_eval)[:, 1]
    X[:, 1] = y1
    
    for i, ti in enumerate(t_eval[1:-1], start = 1):
        yi_1 = y0
        yi = y1
        ti1 = t_eval[i + 1]
        yi10 = _predictor(rhs, ti, yi, yi_1, h)
        
        j = 0
        ea = np.full(n, 100)
        
        while atol < np.max(ea) and imax >= j:
            yj = _corrector(rhs, ti, yi, ti1, yi10, h)
            # yj = yj - (yj - yi10)/5 #Modificador del corrector
            ea = _error(yj, yi10)
            yi10 = yj
            j += 1
            
        X[:, i + 1] = yj
        
        y0 = y1
        y1 = yj
            
    return X
            


# def NC2(rhs, y0, t_eval):
    m, n, h = _argumentos(y0, t_eval)
    
    X = np.zeros((n, m)) ; X[:, 0] = y0
    
    def y(f, ti, ti_1, yi, yi_1, yi_2, p):
    # Esta fórmula la usa como predictor y no como corrector
        F0 = _fun_wrapped(f, ti, yi) #fi
        F1 = _fun_wrapped(f, ti_1, yi_1) #f_{i-1}
        return yi_2 + 3*p/2 * (F0 + F1) #y2 = y_{i-2}
    
    y1 = RKF(rhs, y0, t_eval)[:, 1]
    y2 = RKF(rhs, y0, t_eval)[:, 2]
    
    X[:, 1] = y1 ; X[:, 2] = y2
    
    #Tolerancia relativa
    atol = 1e-3
    
    #Máximas iteraciones
    imax = 100
    
    for i, ti in enumerate(t_eval[2:-1], start = 2):
        ti_1 = t_eval[i - 1]
        #yi = y2 yi_1 = y1 yi_-2 = y0
        yi = y2
        yi_1 = y1
        yi_2 = y0
        X[:, i + 1] = y(rhs, ti, ti_1, yi, yi_1, yi_2, h)
        y0 = y1
        y1 = y2
        y2 = X[:, i + 1]
        
    return X
            
    

def Milne(rhs, y0, t_eval):
    m, n, h = _argumentos(y0, t_eval)
    
    X = np.zeros((n, m)) ; X[:, 0] = y0
    puntos = RKF(rhs, y0, t_eval)
    y1 = puntos[:, 1] ; X[:, 1] = y1
    y2 = puntos[:, 2] ; X[:, 2] = y2
    
    fi = lambda ti, yi : _fun_wrapped(rhs, ti, yi)
    fi_1 = lambda ti_1, yi_1 : _fun_wrapped(rhs, ti_1, yi_1)
    fi_2 = lambda ti_2, yi_2 : _fun_wrapped(rhs, ti_2, yi_2)
    predictor = lambda h, yi_3 : yi_3 + 4*h/3*(2*fi - fi_1 + 2*fi_2)    
    



if __name__ == '__main__':
    DY_RIGIDA = lambda t, y : 4*np.exp(-0.8*t) - 0.5*np.sin(y)  
    # DY_RIGIDA = lambda t, y : -1000*y + 3000 - 2000*np.exp(-t)
    IVC = 0
    T0 = 0 ; TF = 10
    METODOS = ['BDF', 'LSODA']
    n = 100 ; TMALLA = np.linspace(T0, TF, n)
    a = 0.5

    SOLivp = solve_ivp(DY_RIGIDA, [T0, TF], [IVC], METODOS[0], TMALLA)
    # SOLeim = eulerIm(DY_RIGIDA, [IVC], TMALLA, a) #Acá gana el adaptativo por sobre RK4 aunque se densifique bastante la malla
    SOLhim = heunIm(DY_RIGIDA, [IVC], TMALLA)
    # SOLnc2 = NC2(DY_RIGIDA, [IVC], TMALLA)


    fig = plt.figure(figsize = (14, 7), dpi = 140)
    plt.grid()
    plt.plot(TMALLA, SOLivp.y.T, color = 'green', label = 'IVP')
    # plt.plot(TMALLA, SOLnc2[0], color = 'red', label = 'NC2')
    plt.scatter(TMALLA, SOLhim[0], color = 'blue', label = 'HeunImplicito', marker = '*')
    plt.legend()
    