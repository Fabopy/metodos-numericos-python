#%%
import numpy as np
from numpy import pi, sin, cos
from scipy.optimize import OptimizeResult
import matplotlib.pyplot as plt

class RootResult(OptimizeResult):
    xr : float
    ea : float
    i : float
    
def error(xu, xi):
    return np.abs((xu - xi)/xu)*100

class Cerrado:
    '''
    Clase para encontrar raíces mediante métodos cerrados. 
    
    Parámetros:
        func : función a encontrar la raíz
        xl : valor ínfimo del intervalo considerado
        xu : valor superior del intervalo considerado
    '''
    def __init__(self, func, xl, xu, es = None):
        self.f = func
        self.xl = xl
        self.xu = xu
        if es is not None:
            self.es = es
        else:
            self.es = 1e-7
            
                
    def biseccion(self):
        metodo = 'Bisección'
        if self.xl > self.xu:
            a = np.array([self.xu, self.xl])
            self.xu, self.xl = np.flip(a)
            

        ea = 100
        i = 0
        l = self.xl
        u = self.xu
        
        if self.f(l)*self.f(u) > 0:
            raise ValueError(f'El intervalo [{l}, {u}] no encierra a la raíz')
        
        while self.es < ea:
            xr = (l + u)/2
            p = self.f(l)*self.f(xr)
            if p > 0:
                l = xr
                xnew = (l + u)/2
            else:
                u = xr
                xnew = (l + u)/2
                
            ea = error(xnew, xr) 
            i += 1
        
        return RootResult(xr = xr, 
                          ea = ea,
                          i = i,
                          method = metodo)
    
    def regula_falsi(self):
        metodo = 'Falsa posición'
        if self.xl > self.xu:
            a = np.array([self.xu, self.xl])
            self.xu, self.xl = np.flip(a)
            
        g = lambda l, u : u - self.f(u)*(l - u)/(self.f(l) - self.f(u))
        
        ea = 100
        i = 0
        l = self.xl
        u = self.xu
        
        if self.f(l)*self.f(u) > 0:
            raise ValueError(f'El intervalo [{l}, {u}] no encierra a la raíz')
        
        while self.es < ea:
            xr = g(l, u)
            p = self.f(l)*self.f(xr)
            if p > 0:
                xrold = xr
                l = xrold
                xnew = g(l, u)
            else:
                xrold = xr
                u = xrold
                xnew = g(l, u)
                
            ea = error(xnew, xrold)
            i += 1
        
        return RootResult(xr = xr, 
                          ea = ea,
                          i = i,
                          method = metodo)
    
    def regula_falsi_mod(self):
        metodo = 'Falsa posición modificada'
        if self.xl > self.xu:
            a = np.array([self.xu, self.xl])
            self.xu, self.xl = np.flip(a)
        
        ea = 100
        i = 0
        l = self.xl
        u = self.xu
        fl = self.f(l)
        fu = self.f(u)
        il = 0
        iu = 0
        
        if self.f(l)*self.f(u) > 0:
            raise ValueError(f'El intervalo [{l}, {u}] no encierra a la raíz')
        
        while self.es < ea:
            xr = u - fu*(l - u)/(fl - fu)
            xrold = xr
            fr = self.f(xr)
            p = fl*fr
            if p < 0:
                u = xr
                fu = self.f(u)
                il = il + 1
                iu = 0
                xnew = u - fu*(l - u)/(fl - fu)
                ea = error(xnew, xrold)
                if il >= 2:
                    fl = fl/2
            else:
                l = xr
                fl = self.f(l)
                iu = iu + 1
                il = 0
                xnew = u - fu*(l - u)/(fl - fu)
                ea = error(xnew, xrold)
                if iu >= 2:
                    fu = fu/2
            i += 1
                    
        return RootResult(xr = xr, 
                          ea = ea,
                          i = i,
                          method = metodo)
            
                

        
class Abierto:
    def __init__(self, func, x0, es = None, imax = None):
        self.f = func
        self.x0 = x0
        if es is not None:
            self.es = es
        else:
            self.es = 1e-7
            
        if imax is not None:
            self.imax = imax
        else:
            self.imax = 500
            
            
    def PuntoFijo(self, g):
        '''
        Considerar que la forma de construir g(x) puede no converger y otras sí
        '''
        metodo = 'Punto Fijo'
        ea = 100
        i = 0
        xrold = self.x0
        
        while self.es < ea and self.imax > i:
            xr = g(xrold)
            xnew = xr
            ea = error(xnew, xrold)
            xrold = xnew
            i += 1
            
        if i >= self.imax:
            mensaje = 'Iteración máxima alcanzada'
            return RootResult(message = mensaje, 
                              xr = xr,
                              ea = ea,
                              i = i,
                              method = metodo)
        
        return RootResult(xr = xr,
                          ea = ea,
                          i = i,
                          method = metodo)
    
    def Newton_Raphson(self, dfunc):
        metodo = 'Newton Raphson'
        ea = 100
        i = 0
        xrold = self.x0
        tol = 1e-20
        
        while self.es < ea and self.imax > i:
            if np.abs(dfunc(xrold)) < tol:
                raise ZeroDivisionError(f'División por cero debido a que la derivada es cada vez más chica en magnitud: {dfunc(xrold)}')
            xr = xrold - self.f(xrold)/dfunc(xrold)
            xnew = xr
            ea = error(xnew, xrold)
            xrold = xnew
            i += 1
            
        if i >= self.imax:
            mensaje = 'Iteración máxima alcanzada'
            return RootResult(message = mensaje, 
                              xr = xr,
                              ea = ea,
                              i = i,
                              method = metodo)
        
        return RootResult(xr = xr, 
                          ea = ea,
                          i = i,
                          method = metodo)
            
        
    def Secante(self, xb):
        metodo = 'Secante'
        ea = 100
        i = 0
        xrold = self.x0
        
        while self.es < ea and self.imax > i:
            xr = xrold - self.f(xrold)*(xb - xrold)/(self.f(xb) - self.f(xrold))
            xnew = xr
            ea = error(xnew, xrold)
            xb = xrold
            xrold = xnew
            i += 1
        
        if i >= self.imax:
            mensaje = 'Iteración máxima alcanzada'
            return RootResult(message = mensaje, 
                              xr = xr,
                              ea = ea,
                              i = i,
                              method = metodo)
            
        return RootResult(xr = xr, 
                          ea = ea,
                          i = i,
                          method = metodo)
        
    def Secante_Modificada(self, deltax):
        metodo = 'Secante modificado'
        ea = 100
        i = 0
        xrold = self.x0
        
        while self.es < ea and self.imax > i:
            xr = xrold - deltax*self.f(xrold)/(self.f(xrold + deltax) - self.f(xrold))
            xnew = xr
            ea = error(xnew, xrold)
            xrold = xnew
            i += 1
            
            
        if i >= self.imax:
            mensaje = 'Iteración máxima alcanzada'
            return RootResult(message = mensaje, 
                              xr = xr,
                              ea = ea,
                              i = i,
                              method = metodo)
        
        return RootResult(xr = xr,
                          ea = ea,
                          i = i,
                          method = metodo)    
        
    def brent(self):
        return NotImplementedError
    
    def mroot(self):
        return NotImplementedError
            

def muller(f, /, x0, x1, x2, es = None, imax = None):
    metodo = 'Müller'
    '''
    El método de Muller es un método para hallar raíces de polinomios.
    Se necesitan 3 puntos
    '''
    
    if es is None and imax is None:
        es = 1e-7 ; imax = 500
        
    elif es is not None and imax is None:
        es = es ; imax = 500
        
    elif es is None and imax is not None:
        es = 1e-7 ; imax = imax
        
    else:
        es = es ; imax = imax
        
    ea = 100
    i = 0
        
    while es < ea and imax > i:
        f0 = f(x0)
        f1 = f(x1)
        f2 = f(x2)
        
        h0 = x1 - x0 ; h1 = x2 - x1
        delta0 = (f1 - f0)/h0 ; delta1 = (f2 - f1)/h1
        
        a = (delta1 - delta0)/(h1 + h0) #En el libro figura h1 - h0, en realidad es h1 + h0
        b = a*h1 + delta1 
        c = f2
        
        sign = b
        
        if sign > 0:
            x3 = x2 + (-2*c)/(b + np.sqrt(b**2 - 4*a*c + 0j))    
        else:
            x3 = x2 + (-2*c)/(b - np.sqrt(b**2 - 4*a*c + 0j))
        
        ea = error(x3, x2)
        
        x0 = x1 ; x1 = x2 ; x2 = x3
        
        i += 1
            
    xr = x3
    
    if i >= imax:
        mensaje = 'Iteración máxima alcanzada'
        return RootResult(message = mensaje, 
                          xr = xr,
                          ea = ea,
                          i = i,
                          method = metodo)
    
    return RootResult(xr = xr,
                      ea = ea,
                      i = i,
                      method = metodo)


    
def bairstow():
    pass
    
    
if __name__ == '__main__':
    METODOS_CERRADOS = ['biseccion', 'regula_falsi', 'regula_falsi_mod']
    def ojiva(method : str) -> None:
        #velocidad de la ojiva en m/s
        v1 = 850

        #ángulo de la ojiva
        th = np.deg2rad(15)

        #Constante de los gases, coeficiente adiabático y temperatura
        R = 287.05287 ; gamma = 1.4 ; T = 288.15

        #Velocidad del sonido y Mach
        a = np.sqrt(gamma*R*T)
        M1 = v1/a

        #Función
        F = lambda x : np.tan(th) - 2*(M1**2*(np.sin(x))**2 - 1)/(np.tan(x)*(M1**2*(gamma + np.cos(2*x)) + 2))
        #El método gráfico es un buen inicio para estimar la raíz, de ahí los límites xl y xu ya que sabemos que encierran la raíz (Teorema de Bolzano)
        xl = np.deg2rad(10) ; xu = np.deg2rad(40)
        x_malla = np.linspace(xl, xu, 100)

        if method in METODOS_CERRADOS:
            method = method
        else:
            raise ValueError(f'El método {method} no existe como función de las clases cerradas')

        fig = plt.figure(figsize = (14, 7), dpi = 140)
        plt.grid(linestyle = '-.')
        plt.title('Método gráfico')
        plt.xlabel(r'$\theta_0$')
        plt.ylabel(r'$F$')

        plt.plot(x_malla, F(x_malla))

        raiz = Cerrado(F, xl = xl, xu = xu)
        sol = getattr(raiz, method)
        cr = sol()
        root = np.rad2deg(cr.xr) 
        print('El ángulo de la onda de choque es', root, '[°]') #Hay que pasarlo a grados
        #Verificación
        if np.isclose(F(cr.xr), 0):
            print(f'{cr.xr} es la raíz de f')

        print('Otros resultados\n')
        print(cr)


    METODOS_ABIERTOS = ['PuntoFijo', 'Newton_Raphson', 'Secante', 'Secante_Modificada', 'brent', 'mroot']    
    def kepler(method : str) -> None:
        t = 10800
        T = 18830
        e = 0.37255
        Me = 2*pi*t/T
        F_E = lambda E : Me - E + e*sin(E)
        dF_E = lambda E : e*cos(E) - 1
        E0 = Me - e/2
        if method in METODOS_ABIERTOS:
            method = method
        else:
            raise ValueError(f'El método {method} no existe como función de las clases cerradas')

        raiz = Abierto(F_E, E0)
        sol = getattr(raiz, method)
        cr = sol(dF_E)

        print(cr)


    kepler('Newton_Raphson')





    


