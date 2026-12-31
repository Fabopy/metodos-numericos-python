# Métodos Numéricos para Ingenieros en Python

Se utiliza el libro de Steven Chapra y Raymond Canale. 

Libro

[Numerical Methods for Engineers](https://www.amazon.com/Package-Numerical-Methods-Engineers-Semester/dp/1259289168/ref=sr_1_23?s=books&sr=1-23)

Los temas son:


- [Raíces de ecuaciones](#raíces-de-ecuaciones)
  - [Métodos Cerrados](#métodos-cerrados) 
    - [Bisección](#método-de-la-bisección)
    - [Falsa Posición o Regula Falsi](#método-de-falsa-posición-o-regula-falsi)
    - [Falsa Posición Modificada](#método-de-falsa-posición-modificada)
  - [Métodos Abiertos](#métodos-abiertos)
    - [Newton-Raphson](#método-de-newton_raphson)
    - [Punto Fijo](#método-de-punto-fijo)
    - [Secante](#método-de-la-secante)
    - [Secante Modificada](#método-de-la-secante-modificada)
    - [Brent](#método-de-brent)
    - [Múltiples raíces](#raíces-múltiples)
- [Ecuaciones Algebraicas Lineales](#ecuaciones-algebraicas-lineales)
- [Optimización](#optimización)
- [Ajuste de Curvas](#ajuste-de-curvas)
- [Diferenciación e Integración Numérica](#diferenciación-e-integración-numérica)
- [Ecuaciones Diferenciales Ordinarias](#ecuaciones-diferenciales-ordinarias)
  - [Método de Euler](#método-de-euler)  
  - [Método de Heun](#método-de-heun)  
  - [Método de RK2](#método-de-runge-kutta-de-segundo-orden)  
  - [Método de RK4](#método-de-runge-kutta-de-cuarto-orden) 
  - [Método adaptativo de RK4](#método-adaptativo-de-runge-kutta-de-cuarto-orden) 
  - [Método RKF](#método-de-runge-kutta-fehlberg)
- [Ecuaciones Diferenciales Parciales](#ecuaciones-diferenciales-parciales)

## Raíces de ecuaciones

Supongamos el siguiente caso: se desea determinar las características del flujo alrededor
de una ojiva de misil. Cuando el misil alcanza velocidades supersónicas, el flujo (aire) produce cambios muy rápidos en las propiedades debido a este incremento de energía cinética.
Tales cambios tienen lugar sobre una distancia tan pequeña comparada con una dimensión
característica del movimiento que, desde el punto de vista de las aplicaciones prácticas, pueden ser consideradas como una verdadera discontinuidad. Estas discontinuidades, a través
de las cuales se produce una variación finita de las magnitudes físicas del movimiento, se
denominan ondas de choque. Estas discontinuidades se manifiestan en forma inclinada a
la dirección del flujo incidente y se denominan ondas de choques oblicuas. La
relación entre $V_1$, el ángulo de la ojiva $\theta$ y el ángulo de choque de la onda 
$\theta_0$ está dada por
la siguiente ecuación:

$$
\tan\theta = \frac{2(M_1^2\sin^2\theta_0 - 1)}{\tan\theta_0[M_1^2(\gamma + \cos2\theta_0) + 2]}
$$

Dicha expresión fue sacada del libro [Aplicaciones de la Dinámica de los Gases a Flujos Inestacionarios y Supersónicos](https://www.universitaseditorial.com.ar/productos/aplicacion-de-la-dinamica-de-los-gases-tamagno/). 

$M_1 = V_1/a$ es el número de Mach, siendo $a$ la velocidad del sonido. El valor de $\gamma$ se denomina coeficiente adiabático y para el aire tiene un valor de 1,4. Se deduce de esta
ecuación que si se conoce $\theta$ y la velocidad del flujo $V_1$ se puede determinar el ángulo que
forma la onda de choque. El problema de esta ecuación es que $\theta_0$ está implícita y no hay
forma de despejarla. Por lo tanto la única forma de resolver dicho problema es crear otra función de la forma $F(\theta_0)$ y aquel valor de $\theta_0$ tal que haga $F(\theta_0) = 0$ es la raíz al problema, es decir, el valor que se busca. 

### Métodos Cerrados
Éstos métodos se aprovechan del Teorema de Bolzano

>[!NOTE]
>
>Toda función continua en un intervalo que toma valores positivos y negativos se anula en algún punto de dicho intervalo. Es decir, sea un intervalo $I = [a, b]$ donde la función es continua y está definida en $I$, por lo tanto existe $c \in I / f(c) = 0$.
>
> Fuente: *Cálculo Diferencial e Integral de Funciones de una Variable* de Francisco Javier Pérez González

#### Método de la Bisección
Una primera aproximación a la raíz son los métodos gráficos

![grafico](imagenes/RAICES/metodo_grafico.png)


Según la física detrás de las ondas de choque, los límites son $0^{\circ}$ (no existe onda de choque) y $90^{\circ}$ (onda de choque recto). Estos valores permiten definir un intervalo donde se encuentra la raíz de $F$ y los *métodos cerrados* son una muy buena opción para estos tipos de problemas. El siguiente código representa cómo implementar este método usando la función `raices.Cerrado.biseccion`

```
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

ojiva(biseccion)
```

#### Método de Falsa Posición o *Regula Falsi*
Para este método será útil la siguiente expresión:

$$
x_r = x_u - \frac{f(x_u)(x_l - x_u)}{f(x_l) - f(x_u)}
$$

Conocida como la fórmula de la falsa posición. Al igual que el método de bisección, este método se aprovecha de que encerramos la raíz. Para usar dicha función usamos `raices.Cerrado.regula_falsi`

```
ojiva(regula_falsi)
```

La diferencia radica en las iteraciones. Para el método de la bisección se necesitaron 29 iteraciones, en cambio para falsa posición 22.

#### Método de Falsa Posición Modificada

Este método es de utilidad cuando el método se "estanca" en uno de los límites del intervalo. Para usar dicha función usamos `raices.Cerrado.regula_falsi_mod`

```
ojiva(regula_falsi_mod)
```


La solución convergió en 7 iteraciones

### Métodos Abiertos

A diferencia de los métodos cerrados estos métodos convergen de una forma más rápida aunque pueden diverger en algunas situaciones. Son métodos que requieren únicamente de un solo valor inicial.

Veamos la siguiente fórmula:

$$
M_e = E - e\sin E
$$

La expresión corresponde a la ecuación de Kepler, donde $M_e$ es la anomalía media, $E$ la anomalía excéntrica y $e$ la excentricidad de la órbita elíptica ($0 < e < 1$). La particularidad de esta ecuación es que relaciona la anomalía verdadera y el tiempo de pasaje sobre el perigeo de la siguiente forma:

$$
M_e = \frac{2\pi t}{T}, \quad T : \text{Periodo}
$$

$$
E = 2\arctan\left(\sqrt{\frac{1-e}{1+e}}\tan\frac{\theta}{2}\right)
$$


Si se conoce $E$ es fácil determinar el tiempo que viajó, por ejemplo, un satélite desde el perigeo. El problema radica cuando conocemos el tiempo del pasaje sobre el perigeo y queremos determinar $E$ y por lo tanto $\theta$ (anomalía verdadera).

Veamos el siguiente ejemplo (3.2, sección 3.4) del libro ["Orbital Mechanics for Engineering Students"](https://www.sciencedirect.com/book/monograph/9780128240250/orbital-mechanics-for-engineering-students) de Howard D. Curtis: $e = 0.37255$ [adimensional], $t = 10800$ [s], $T = 18830$ [s]. Por lo tanto $M_e = 3.6029$ [rad] y nuestra función $F(E)$ queda como:

$$
F(E) = M_e - E + e\sin E
$$

Entonces aquel valor de $E$ que haga $F(E) = 0$ entonces es la raíz. Curtis recomienda usar como valor inicial $E_0 = M_e - e/2$.

#### Método de Newton_Raphson

Para usar este método necesitamos de otro dato: la derivada. La derivada de $F(E)$ es:

$$
F'(E) = e\cos E - 1
$$

Por lo tanto, podemos hacer `raices.Abierto.Newton_Raphson`

```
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
```

El cual converge a la solución en solo 3 iteraciones.

#### Método de Punto Fijo

Volviendo a la expresión de la ecuación de Kepler, podemos utilizar el método de punto fijo si reordenamos la ecuación de tal modo que el lado izquierdo nos quede únicamente la variable independiente. Es decir

$$
M_e = E - e\sin E\quad \rightarrow \quad E_{i+1} = M_e + e\sin E_i,
$$

donde $g(E_i) = M_e + e\sin E_i$. El método es iterativo por lo que arrancamos con un valor inicial para determinar el próximo valor $E_1$, después $E_2$ y así sucesivamente hasta la convergencia. El método puede diverger para algunas funciones de $g(E)$ ya que se debe cumplir lo siguiente:

$$
|g'(E)| < 1
$$

Veamos con nuestro ejemplo. Para esto hacemos `raices.Abierto.PuntoFijo`

```
def kepler(method : str) -> None:
    ...
    g = lambda E : Me + e*sin(E)
    ...
    cr = sol(g)

    print(cr)

kepler('PuntoFijo')
```

La solución encontrada es `3.4800426976292638` después de 18 iteraciones. 

#### Método de la Secante
Este método se aprovecha de utilizar Newton-Raphson pero aproximando la derivada por diferencia finita hacia atrás y no trabajar directamente con una función

$$
f'(x_i) \approx \frac{f(x_{i-1}) - f(x_i)}{x_{i - 1} - x_i}
$$

El método requiere de dos valores iniciales. No se clasifica como método cerrado ya que no estamos "encerrando la raíz".

Para utilizar el método hacemos `raices.Abierto.Secante` y requiere de otro punto inicial, por ejemplo, $x_b = 0$

```
def kepler(method : str) -> None:
    ...
    xb = 0
    ...
    cr = sol(xb)

    print(cr)

kepler('Secante')
```

El método converge después de 5 iteraciones.


#### Método de la Secante Modificada

A diferencia del método de la secante el método modificado considera un cambio fraccionario con respecto al valor inicial, por lo tanto no se requiere de dos valores iniciales sino de uno solo. Ahora la derivada es:

$$
f'(x_i) = \frac{f(x_i + \delta x_i) - f(x_i)}{\delta x_i}
$$


El método es `raices.Abierto.Secante_Modificada` y utilizamos un incremento de 0.01

```
def kepler(method : str) -> None:
    ...
    deltax = 0.01 #Incremento
    ...
    cr = sol(deltax)

    print(cr)

kepler('Secante_Modificada')
```

El cual la solución converge después de 4 iteraciones.


#### Método de Brent
Falta implementar

#### Raíces Múltiples
Falta implementar



## Ecuaciones Algebraicas Lineales

## Optimización

## Ajuste de Curvas

## Diferenciación e Integración Numérica

La generación de sustentación es la función principal de un perfil aerodinámico. En condiciones de números de Reynolds lo suficientemente altos, los resultados experimentales de perfiles convencionales indican que este coeficiente varía linealmente con el ángulo de ataque. La variación del coeficiente de sustentación con el ángulo de ataque puede escribirse por medio de la siguiente relación lineal ([Fundamentos del vuelo del Avión](https://www.universitaseditorial.com.ar/productos/fundamentos-del-vuelo-del-avion-gustavo-krause/)):

$$
C_l = C_{l_0} + \frac{\partial C_l}{\partial \alpha}\alpha
$$

Se recuerda que el coeficiente $C_l$ varía según otros parámetros, por eso la derivada parcial.

Durante un ensayo en túnel de viento se obtienen los siguientes valores del coeficiente de sustentación de un perfil aerodinámico para diferentes ángulos de ataque

| Ángulo de ataque $\alpha$ [°] | Coeficiente de sustentación $C_L$ |
|:---:|:---:|
| -6 | -0.425 |
| -4 | -0.212 |
| -2 | 0.002 |
| 0 | 0.218 |
| 2 | 0.435 |
| 4 | 0.651 |
| 6 | 0.862 |
| 8 | 1.061 |
| 10 | 1.232 |
| 12 | 1.371 |
| 14 | 1.435 |
| 16 | 1.352 |
| 18 | 1.193 |

Se desea determinar la pendiente de sustentación. Para esto se utiliza fórmulas de diferenciación centradas ya que proporcionan un menor error y son más precisas. 

Para utilizar las funciones bastaría con hacer `dif.derO2`, `dif.derO4` o `dif.derInterpolacion`

```
alpha = np.arange(-6, 20, 2)
Cl = np.array([-0.425, -0.212, 0.002, 0.218, 0.435, 0.651, 0.862, 1.061, 1.232, 1.371, 1.435, 1.352, 1.193])

#Determinamos la pendiente
diff4 = derO4(alpha, Cl)
diff2 = derO2(alpha, Cl)
diffinter = derInterpolacion(alpha, Cl)
```

Donde se determina que la pendiente $C_{l_{\alpha}} = 0.1066$.

## Ecuaciones Diferenciales Ordinarias

Este capítulo se dedica a la solución de ecuaciones diferenciales ordinarias de la forma

$$
\frac{dy}{dx} = f(x, y)
$$

De la definición de diferencias finitas hacia adelante, podemos despejar $y_{i+1}$

$$
y_{i+1} = y_i + \frac{dy}{dx}(x_{i+1} - x_i)
$$

donde generalmente a $dy/dx$ se le denota con $\phi$ y $(x_{i+1} - x_i) = h$ es el paso. Existen varias formas de calcular $y_{i+1}$ pero las más conocidas son:

- Método de Euler
- Método de Heun
- Runge-Kutta de 2do orden
- Runge-Kutta de 4to orden


Aunque también existen otros métodos más precisos que se verán más adelante.

### Método de Euler
La primera derivada ofrece una estimación directa de la pendiente en $x_i$:

$$
\phi = f(x_i, y_i)
$$


donde $f(x_i, y_i)$ es la ecuación diferencial evaluada en $x_i$ y $y_i$. La estimación se sustituye en la ecuación:

$$
y_{i+1} = y_i + f(x_i, y_i)(x_{i+1} - x_i)
$$

Esta fórmula se conoce como **método de Euler**. Veamos un ejemplo:

$$
\frac{dv}{dt} = g - \frac{c}{m}v
$$

el cual es la ecuación que rige la caída de un paracaidista. La solución analítica de esta ecuación diferencial es:

$$
v(t) = \frac{gm}{c}\left(1 - e^{-c/m \ t}\right)
$$


El código para realizar esto es llamar a la función `edos.euler`

```
#usamos los valores según la página 559
g = 9.81
c = 12.5
m = 68.1

#Condiciones iniciales
v0 = 0 #para t = 0

#ecuación diferencial
dvdt = lambda t, v : g - c/m*v

#Generamos la malla
ti = 0 ; tf = 15
tmalla = np.linspace(ti, tf, 25)
#Resolvemos por Euler
vt = euler(dvdt, v0, tmalla)[0]

#Solución analítica
vt_real = lambda t : g*m/c*(1 - np.exp(-c/m*t))
```
Cuya solución es la siguiente

![Euler](imagenes/EDOS/euler.png)

Nótese que `euler` acepta 3 argumentos:

- `rhs` : Right Hand Side o lado derecho de la ecuación diferencial. Básicamente $f(t, v)$. A pesar de que la ecuación diferencial sea autónoma (no depende del parámetro $t$) se debe incluir el parámetro `t` igual en la función `rhs`.
- `y0` : Condición inicial. 
- `t_eval` : Malla por donde se evalúa la solución.


Claramente densificando la malla se puede obtener una solución más precisa pero existen casos donde esto no es rentable, por lo tanto se requiere de otros métodos más precisos.

### Método de Heun 

Un método para mejorar la estimación de la pendiente emplea la determinación de dos derivadas en el intervalo (una en el punto inicial y otra en el final). Las dos derivadas se promedian después con la finalidad de obtener una mejor estimación de la pendiente en todo el intervalo. 

La ecuación correctora es:

$$
y_{i+1} = y_i + \frac{f(x_i, y_i) + f(x_{i+1}, y_{i+1}^0)}{2}h
$$

donde $y_{i+1}^0 = y_i + f(x_i, y_i)h$. Veamos el ejemplo anterior pero aplicando la función `edos.heun`:

Para ver la diferencia de este método con respecto al de `euler` veamos el siguiente ejemplo:

$$
m\ddot{x} + c\dot{x} + kx = 0
$$

Dicha ecuación representa el movimiento de una partícula de masa $m$ que oscila. Las constantes $c$ y $k$ son de amortiguamiento y de rigidez, respectivamente. Los métodos únicamente trabajan con ecuaciones de primer orden, por lo tanto hay que reducir el orden. Para esto hacemos un cambio de variable $\dot{x} = v$, entonces

$$
\dot{v} = \ddot{x} = -\frac{kx+ cv}{m}
$$

Ahora definamos al vector $dS/dt = [dx/dt, dv/dt]$, el cual es la derivada del vector estado. Dicha vector estado queda representado mediante una ecuación diferencial de primer grado:

$$
\frac{dS}{dt} =
\frac{d}{dt} 
\begin{bmatrix}
x \\
v
\end{bmatrix} = 
\begin{bmatrix}
0 & 1 \\
-k/m & -c/m
\end{bmatrix}
\begin{bmatrix}
x \\ v
\end{bmatrix}
$$

$$
\frac{dS}{dt} = \bar{A}S
$$

Al ser una ecuación de segundo grado homogénea con coeficientes constantes, podemos encontrar una solución analítica ([A Textbook on Ordinary Differential Equations](https://link.springer.com/book/10.1007/978-3-319-16408-3)).

```
m = 1000
c = 100
k = 250

def edo(t, S):
    x, v = S
    A = np.array([[0, 1],
                  [-k/m, -c/m]], dtype = float)
    return A@np.array([x, v])

S0 = [1, 0]
t0 = 0 ; tf = 100
tmalla = np.linspace(t0, tf, 200)

St_euler = euler(edo, S0, tmalla)
St_heun = heun(edo, S0, tmalla)

zeta = c/(2*np.sqrt(m*k))
omega = np.sqrt(k/m)
omegad = omega*np.sqrt(1-zeta**2)
St_real = lambda t : np.exp(-zeta*omega*t)*(np.cos(omegad*t) + zeta/(np.sqrt(1-zeta**2))*np.sin(omegad*t))
```



![Heun](imagenes/EDOS/heun.png)

### Método de Runge-Kutta de segundo orden

La versión de segundo orden de la familia de los métodos RK es:

$$
y_{i+1} = y_i + (a_1 k_1 + a_2 k_2)h
$$

La que se emplea en este repositorio es el **Método de Ralston** ($a_2 = 2/3$), aunque la función `edos.RK2` acepte como argumento `a2`. Por lo tanto, si $a_2 = 2/3$:

$$
y_{i+1} = y_i + \left(\frac{1}{3}k_1 + \frac{2}{3}k_2\right)h
$$

donde 

$$
k_1 = f(x_i, y_i)
$$

$$
k_2 = f\left(x_i + \frac{3}{4}h, y_i + \frac{3}{4}k_1h\right)
$$

Los argumentos a ingresar en la función `RK2` son los mismos que para `euler` y `heun`. Este método es bastante parecido al de `heun` en términos de convergencia, por lo que hay casos donde es indiferente usar este método o el de heun.


### Método de Runge-Kutta de cuarto orden

La forma comúnmente usada es:

$$
y_{i+1} = y_i + \frac{1}{6}(k_1 + 2k_2 + 2k_3 + k_4)h
$$

donde

$$
k_1 = f(x_i, y_i)
$$

$$
k_2 = f(x_i + \frac{1}{2}h, y_i + \frac{1}{2}k_1h)
$$

$$
k_3 = f(x_i + \frac{1}{2}h, y_i + \frac{1}{2}k_2h)
$$

$$
k_4 = f(x_i + h, y_i + k_3h)
$$

Veamos el ejemplo anterior pero con un término $F(t)$

$$
m\ddot{x} + c\dot{x} + kx = F(t)
$$

donde $F(t) = F_0\sin(\omega t)$. Por lo tanto nuestro sistema queda

$$
\frac{dS}{dt} =
\frac{d}{dt} 
\begin{bmatrix}
x \\
v
\end{bmatrix} = 
\begin{bmatrix}
0 & 1 \\
-k/m & -c/m
\end{bmatrix}
\begin{bmatrix}
x \\ v
\end{bmatrix}
+
F(t)
\begin{bmatrix}
0 \\ 1/m
\end{bmatrix}
$$

$$
\frac{dS}{dt} = \bar{A}S + u(t)
$$


siendo $u(t)$ un término excitador. Veamos ahora la diferencia con `edos.RK2`, `edos.RK4` y `scipy.integrate.solve_ivp` ([Librería de scipy](https://docs.scipy.org/doc/scipy/tutorial/integrate.html#ordinary-differential-equations-solve-ivp))

```
m = 1000
c = 100
k = 450
zeta = c/(2*np.sqrt(m*k))
omega = np.sqrt(k/m)
omegad = omega*np.sqrt(1-zeta**2)
F0 = 25

def edo(t, S):
    x, v = S
    omega_fuerza = 2
    Ft = lambda t : F0*np.sin(omega_fuerza*t)
    A = np.array([[0, 1],
                 [-k/m, -c/m]], dtype = float)
    return A@np.array([x, v]) + Ft(t)*np.array([0, 1/m])

S0 = [1, 0]
t0 = 0 ; tf = 100
tmalla = np.linspace(t0, tf, 100)

St_rk2 = RK2(edo, S0, tmalla)
St_rk4 = RK4(edo, S0, tmalla)
St_real = solve_ivp(edo, t_span = [t0, tf], y0 = S0, t_eval=tmalla, method = 'RK45')
```

![rk4](imagenes/EDOS/RK4.png)


Ahora veamos otro ejemplo:

$$
\frac{dx}{dt} = Ax - Bxy
$$

$$
\frac{dy}{dt} = -Cy + Dxy
$$


Estas son las ecuaciones de Lotka-Volterra. Su solución es

![lotka](imagenes/EDOS/RK4_lotka.png)

Se observa la diferencia entre el método empleado por `solve_ivp` y `RK4`. `solve_ivp` utiliza el método de Runge-Kutta 4(5) o método de Dormand-Prince, que pertenece a la familia de RK pero adaptativo, es decir, tienen *control adaptativo del tamaño de paso*. En cambio, `RK4` utiliza un paso constante, por eso la diferencia al final de la figura.

### Método adaptativo de Runge-Kutta de cuarto orden

### Método de Runge-Kutta-Fehlberg

## Ecuaciones Diferenciales Parciales