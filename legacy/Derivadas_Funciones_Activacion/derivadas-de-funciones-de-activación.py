import numpy as np
import matplotlib.pyplot as plt

N = 1000
x = np.linspace(-5,5, num=N)

#Derivada Discreta
def df(f):
    h=0.000001
    return (f(x+h)-f(x))/h

def f(x):
    return x

plt.plot(x, f(x), 'b')
plt.plot(x, df(x), 'r')
plt.grid()

#funcion escalon o de Heaviside

def H(x):
    Y = np.zeros(len(x))
    for idx,x in enumerate(x):
        if x >= 0:
            Y[idx]=1
    return Y

N = 1000
y = H(x)

plt.plot(x, H(x), 'b')
plt.plot(x,df(H), 'r')
plt.grid()

#Funcion Sigmoide
def f(x):
    return 1/(1 + np.exp(-x))

N = 1000
y = f(x)


plt.plot(x, f(x), 'b')
plt.plot(x,df(f), 'r')
plt.grid()

#Funcion Hiperbolica
def f(x):
    return np.tanh(x)

N = 1000
y = f(x)

plt.plot(x, f(x), 'b')
plt.plot(x,df(f), 'r')
plt.grid()

#Funcion ReLU
def f(x):
    return np.maximum(x,0)

N = 1000

y = f(x)

plt.plot(x, f(x), 'b')
plt.plot(x,df(f), 'r')
plt.grid()

