import numpy as np
import matplotlib.pyplot as plt

#Funcion Sigmoide
def sigmoide(a):
  return 1 / (1+np.exp(-a))

x = np.linspace(10, -10, 100)

plt.plot(x, sigmoide(x))

#Step/Scalonada
def step(x):
  return np.piecewise(x, [x < 0.0, x > 0.0], [0, 1])

x = np.linspace(10, -10, 100)   
plt.plot(x, step(x))

#Funcion Relu
def relu(x):
    return np.maximum(0, x)

x = np.linspace(10, -10, 100)

plt.plot(x, relu(x))

#Funcion Tahn
def tanh(x):
    return np.tanh(x)

x = np.linspace(10, -10, 100)

plt.plot(x, tanh(x))

#Funciones de Perdida

#MSE
def mse(y, y_hat, derivate=False):
  if derivate:
    return(y_hat - y)
  else:
    return np.mean((y_hat - y )**2)

real = np.array([0,0,1,1])
prediccion = ([0.9,0.5,0.2,0.0])

mse(real, prediccion)

#Cross Entropy

import tensorflow as tf
from tensorflow.keras.losses import BinaryCrossentropy

Real = tf.constant([1.0, 0.0, 1.0], dtype=tf.float32)
Prediccion = tf.constant([0.9, 0.2, 0.8], dtype=tf.float32)

bce = BinaryCrossentropy()
loss = bce(Real, Prediccion)

print(loss.numpy())