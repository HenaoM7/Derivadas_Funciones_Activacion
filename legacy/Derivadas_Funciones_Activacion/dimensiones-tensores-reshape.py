import numpy as np

x = np.array(42)
print(x.shape)
x.ndim

x = np.array([42,23,453,21,32,1,3,7])
print(x.shape)
x.ndim

x = np.array([[42,23,453],
             [34,343,24]])
print(x.shape)
x.ndim

x = np.array([[[42,23,453],
             [34,343,24]],
             [[42,23,453],
             [34,343,24]],
             [[42,23,453],
             [34,343,24]],
             [[42,23,453],
             [34,343,24]]])
print(x.shape)
x.ndim

x = np.array([[0,1],
             [2,3],
             [4,5],
             [6,7]])
x.shape

x.reshape(8,1)
x.reshape(2,4)

np.transpose(x)
x.T