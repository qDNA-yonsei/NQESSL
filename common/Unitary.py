import pennylane as qml
import numpy as np

# exp(ixZ/2) gate
def exp_Z(x, wires, inverse=False):
  if inverse == False:
    qml.RZ(-x, wires=wires)
  elif inverse == True:
    qml.RZ(x, wires=wires)

# exp(ixZZ/2) gate
def exp_ZZ(x1, x2, wires, inverse=False):
  if inverse == False:
    qml.CNOT(wires=wires)
    qml.RZ(- (np.pi-x1) * (np.pi-x2), wires=wires[1])
    qml.CNOT(wires=wires)
  elif inverse == True:
    qml.CNOT(wires=wires)
    qml.RZ((np.pi-x1) * (np.pi-x2), wires=wires[1])
    qml.CNOT(wires=wires)

def ZZEmbedding_1(inputs):
  N_layers = 1   
  for i in range(N_layers):
    for j in range(8):
      qml.Hadamard(wires=j)
      exp_Z(inputs[j], wires=j)
    for k in range(7):
      exp_ZZ(inputs[k], inputs[k+1], wires=[k, k+1])
    exp_ZZ(inputs[7], inputs[0], wires=[7,0])

def ZZEmbedding_inverse_1(inputs):
  N_layers = 1
  for i in range(N_layers):
    exp_ZZ(inputs[7], inputs[0], wires=[7,0], inverse=True)
    for k in reversed(range(7)):
      exp_ZZ(inputs[k], inputs[k+1], wires=[k,k+1], inverse=True)
    for j in range(8):
      exp_Z(inputs[j], wires=j, inverse=True)
      qml.Hadamard(wires=j)

# Z-rotation-only embedding: ZZEmbedding_1 without the ZZ interaction terms
def ZEmbedding_1(inputs):
  for j in range(8):
    qml.Hadamard(wires=j)
    exp_Z(inputs[j], wires=j)

def ZEmbedding_inverse_1(inputs):
  for j in range(8):
    exp_Z(inputs[j], wires=j, inverse=True)
    qml.Hadamard(wires=j)

def ZZEmbedding_2(inputs):
  N_layers = 2   
  for i in range(N_layers):
    for j in range(8):
      qml.Hadamard(wires=j)
      exp_Z(inputs[j], wires=j)
    for k in range(7):
      exp_ZZ(inputs[k], inputs[k+1], wires=[k, k+1])
    exp_ZZ(inputs[7], inputs[0], wires=[7,0])

def ZZEmbedding_inverse_2(inputs):
  N_layers = 2
  for i in range(N_layers):
    exp_ZZ(inputs[7], inputs[0], wires=[7,0], inverse=True)
    for k in reversed(range(7)):
      exp_ZZ(inputs[k], inputs[k+1], wires=[k,k+1], inverse=True)
    for j in range(8):
      exp_Z(inputs[j], wires=j, inverse=True)
      qml.Hadamard(wires=j)

def ZZEmbedding_3(inputs):
  N_layers = 3   
  for i in range(N_layers):
    for j in range(8):
      qml.Hadamard(wires=j)
      exp_Z(inputs[j], wires=j)
    for k in range(7):
      exp_ZZ(inputs[k], inputs[k+1], wires=[k, k+1])
    exp_ZZ(inputs[7], inputs[0], wires=[7,0])

def ZZEmbedding_inverse_3(inputs):
  N_layers = 3
  for i in range(N_layers):
    exp_ZZ(inputs[7], inputs[0], wires=[7,0], inverse=True)
    for k in reversed(range(7)):
      exp_ZZ(inputs[k], inputs[k+1], wires=[k,k+1], inverse=True)
    for j in range(8):
      exp_Z(inputs[j], wires=j, inverse=True)
      qml.Hadamard(wires=j)

def ZZEmbedding_dim2_qubit2_layer1(inputs):
  N_layers = 1   
  for i in range(N_layers):
    for j in range(2):
      qml.Hadamard(wires=j)
    for j in range(2):
      exp_Z(inputs[j], wires=j)
    exp_ZZ(inputs[0], inputs[1], wires=[0,1])
    exp_ZZ(inputs[1], inputs[0], wires=[1,0])

def ZZEmbedding_dim2_qubit2_layer1_inverse(inputs):
  N_layers = 1
  for i in range(N_layers):
    exp_ZZ(inputs[1], inputs[0], wires=[1,0], inverse=True)
    exp_ZZ(inputs[0], inputs[1], wires=[0,1], inverse=True)
    for j in range(2):
      exp_Z(inputs[j], wires=j, inverse=True)
    for j in range(2):
      qml.Hadamard(wires=j)

def ZZEmbedding_dim4_qubit4_layer1(inputs):
  N_layers = 1   
  for i in range(N_layers):
    for j in range(4):
      qml.Hadamard(wires=j)
    for j in range(4):
      exp_Z(inputs[j], wires=j)
    for k in range(3):
      exp_ZZ(inputs[k], inputs[k+1], wires=[k, k+1])
    exp_ZZ(inputs[3], inputs[0], wires=[3,0])

def ZZEmbedding_dim4_qubit4_layer1_inverse(inputs):
  N_layers = 1
  for i in range(N_layers):
    exp_ZZ(inputs[3], inputs[0], wires=[3,0], inverse=True)
    for k in reversed(range(3)):
      exp_ZZ(inputs[k], inputs[k+1], wires=[k,k+1], inverse=True)
    for j in range(4):
      exp_Z(inputs[j], wires=j, inverse=True)

    for j in range(4):  
      qml.Hadamard(wires=j)

def ZZEmbedding_dim6_qubit6_layer1(inputs):
  N_layers = 1   
  for i in range(N_layers):
    for j in range(6):
      qml.Hadamard(wires=j)
    for j in range(6):
      exp_Z(inputs[j], wires=j)
    for k in range(5):
      exp_ZZ(inputs[k], inputs[k+1], wires=[k, k+1])
    exp_ZZ(inputs[5], inputs[0], wires=[5,0])

def ZZEmbedding_dim6_qubit6_layer1_inverse(inputs):
  N_layers = 1
  for i in range(N_layers):
    exp_ZZ(inputs[5], inputs[0], wires=[5,0], inverse=True)
    for k in reversed(range(5)):
      exp_ZZ(inputs[k], inputs[k+1], wires=[k,k+1], inverse=True)
    for j in range(6):
      exp_Z(inputs[j], wires=j, inverse=True)

    for j in range(6):  
      qml.Hadamard(wires=j)

def ZZEmbedding_dim10_qubit10_layer1(inputs):
  N_layers = 1   
  for i in range(N_layers):
    for j in range(10):
      qml.Hadamard(wires=j)
    for j in range(10):
      exp_Z(inputs[j], wires=j)
    for k in range(9):
      exp_ZZ(inputs[k], inputs[k+1], wires=[k, k+1])
    exp_ZZ(inputs[9], inputs[0], wires=[9,0])

def ZZEmbedding_dim10_qubit10_layer1_inverse(inputs):
  N_layers = 1
  for i in range(N_layers):
    exp_ZZ(inputs[9], inputs[0], wires=[9,0], inverse=True)
    for k in reversed(range(9)):
      exp_ZZ(inputs[k], inputs[k+1], wires=[k,k+1], inverse=True)
    for j in range(10):
      exp_Z(inputs[j], wires=j, inverse=True)

    for j in range(10):  
      qml.Hadamard(wires=j)

def AngleEmbedding(inputs):
  for i in range(8):
    qml.RX(inputs[i], wires=i)

def AngleEmbedding_inverse(inputs):
  for i in range(8):
    qml.RX(-inputs[i], wires=i)

def QNN(weights):
  for i in range(8):
      qml.RY(weights[i], wires=i)
  for i in range(7):
      qml.CRX(weights[i+8], wires=[i,i+1])
  qml.CRX(weights[15], wires=[7,0])   
  for i in range(8):
      qml.RY(weights[i+16], wires=i)
  for i in range(7):
      qml.CRX(weights[i+24], wires=[i,i+1])
  qml.CRX(weights[31], wires=[7,0]) 


