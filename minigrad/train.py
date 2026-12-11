from statistics import mean

from minigrad import MLP
import pandas as pd
import numpy as np


neuron_list = [10, 10, 8, 10, 1] # number of neurons in each layer
iter = 100
lr = 0.001
batch = 64
data = pd.read_csv("dataset/IBM.csv")
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

split = int(0.8 * len(data))


train_data = data.iloc[:split]
val_data = data.iloc[split:]


x_train = train_data.iloc[:, :-1].select_dtypes(include="number").to_numpy(dtype=float)
y_train = train_data.iloc[:, -1].to_numpy(dtype=float)

x_val = val_data.iloc[:, :-1].select_dtypes(include="number").to_numpy(dtype=float)
y_val = val_data.iloc[:, -1].to_numpy(dtype=float)

mean = x_train.mean(axis=0)
std = x_train.std(axis=0)

std[std == 0] = 1

x_train = (x_train - mean) / std
x_val = (x_val - mean) / std

num_features = x_train.shape[1]

nn = MLP(num_features, neuron_list) 

for i in range(iter):

    indices = np.random.permutation(len(x_train))

    for start in range(0, len(x_train), batch):
        end = start + batch
        batch_indices = indices[start:end]
        xb = x_train[batch_indices]
        yb = y_train[batch_indices]

        y_pred = [nn(x)[0] for x in xb]

        loss = (sum((yp - float(yt))**2 for yp, yt in zip(y_pred, yb)) / len(yb))**0.5

        for p in nn.parameters():
            p.grad = 0

        loss.backward()
        
        for p in nn.parameters():
            p.data -= lr * p.grad

    y_val_pred = [nn(x)[0] for x in x_val]

    val_loss = (sum((yp - float(yt)) ** 2 for yp, yt in zip(y_val_pred, y_val)) / len(y_val))**0.5

    print(f"Iteration = {i}, Train Loss = {loss.data}, Val Loss = {val_loss.data}")
