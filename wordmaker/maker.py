import torch
import torch.nn.functional as F

from wordmaker import Linear, Tanh, BatchNorm1D

words = open('wordmaker\\dataset\\Indian-Male-Names_cleaned.csv', 'r').read().splitlines()

chars = sorted(list(set(''.join(words))))
stoi = {s:i+1 for i,s in enumerate(chars)}
stoi['.'] = 0
itos = {i:s for s,i in stoi.items()}
vocab_size = len(itos)
print(itos)
print(vocab_size)

block_size = 5 
learning_rate = 0.01

def build_dataset(words):  
  X, Y = [], []
  
  for w in words:
    context = [0] * block_size
    for ch in w + '.':
      ix = stoi[ch]
      X.append(context)
      Y.append(ix)
      context = context[1:] + [ix] 

  X = torch.tensor(X)
  Y = torch.tensor(Y)
  print(X.shape, Y.shape)
  return X, Y

import random
random.seed(42)
random.shuffle(words)
n1 = int(0.8*len(words))
n2 = int(0.9*len(words))

Xtr,  Ytr  = build_dataset(words[:n1])     # 80%
Xval, Yval = build_dataset(words[n1:n2])   # 10%
Xte,  Yte  = build_dataset(words[n2:])     # 10%

n_embd = 10
n_hidden = 200

C = torch.randn((vocab_size, n_embd))

max_steps = 30000
batch_size = 32

layers = [Linear(n_embd*block_size, n_hidden), BatchNorm1D(n_hidden), Tanh(), Linear(n_hidden, vocab_size), BatchNorm1D(vocab_size)]

with torch.no_grad():
   layers[-1].gamma *= 0.1

   for layer in layers:
       if isinstance(layer, Linear):
           layer.weights *= 5/3

parameters = [C] + [p for layer in layers for p in layer.parameters()]

for p in parameters:
    p.requires_grad = True

for i in range(max_steps):

    ix = torch.randint(0, Xtr.shape[0], (batch_size,))
    Xb, Yb = Xtr[ix], Ytr[ix]

    emb = C[Xb]
    h = emb.view(emb.shape[0], -1)
    for layer in layers:
        h = layer(h)
    logits = h
    loss = F.cross_entropy(logits, Yb)

    for p in parameters:
        p.grad = None
    loss.backward()

    for p in parameters:
        p.data += -learning_rate * p.grad

    if i % 10000 == 0:
        print(f"{i:7d}/{max_steps}: {loss.item():.4f}")

for _ in range(20):

    out = []
    context = [0] * block_size
    while True:
        emb = C[torch.tensor([context])]
        h = emb.view(1, -1)
        for layer in layers:
            h = layer(h)
        logits = h
        probs = F.softmax(logits, dim=1)
        ix = torch.multinomial(probs, num_samples=1).item()
        context = context[1:] + [ix]
        out.append(ix)
        if ix == 0:
            break
    print(''.join(itos[i] for i in out))