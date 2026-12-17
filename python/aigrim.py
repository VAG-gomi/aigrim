"""AIGRIM Python bindings ◆ deterministic AI learning, same architecture."""
import math, random

def dataset(name, n=200, seed=42):
    r = random.Random(seed); X, y = [], []
    for i in range(n):
        if name == "xor":
            a, b = r.randint(0,1), r.randint(0,1)
            X.append([a+(r.random()-.5)*.2, b+(r.random()-.5)*.2]); y.append(a^b)
        elif name == "moons":
            t = r.random()*math.pi; c = i % 2
            X.append([1-math.cos(t)+(r.random()-.5)*.15, .5-math.sin(t)+(r.random()-.5)*.15] if c
                     else [math.cos(t)+(r.random()-.5)*.15, math.sin(t)+(r.random()-.5)*.15]); y.append(c)
        else: raise ValueError(name)
    return X, y

class MLP:
    def __init__(self, hidden=16, seed=42, lr=0.5):
        r = random.Random(seed); self.h, self.lr = hidden, lr
        self.W1 = [[(r.random()-.5)*2, (r.random()-.5)*2] for _ in range(hidden)]
        self.b1 = [0.0]*hidden
        self.W2 = [(r.random()-.5)*2 for _ in range(hidden)]; self.b2 = 0.0
    def forward(self, x):
        h = [math.tanh(w[0]*x[0]+w[1]*x[1]+self.b1[i]) for i,w in enumerate(self.W1)]
        o = self.b2 + sum(self.W2[i]*h[i] for i in range(self.h))
        return h, 1/(1+math.exp(-o))
    def train(self, X, y, epochs=300):
        loss = 0
        for _ in range(epochs):
            loss = 0
            for n in range(len(X)):
                h, p = self.forward(X[n]); d = p - y[n]
                loss += -(y[n]*math.log(p+1e-9)+(1-y[n])*math.log(1-p+1e-9))
                for i in range(self.h):
                    dh = d*self.W2[i]*(1-h[i]*h[i])
                    self.W1[i][0] -= self.lr*dh*X[n][0]; self.W1[i][1] -= self.lr*dh*X[n][1]
                    self.b1[i] -= self.lr*dh; self.W2[i] -= self.lr*d*h[i]
                self.b2 -= self.lr*d
        acc = sum(1 for n in range(len(X)) if (self.forward(X[n])[1]>.5)==bool(y[n]))/len(X)
        return {"loss": loss/len(X), "accuracy": acc}

if __name__ == "__main__":
    for name in ("xor","moons"):
        X,y = dataset(name); print(name, MLP().train(X,y))
