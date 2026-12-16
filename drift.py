import numpy as np


def get_psi(train,prod, bins: int = 10):

    edges = np.quantile(train, np.linspace(0,1,bins+1))
    train_pct = np.histogram(train,bins=edges)[0]/len(train)
    prod_pct = np.histogram(prod,bins=edges)[0]/len(prod)
    
    train_pct = np.clip(train_pct, 0.00001,1)
    prod_pct = np.clip(prod_pct, 0.000001,1)
    
    return np.sum(prod_pct-train_pct) * np.log(prod_pct/train_pct)

train = np.random.normal(0,1,1000)
prod_same = np.random.normal(0,1,1000)
prod_drift = np.random.normal(1.5,1,1000)

print("no drift:", get_psi(train, prod_same))
print("drift present:",get_psi(train, prod_drift))
