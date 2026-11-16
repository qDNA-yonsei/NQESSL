"""
Linear probe used by several evaluation scripts: Adam 1e-3, wd 1e-6, batch 256, lr x0.1 after epochs 60 and 80.
probe() returns the best validation accuracy (when a validation set is given) and the best test accuracy over the epochs.
"""
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import nqessl_fast as nf
from dim_eval_val import accuracy


def probe(f_fit, l_fit, f_te, l_te, num_classes, epochs, device, f_val=None, l_val=None):
    nf.set_seed(0)
    clf = nn.Linear(f_fit.shape[1], num_classes).to(device)
    opt = optim.Adam(clf.parameters(), lr=1e-3, weight_decay=1e-6)
    loader = DataLoader(TensorDataset(f_fit, l_fit), batch_size=256, shuffle=True)
    best_val, best_test = -1.0, 0.0
    for epoch in range(1, epochs + 1):
        for g in opt.param_groups:
            g["lr"] = 1e-3 * (0.1 if epoch > 60 else 1) * (0.1 if epoch > 80 else 1)
        clf.train()
        for x, y in loader:
            loss = nn.functional.cross_entropy(clf(x.to(device)), y.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
        clf.eval()
        if f_val is not None:
            best_val = max(best_val, accuracy(clf, f_val, l_val, device))
        best_test = max(best_test, accuracy(clf, f_te, l_te, device))
    return best_val, best_test
