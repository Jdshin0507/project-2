import torch
from torch import nn
from torch.export import export, save

class matmul(nn.Module):
    def forward(self, A, B):
        return torch.matmul(A,B)

sizes = [
    (2,2,2),
    (4,4,4),
    (8,8,8),
    (16,16,16),
    (32,32,32),
    (64,64,64),
    (128,128,128)]

for s in sizes:
    matmul_test = export(matmul(), args=(torch.rand(s[0],s[1]), torch.rand(s[1],s[2])))
    save(matmul_test, f"{s}_matmul.pt2")