"""hz_classical.py with Kaiming-normal convolutions (fan_out, relu), BN weight 1 / bias 0,
Linear left at the PyTorch default. Everything else is hz_classical.py unchanged (STL-10 ResNet-18 HZ, Table 3).
Usage: python3 -u hz_kaiming.py <hz_classical.py arguments>"""
import torch.nn as nn
import hz_classical as nc

_Base = nc.Encoder


class KaimingEncoder(_Base):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1); nn.init.constant_(m.bias, 0)


nc.Encoder = KaimingEncoder

if __name__ == "__main__":
    nc.main()
