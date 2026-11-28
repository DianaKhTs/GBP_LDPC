import numpy as np
import torch
from GradientBP.encoder import Encode
def ModulateBpsk(bitVec):
    bpskSymbols = 2 * bitVec - 1
    return bpskSymbols

def AwgnChannel(xVec, snrDb, rate):
    snrLin = 10 ** (snrDb / 10)
    sigma = 1 / (2 *rate*snrLin)
    noise = sigma ** 0.5 * torch.randn_like(xVec)
    return xVec + noise, sigma

def CalculateLLR(yVec, sigma):
    return 2 * yVec / sigma

    

