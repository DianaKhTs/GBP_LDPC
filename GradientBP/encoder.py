"""GF(2) generator construction and codeword encoding."""
import numpy as np
import galois as ga

GF2 = ga.GF(2)

def ConstructGeneratorMatrix(H):
    H = GF2(H)
    G = H.null_space()
    assert np.all(G @ H.T == 0)
    return G

def GenerateMsg(batch, k):
    return GF2.Random((batch, k))

def GenerateCodeword(G, u):
    k, n = G.shape
    return u @ G
    
def Encode(H):
    G = ConstructGeneratorMatrix(H)
    k, n = G.shape
    
    u = GenerateMsg(batch=1, k=k)
    codeword = GenerateCodeword(G,u)
    print("Generator Matrix G:")
    print(G)
    print("\nCodeword:")
    print(codeword)
    return codeword
    
