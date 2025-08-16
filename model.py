import numpy as np
def mySolver(H, A,_lambda):
    print(A.shape)
    print(H.shape)
    n = H.shape[0]
    t = 0
    e = 1e-2
    max_iter = 100
    I = np.eye(n)
    S = np.zeros((n, n))
    G = np.zeros((n, n))
    F = np.zeros((n, n))
    r1 = 1
    r2 = 1
    Y1 = S.copy()
    Y2 = S.copy()
    D = H.sum(axis=0)
    phi = np.diag(D) - H


    omega=A


    inv_part = np.linalg.inv(2 * phi + (r1 + r2) * I)

    while t < max_iter:
        t += 1

        # update S
        St = S.copy()
        P1 = r1*F+r2*G-Y1-Y2
        S = inv_part @ P1



        # update F
        Ft = F.copy()
        F = S + Y2 / r2
        F = np.minimum(np.maximum((F + F.T) / 2, 0), 1)


        # update G
        Gt = G.copy()
        P2=2*_lambda*np.sum(A,axis=0)+Y1+r1*S
        P3=2*_lambda*np.sum(omega,axis=0)+r1*np.ones_like(H)
        G=P2/P3


        # update Y
        Y1t = Y1.copy()
        residual1 = S-G
        Y1 = Y1t + r1 * residual1

        Y2t = Y2.copy()
        residual2 = S-F
        Y2 = Y2t + r2 * residual2




        diffC = np.abs(np.linalg.norm(S - St, 'fro') / np.linalg.norm(St, 'fro'))
        diffE = np.abs(np.linalg.norm(G - Gt, 'fro') / np.linalg.norm(Gt, 'fro'))
        diffF = np.abs(np.linalg.norm(F - Ft, 'fro') / np.linalg.norm(Ft, 'fro'))
        diffY1 = np.abs(np.linalg.norm(residual1, 'fro') / np.linalg.norm(Y1t, 'fro'))
        diffY2 = np.abs(np.linalg.norm(residual2, 'fro') / np.linalg.norm(Y2t, 'fro'))




        if max([diffC, diffE, diffF, diffY1, diffY2]) < e:
            break
    #print(C)
    return F, t
    
def mySolver1(H, A,_lambda):
    print(A.shape)
    print(H.shape)
    n = H.shape[0]
    t = 0
    e = 1e-2
    max_iter = 100
    I = np.eye(n)
    S = np.zeros((n, n))
    G = np.zeros((n, n))
    F = np.zeros((n, n))
    r1 = 1
    r2 = 1
    Y1 = S.copy()
    Y2 = S.copy()
    D = H.sum(axis=0)
    phi = np.diag(D) - H


    omega=A


    inv_part = np.linalg.inv(2 * phi + (r1 + r2) * I)

    while t < max_iter:
        t += 1

        # update S
        St = S.copy()
        P1 = r1*F+r2*G-Y1-Y2
        S = inv_part @ P1



        # update F
        Ft = F.copy()
        F = S + Y2 / r2
        #F = np.minimum(np.maximum((F + F.T) / 2, 0), 1)


        # update G
        Gt = G.copy()
        P2=2*_lambda*np.sum(A,axis=0)+Y1+r1*S
        P3=2*_lambda*np.sum(omega,axis=0)+r1*np.ones_like(H)
        G=P2/P3


        # update Y
        Y1t = Y1.copy()
        residual1 = S-G
        Y1 = Y1t + r1 * residual1

        Y2t = Y2.copy()
        residual2 = S-F
        Y2 = Y2t + r2 * residual2




        diffC = np.abs(np.linalg.norm(S - St, 'fro') / np.linalg.norm(St, 'fro'))
        diffE = np.abs(np.linalg.norm(G - Gt, 'fro') / np.linalg.norm(Gt, 'fro'))
        diffF = np.abs(np.linalg.norm(F - Ft, 'fro') / np.linalg.norm(Ft, 'fro'))
        diffY1 = np.abs(np.linalg.norm(residual1, 'fro') / np.linalg.norm(Y1t, 'fro'))
        diffY2 = np.abs(np.linalg.norm(residual2, 'fro') / np.linalg.norm(Y2t, 'fro'))




        if max([diffC, diffE, diffF, diffY1, diffY2]) < e:
            break
    #print(C)
    return F, t

def LWEA(H, A,_lambda):
    n = A.shape[0]
    t = 0
    e = 1e-2
    max_iter = 100
    I = np.eye(n)
    C = np.zeros((n, n))
    E = np.zeros((n, n))
    F = np.zeros((n, n))
    r1 = 1
    r2 = 1
    Y1 = A.copy()
    Y2 = C.copy()
    D = H.sum(axis=0)
    phi = np.diag(D) - H
    inv_part = np.linalg.inv(2 * phi + (r1 + r2) * I)

    while t < max_iter:
        t += 1

        # update C
        Ct = C.copy()
        P1 = A - E + Y1 / r1
        P2 = F - Y2 / r2
        C = inv_part @ (r1 * P1 + r2 * P2)

        # update E
        Et = E.copy()
        residual1 = A - C
        E = r1 * residual1 + Y1
        E = E / ( _lambda + r1)

        #v0
        E[H > 0] = 0

        # update F
        Ft = F.copy()
        F = C + Y2 / r2
        F = np.minimum(np.maximum((F + F.T) / 2, 0), 1)

        # update Y
        Y1t = Y1.copy()
        residual1 = A - C - E
        Y1 = Y1t + r1 * residual1

        Y2t = Y2.copy()
        residual2 = C - F
        Y2 = Y2t + r2 * residual2

        def newDivide(a,b):
            return  np.divide(a, b, out=np.zeros_like(a), where=b!=0)
        #
        # diffC = np.abs(newDivide(np.linalg.norm(C - Ct, 'fro') ,np.linalg.norm(Ct, 'fro')))
        # diffE = np.abs(newDivide(np.linalg.norm(E - Et, 'fro'), np.linalg.norm(Et, 'fro')))
        # diffF = np.abs(newDivide(np.linalg.norm(F - Ft, 'fro'), np.linalg.norm(Ft, 'fro')))
        # diffY1 = np.abs(newDivide(np.linalg.norm(residual1, 'fro'), np.linalg.norm(Y1t, 'fro')))
        # diffY2 = np.abs(newDivide(np.linalg.norm(residual2, 'fro'), np.linalg.norm(Y2t, 'fro')))
        diffC = np.abs(np.linalg.norm(C - Ct, 'fro') / np.linalg.norm(Ct, 'fro'))
        diffE = np.abs(np.linalg.norm(E - Et, 'fro') / np.linalg.norm(Et, 'fro'))
        diffF = np.abs(np.linalg.norm(F - Ft, 'fro') / np.linalg.norm(Ft, 'fro'))
        diffY1 = np.abs(np.linalg.norm(residual1, 'fro') / np.linalg.norm(Y1t, 'fro'))
        diffY2 = np.abs(np.linalg.norm(residual2, 'fro') / np.linalg.norm(Y2t, 'fro'))

        if max([diffC, diffE, diffF, diffY1, diffY2]) < e:
            break
    #print(C)
    return C, E, t