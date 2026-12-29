"""Measure divisive contrast adaptation with unrestricted retraining.

These fields exceed the 153-byte cap under Consensus weight recovery.
The program reports the length a complete candidate would take with
that recovery, without claiming that real-valued weights fit this limit.
"""
import numpy as np
import train_consensus as t
from .compound import source


def optical(images, pivot, phase):
    r,c = np.indices((28,28))
    u,v = np.indices((3,3))
    axis = np.fft.ifftn(np.eye(6).reshape(6,3,2), axes=(1,2)).reshape(6,6).astype('F')
    probes = np.exp(2j*np.pi*(v[:,:,None,None]*r/28 + u[:,:,None,None]*c/54))
    probes[:,:,:,[0,-1]] *= .5
    kernel = probes.reshape(9,784).astype('F').T.copy()
    out = []
    for j in range(0,len(images),192):
        x = images[j:j+192].astype('f')
        denom = x+1j*pivot if phase else x+pivot
        a,b = np.gradient(x,axis=(1,2))
        a, b = a/denom, b/denom
        ay, ax = np.gradient(a,axis=(1,2))
        by, bx = np.gradient(b,axis=(1,2))
        z = np.stack([(x*h).reshape(len(x),784)@kernel for h in (b-a,b-a,ay,by,ax,bx)],-1)
        out.append((z@axis).reshape(len(x),9,3,2).swapaxes(2,3).reshape(len(x),54).real.copy())
    return np.concatenate(out)


def main():
    for pivot, phase in [(20,False),(64,False),(128,False),(255,False),
                         (16,True),(50,True),(100,True),(200,True)]:
        raw = optical(t.images, pivot, phase)
        suffix = str(pivot) + ('j' if phase else '.')
        name = 'X*g(g(X)/(X+'+suffix+'))'
        for offset in [0,round(-float(raw[:t.n,0].mean())/756,1)]:
            field = name + (('+' if offset>0 else '')+str(offset) if offset else '')
            z = raw.copy()
            z[:,0] += 756*offset
            x = t.std(z)
            for i in range(113,60000,2111):
                X = t.images[i]
                denominator = X+(pivot*1j if phase else float(pivot))
                a = X*np.gradient(np.gradient(X)/denominator)+offset
                target = t.std(np.fft.irfftn(a).T[:3,:3].reshape(1,54))[0]
                np.testing.assert_allclose(x[i],target,atol=1.0e-5)
            model = t.train(x[:t.n], t.Y[:t.n], .00038,180)
            small = t.train(x[:t.n], t.Y[:t.n], .008,64)
            print(field,len(source(field,'?'*54)), t.counts(x,model), t.counts(x,small),flush=True)


if __name__ == '__main__':
    main()
