"""Refit edge responses under a 153-byte cap. Run beside compound.py."""
import numpy as np
import train_consensus as t
from .compound import basis, field, source

def maps(q, adjust):
    raw = basis(t.images, 1, q)
    expr = field(1, q)
    if isinstance(adjust,str):
        u,v = np.indices((3,3))
        r,c = np.indices((28,28))
        probe = np.cos(2*np.pi*(u[:,:,None,None]*c/54 + v[:,:,None,None]*r/28))
        probe[:,:,:,[0,-1]] *= .5
        ink = t.images if adjust == 'X' else ~t.images
        raw[:,::6] += ink.reshape(-1,784).astype('f') @ probe.reshape(9,784).T.astype('f').copy()
    elif adjust:
        raw[:,0] += 756*adjust
    if adjust:
        expr += '+' + str(adjust)
    x = t.std(raw)
    for i in [999, 1416, 2203]:
        X = t.images[i]
        z = X*np.gradient(np.gradient(X.astype(float)**q))
        if isinstance(adjust,str):
            z += X if adjust == 'X' else ~X
        else:
            z += adjust
        np.testing.assert_allclose(x[i], t.std(np.fft.irfftn(z).T[:3,:3].reshape(1,54))[0], atol=1e-5)
    return expr, x

def generate(expr, first, sign, ids):
    text = bytes(t.chars[ids].astype('B')).decode('ascii')
    base = source(expr, text).decode('ascii')
    if first:
        base = base.replace('47**c_[6:16]%', '').replace("']@",f"']**c_[{first}:{first+10}]@")
    if sign == 1:
        base = base.replace('argmin','argmax')
    return base.encode('ascii')

def table(first, sign):
    if not first:
        return -sign*t.table()
    w = (t.chars[:,None]**np.arange(first, first+10)).astype('d')
    w -= w.mean(1,keepdims=True)
    w *= sign*.5/w.std()
    return w.astype('f')

def learn(x, params, first, sign, seed):
    b = table(first,sign)
    top, rng = t.seed(x,b,*params,seed)
    hit = t.homeostasis(x,b,top[:1],rng,steps=17,N=42)
    best = t.make(x,b,hit[None],rng,51,26)
    return best, t.counts(x,b[best])

def check(program, limit=153):
    assert len(program) <= limit and all(32<=a<=126 for a in program)
    payload = compile(program, '<submission>', 'exec')
    pred=[]
    for image in t.images[t.n:]:
        scope={'X':image}
        exec(payload,scope)
        pred.append(scope['p'])
    return int((pred == t.Y[t.n:]).sum())

def main():
    chosen = []
    for q, adjustment, first, sign in [(1,475,0,-1),(.8,0,0,-1),(.8,'~X',9,1),(.5,'X',14,1)]:
        expr,x = maps(q,adjustment)
        params = t.learner(x)
        ref = t.train(x[:t.n],t.Y[:t.n],.008,64)
        print(expr,t.counts(x,params[0]),t.counts(x,ref),flush=True)
        for seed in [50,59]:
            ids, counts = learn(x,params,first,sign,seed)
            program = generate(expr,first,sign,ids)
            print('trained',expr,seed,len(program),counts,flush=True)
            assert len(program) <= 153
            if q != 1:
                chosen.append((counts[0], counts[1], program))
    _, val, program = max(chosen, key=lambda c:c[0])
    assert check(program)==val
    print('verified',val,program.decode('ascii'),flush=True)
    with open('mimo/optical.py','wb') as f:
        f.write(program)

if __name__=='__main__':
    main()
