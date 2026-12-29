"""Compare independent responses for the ink and derivative channels.

Use the same 50,000 training and 10,000 validation images throughout.
"""
import numpy as np
import train_consensus as t

def basis(images, front, edge):
    """Project a brightness-weighted curvature map onto 54 Fourier features."""
    r, c = np.indices((28, 28))
    u, v = np.indices((3, 3))
    channel = np.fft.ifftn(np.eye(6).reshape(6, 3, 2), axes=(1,2)).reshape(6, 6).astype('F')
    response = np.exp(2j*np.pi*(v[:,:,None,None]*r/28 + u[:,:,None,None]*c/54))
    response[:,:,:,[0,-1]] *= .5
    kernel = np.stack([response.real, response.imag]).reshape(18, 784).astype('f').T.copy()
    out = []
    for i in range(0, len(images), 192):
        x = images[i:i+192].astype('f')
        gain = x if front == 1 else x**front
        guide = x if edge == 1 else x**edge
        a, b = np.gradient(guide, axis=(1, 2))
        ay, ax = np.gradient(a, axis=(1, 2))
        by, bx = np.gradient(b, axis=(1, 2))
        z = np.stack([(gain*h).reshape(len(x), 784)@kernel for h in (b-a,b-a,ay,by,ax,bx)], -1)
        values = (z[:,:9] + 1j*z[:,9:])@channel
        out.append(values.reshape(len(x),9,3,2).swapaxes(2,3).reshape(len(x),54).real.copy())
    return np.concatenate(out)

def field(front, edge, offset=0):
    def term(power):
        return "X" if power == 1 else f"X**.{round(10*power)}"
    return term(front)+"*g(g("+term(edge)+"))"+("+"+str(offset) if offset else "")

def source(expr, text):
    return ("from numpy import*;g=gradient;p=argmin(47**c_[6:16]%[*b'" + text
            + "']@fft.irfftn("+expr+").T[:3,:3].flat)").encode("ascii")

def verify(x, p, q, offset):
    chosen = np.arange(11, len(x), 1137)
    for i in chosen:
        v = t.images[i].astype(float)
        raw = v**p*np.gradient(np.gradient(v**q)) + offset
        result = np.fft.irfftn(raw).T[:3,:3].flatten()
        np.testing.assert_allclose(x[i], t.std(result[None])[0], atol=8e-6)

def teacher():
    for front, edge in [(1,1), (1,.8), (.8,1), (1,.5), (.5,1), (1,.2), (.2,1), (1,.9), (.9,1)]:
        z = basis(t.images, front, edge)
        # Shift the DC term by the mean training response rounded to the nearest integer.
        dc = round(-float(z[:t.n,0].mean())/756)
        for k in (0, dc) if front*edge != 1 else (0,475):
            y = z.copy()
            y[:,0] += k * 756.
            x = t.std(y)
            verify(x, front, edge, k)
            values = []
            for reg in [.00038, .008]:
                w = t.train(x[:t.n], t.Y[:t.n], reg, 180 if reg < .001 else 64)
                values.append(t.counts(x,w))
            expr = field(front, edge, k)
            print(expr, len(source(expr,'?'*54)), values, flush=True)

if __name__ == "__main__":
    teacher()
