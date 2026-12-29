"""Independent NumPy/SciPy inference. Reads two model files and IDX images only."""
import argparse
import gzip
import hashlib
from pathlib import Path

import numpy as np
from scipy import ndimage, linalg
from scipy.interpolate import CubicSpline

Y, X = np.mgrid[:28, :28].astype(float)


def moments(batch, floor):
    mass = batch.sum((1, 2), keepdims=True).clip(min=1)
    weights = batch / mass
    def average(z):
        return (z * weights).sum((1, 2), keepdims=True)

    cx, cy = average(X), average(Y)
    var = average((Y - cy)**2).clip(min=1)
    shear = average((X - cx)*(Y - cy)) / var
    width = np.sqrt(average((X - cx - shear*(Y - cy))**2).clip(min=floor**2))
    return cx, cy, shear, width, np.sqrt(var)


def cosine_rows(data):
    return data / np.maximum(1e-6, np.linalg.norm(data, axis=1, keepdims=True))


def cells(coord):
    return np.maximum(0, 1 - np.abs(coord[..., None] - np.arange(5)))


def sketch_features(batch):
    cx, cy, tilt, sx, sy = moments(batch, 2.1)
    yy = (Y - 13.5)*sy/6
    xx = (X - 13.5)*sx/6 + tilt*yy
    pixels = ndimage.map_coordinates(batch.astype(float),
                np.broadcast_arrays(np.arange(len(batch))[:, None, None], yy+cy, xx+cx),
                order=1, mode='grid-constant').clip(0,255) / 255
    up, left = (np.maximum.accumulate(pixels, axis=i) for i in (1, 2))
    down, right = (np.flip(np.maximum.accumulate(np.flip(pixels, i), axis=i), i)
                   for i in (1, 2))
    dy, dx = np.gradient(pixels, axis=(1, 2))
    a, b = 2*np.abs(dx), 2*np.abs(dy)
    slanted = np.minimum(a, b)*np.sqrt(2)
    planes = [np.maximum(a-b, 0), slanted*(dx*dy < 0),
              np.maximum(b-a, 0), slanted*(dx*dy >= 0), pixels,
              (1-pixels)*left*up*right*down,
              (1-left)*up*right*down, (1-up)*left*right*down,
              (1-right)*left*up*down, (1-down)*left*up*right]
    interior = np.stack(planes, axis=1)[:, :, 1:-1, 1:-1]
    interp = cells((np.arange(1,27)-13.5)/4.68 + 2)
    pooled = (interp.T @ interior @ interp).reshape(len(batch), -1)
    blocks = np.split(pooled, [100,125,150], axis=1)
    return np.hstack([weight*np.sqrt(mat / (mat.sum(1,keepdims=True)+d).clip(min=1))
                      for mat, weight, d in zip(blocks, (1,.2,.3,.35), (0,0,36,50))])


def prototype_samples(codes):
    # Decode knots, interpolate via piecewise polynomials and rasterize by
    # evaluating point-to-segment distance over a pixel grid.
    state = np.array(codes, dtype=np.int64)
    series = []
    for _ in range(24):
        state = (1664525*state + 1013904223) % 2**32
        series.append(state / 2**32)
    lengths = (series[5]*7).astype(int) + 3
    turns = 2*np.array(series[6:15]) - 1
    turns[0] *= np.pi
    turns[1:] *= 2.45
    steps = np.exp(1j*np.cumsum(turns, axis=0)) * (.45+1.1*np.array(series[15:24]))
    points = np.pad(steps.cumsum(0).T, ((0,0),(1,0)))
    jitter = .24*np.random.default_rng(0).normal(size=(3,10,2))
    delta = jitter[..., 0] + 1j*jitter[..., 1]
    shifted = points[:, None, :] + np.vstack([delta,-delta])
    path = np.empty((len(codes),6,33), complex)
    for n in np.unique(lengths):
        mask = lengths == n
        poly = CubicSpline(np.arange(n+1), shifted[mask,:,:n+1], axis=2, bc_type='natural')
        path[mask] = poly(np.linspace(0,n,33))
    xy = np.stack((path.real,path.imag), axis=-1).reshape(-1,33,2)
    span = np.ptp(xy, axis=1, keepdims=True)
    scale = np.maximum(span, span.max(-1,keepdims=True)*[.78,.6])
    xy = 13.5 + 17*(xy-xy.min(1,keepdims=True)-span/2) / scale
    # Only points within two pixels of each segment can contribute ink.
    canvas = np.zeros((len(xy),28,28), np.uint8)
    for ids in np.array_split(np.arange(len(xy)), max(1, len(xy)//200)):
        current = np.zeros((len(ids),28,28))
        vertices = xy[ids].astype('f')
        for j in range(32):
            x, y = vertices[:,j].T[:,:,None,None]
            u, v = (vertices[:,j+1]-vertices[:,j]).T[:,:,None,None]
            dx, dy = X.astype('f')-x, Y.astype('f')-y
            t = np.clip((u*dx+v*dy)/(u*u+v*v+1e-8),0,1)
            distance = np.sqrt((dx-u*t)**2+(dy-v*t)**2)
            np.maximum(current, 1.85-distance, out=current)
        canvas[ids] = np.minimum(255,255*current).astype('u1')
    return np.vstack([sketch_features(chunk) for chunk in np.array_split(
        canvas, 1+len(canvas)//192)]).reshape(-1,6,250)


def sketch_head(raw):
    assert len(raw) == 20
    stream = ''.join(format(b,'08b') for b in raw)
    prefix = stream[:6]
    odd = 1 + 2*int(stream[6:20],2)
    ids = [int(prefix+stream[i:i+14],2)*pow(odd,-1,1048576) % 1048576
           for i in range(20,160,14)]
    samples = prototype_samples(np.arange(2048))
    anchors = samples.mean(1)
    center = anchors.mean(0)
    deviations = (samples-anchors[:,None,:]).reshape(-1,250)
    cov = np.cov(anchors.T, bias=True) + 4*np.cov(deviations.T, bias=True)
    vals, basis = np.linalg.eigh(cov)
    whitening = basis*(vals+.03*vals.max())**(-.275)
    guides = prototype_samples(ids).mean(1)
    weights = cosine_rows((guides-center) @ whitening)
    return center, whitening @ weights.T


def rays(images):
    """Eight directions. Pixels on the ray exclude the query pixel."""
    result = []
    for k in range(4):
        img = np.rot90(images, k, axes=(1,2))
        east, se = np.zeros_like(img), np.zeros_like(img)
        east[:, :, :-1] = np.maximum.accumulate(img[:, :, :0:-1], axis=-1)[:, :, ::-1]
        for row in reversed(range(27)):
            se[:, row, :-1] = np.maximum(img[:, row+1, 1:], se[:, row+1, 1:])
        for direction in (east, se):
            result.append(np.rot90(direction, -k, axes=(1,2))[:, 1:-1, 1:-1])
    return np.stack(result, axis=-1)


def paired_features(batch):
    cx, cy, shear, sx, sy = moments(batch, 2.35)
    fy = Y[1:-1,1:-1]-cy
    fx = X[1:-1,1:-1]-cx-shear*fy
    bx, by = cells(2+1.4*fx/sx), cells(2+1.4*fy/sy)
    weights = (by[..., :, None]*bx[..., None, :]).reshape(len(batch),676,25)
    kernel = np.outer([.25,1,.25], [-1,0,1])

    def gradient(filt):
        return ndimage.correlate(batch, filt[None,:,:], output=float)[:,1:-1,1:-1]

    gx = gradient(kernel)
    gy = (gradient(kernel.T) + shear*gx)*sy
    gx *= sx
    theta = (np.arctan2(gy,gx)*6/np.pi)[...,None]
    delta = np.abs((theta-np.arange(6)+3) % 6-3)
    ori = np.maximum(0,1-delta)*np.hypot(gx,gy)[...,None]
    blocked = rays(batch)
    area = (blocked >= 96).mean(axis=-1,keepdims=True)
    bg = (1-batch[:,1:-1,1:-1,None]/255) * (area >= .5)
    directions = np.concatenate([(1-blocked/255)*area**2, area**4], axis=-1)*bg
    feats = np.concatenate([ori,directions],axis=-1).reshape(len(batch),676,15)
    hist = np.sqrt(weights.swapaxes(1,2) @ feats)

    def normalize(block):
        flat = block.reshape(len(batch),-1)
        return flat / (np.linalg.norm(flat, axis=1, keepdims=True)+1e-6)

    return np.hstack([normalize(hist[:,:,:6]),.6*normalize(hist[:,:,6:])])


def feature_rows(fn, images):
    return np.vstack([fn(images[i:i+128]) for i in range(0,len(images),128)])


def paired_head(raw):
    assert len(raw) == 29
    # Recover the 18 row indices starting at the least significant bit.
    widths = np.rint(224/18+np.linspace(1.5,-1.5,18)).astype(int)
    assert sum(widths) == 224
    indices = []
    bits = int.from_bytes(raw[1:], 'little')
    for width in widths:
        bits, index = divmod(bits, 2**int(width))
        indices.append(index)
    bank = np.random.default_rng(raw[0]).normal(size=(max(indices)+1,10))[indices]
    centered = bank - bank.mean(1, keepdims=True)
    rows = np.rint((centered / bank.std(1,keepdims=True)**.6).astype('f')*20).clip(-64,64)
    # The random stream and its consumption order are part of the format.
    n = 4096
    rng = np.random.default_rng(147)
    freq = np.arange(1,7)
    basis = np.cos(freq[:,None]*np.pi*np.linspace(0,1,200))
    path = (rng.normal(size=(n,2,6)) / freq**1.25) @ basis
    path = (path-path.mean(2,keepdims=True)) / path.std(2,keepdims=True)
    widths = rng.uniform(6,20,(n,1))

    def draw():
        pts = path + (rng.normal(size=(n,2,3)) @ basis[:3])*.0405
        x, y = np.moveaxis((pts - pts.min(2, keepdims=True))/np.ptp(pts,axis=2,keepdims=True)-.5,1,0)
        x *= widths * rng.uniform(.82,1.18,(n,1))
        y *= 20
        x += y*rng.uniform(-.5,.5,(n,1))
        ox, oy = np.moveaxis(rng.uniform(13,14,(n,2,1)),1,0)
        grid = np.zeros((n,28,28),'f')
        grid[np.arange(n)[:,None],np.rint(y+oy).astype(int).clip(0,27),
             np.rint(x+ox).astype(int).clip(0,27)] = 1
        blurred = ndimage.gaussian_filter(grid,1,axes=(1,2))
        return (blurred*rng.uniform(450,1450,(n,1,1))).clip(0,255).astype('u1')

    a, b = [feature_rows(paired_features, draw()) for _ in range(2)]
    z = a+b
    middle = z.mean(0)/2
    z -= 2*middle
    scatter = (a-b).T @ (a-b)
    scatter += np.eye(len(scatter)) * .1 * np.diag(scatter).mean()
    # Whiten the generalized eigenproblem via a Cholesky factorization.
    inv = linalg.solve_triangular(np.linalg.cholesky(scatter),np.eye(len(scatter)),lower=True)
    _, axes = np.linalg.eigh(inv @ (z.T @ z) @ inv.T)
    principal = inv.T @ axes[:, :-19:-1]
    signs = np.sign(principal[np.abs(principal).argmax(0),np.arange(18)])
    return middle, (principal*signs/np.linalg.norm(principal, axis=0)) @ rows


def run():
    models = Path(__file__).resolve().parents[1]
    work = models.parent / ".work"
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', type=Path, default=models)
    parser.add_argument('--data', type=Path, default=work / 'mnist')
    parser.add_argument('--out', type=Path, default=work / 'reference')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for model, head, func in [('sketch',sketch_head,sketch_features),
                              ('paired',paired_head,paired_features)]:
        center, matrix = head((args.models/model/'model.bin').read_bytes())
        for prefix, start, name in [('t10k',0,'mnist'), ('qmnist-test',10000,'qmnist50k')]:
            with gzip.open(args.data/(prefix+'-images-idx3-ubyte.gz')) as f:
                images = np.frombuffer(f.read(), 'u1', offset=16).reshape(-1,28,28)[start:]
            desc = feature_rows(func,images)
            scores = (desc-center) @ matrix
            assert np.isfinite(scores).all()
            pred = scores.argmax(1).astype('u1').tobytes()
            filename = f'{name}-{model}.u8'
            (args.out/filename).write_bytes(pred)
            print(filename, len(pred), hashlib.sha256(pred).hexdigest(), flush=True)


if __name__ == '__main__':
    run()
