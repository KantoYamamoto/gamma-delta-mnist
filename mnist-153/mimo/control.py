"""Pair gamma and uncorrected inputs under the exact same weight decoder."""
from .compact import maps, learn, check, generate, t


def run(cases=((1,0), (1,204), (.8,204))):
    for q, shift in cases:
        expr,x = maps(q, shift)
        params = t.learner(x)
        print(expr,t.counts(x,params[0]),flush=True)
        for seed in [50,59]:
            ids,hits = learn(x,params,0,-1,seed)
            payload = generate(expr,0,-1,ids)
            assert check(payload, 157 if q != 1 else 153) == hits[1]
            print('trained',expr,seed,len(payload),hits,flush=True)


if __name__ == '__main__':
    run()
