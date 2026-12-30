"""Exact component tests for the block multiplier and the rounding argument.
This script does not search for a global FEI extremizer.
"""
import itertools
import json
import math
import random
import sys
from math import log2


def fwht(f):
    a = list(f)
    h = 1
    while h < len(a):
        for i in range(0, len(a), h * 2):
            for j in range(i, i+h):
                a[j], a[j+h] = a[j]+a[j+h], a[j]-a[j+h]
        h *= 2
    return a

def submasks(x):
    y = x
    while True:
        yield y
        if not y:
            return
        y = (y-1) & x


from collections import Counter
from fractions import Fraction
from math import factorial
from itertools import product

def partitions_for_complement(shape, bad):
    if not bad:
        return [tuple(tuple(range(x)) for x in shape)]
    out = []
    for j in range(len(shape)):
        for p in sorted({b[:j] for b in bad}):
            missing = sorted(set(range(shape[j]))-{b[j] for b in bad if b[:j] == p})
            if missing:
                out.append(tuple((i,) for i in p)+(tuple(missing),)+
                           tuple(tuple(range(d)) for d in shape[j+1:]))
    return out

def check_complements():
    tested = 0
    for shape in [(2,),(3,3),(2,3,2),(2,2,2,2)]:
        cells = list(product(*(range(x) for x in shape)))
        for mask in range(1 << len(cells)):
            bad = {cell for i,cell in enumerate(cells) if mask & (1<<i)}
            boxes = partitions_for_complement(shape,bad)
            assert len(boxes) <= 1+len(shape)*len(bad)
            left = [x for box in boxes for x in product(*box)]
            assert len(set(left)) == len(left)
            assert set(left) == set(cells)-bad
            tested += 1
    return tested

def flip_bins(assign, M):
    bins = [0]*M
    for j,b in enumerate(assign):
        bins[b] |= 1<<j
    return bins

def label_counts(bins):
    return [sum(wt[x&b] % 2 for b in bins) for x in range(N)]

def two_B(f,bins):
    return [sum(y-f[x^a] for a in bins) for x,y in enumerate(f)]

def check_grid(f,k,d,assign,M):
    w = fwht(f)
    levels = sorted({wt[x] for x,v in enumerate(w) if v and k < wt[x] <= d})
    bins = flip_bins(assign,M)
    z = label_counts(bins)
    Q = 1
    g = f[:]
    for ell in levels:
        g = [2*ell*y-j for y,j in zip(g,two_B(g,bins))]
        Q *= 2*(ell-k)
    wg = fwht(g)
    err = 0
    for s,v in enumerate(w):
        pred = v
        for ell in levels:
            pred *= 2*(ell-z[s])
        assert wg[s] == pred
        if wt[s] >= k:
            loss = (pred-int(wt[s] == k)*Q*v)**2
            if wt[s] <= d and z[s] == wt[s]:
                assert not loss
            bound = 4*d**(2*len(levels)) if wt[s] <= d else (M+d)**(2*len(levels))
            assert loss <= bound*Q*Q*v*v
            err += loss
    # Independent inverse transform for the error in function space.
    wh = [wg[x] if wt[x]<k else (Q*w[x] if wt[x]==k else 0) for x in range(N)]
    nh = fwht(wh)
    assert sum((N*v-h)**2 for v,h in zip(g,nh)) == N*err
    return len(levels)

def verify_hash():
    count = 0
    for M in [1,2,3,4]:
        predicted = Counter({0:1})
        for d in range(1,8):
            q = Counter()
            for c,v in predicted.items():
                if c: q[c-1] += c*v
                if c<M: q[c+1] += (M-c)*v
            predicted = q
            actual = Counter()
            for t in product(range(M),repeat=d):
                parity = 0
                for x in t:
                    parity ^= 1<<x
                actual[bin(parity).count("1")] += 1
                count += 1
            assert actual == predicted
            assert 2*M*(M**d-actual[d]) <= M**d*d*(d-1)
            if M == d: assert actual[d] == factorial(d)
    return count

def verify_rounding(k,rng):
    # Make a degree k integer-valued function plus rational perturbations.
    # The argument uses exact integers with a common denominator B.
    B = 1<<(6*k+3*n)
    ids = [s for s in range(N) if wt[s]==k]
    pick = rng.sample(ids,min(len(ids),1+rng.randrange(3)))
    g = [sum(int(x&s==s) for s in pick) for x in range(N)]
    c = [rng.randrange(-3,4) if wt[s]<=k else 0 for s in range(N)]
    h = [B*v+t for v,t in zip(g,fwht(c))]
    a = fwht(h)
    E = sum(v*v for v in c)
    assert sum((x-B*y)**2 for x,y in zip(h,g)) == N*E
    assert all(x%N==0 for x in a)
    a = [x//N for x in a]
    assert all(not x or wt[s]<=k for s,x in enumerate(a))
    tauinv = 8*36**k
    assert sum(a[s]**2 for s in ids) <= B*B
    tiny = {s for s in ids if a[s]**2 * tauinv <= B*B}
    assert tiny == set(ids)-set(pick)
    assert sum(a[s]**2 for s in tiny) <= E
    tested = 0
    for _ in range(9):
        bins = flip_bins([rng.randrange(k+1) for i in range(n)],k+1)[:k]
        u = h[:]
        v = g[:]
        for mask in bins:
            u = [x-u[i^mask] for i,x in enumerate(u)]
            v = [x-v[i^mask] for i,x in enumerate(v)]
        keep = [s for s in ids if all(wt[s&b]==1 for b in bins)]
        m = sum(a[s]**2 for s in keep)
        assert sum(x*x for x in u) == (N*m << (2*k))
        assert sum((x-B*y)**2 for x,y in zip(u,v)) <= (N*E << (2*k))
        assert sum(x**4 for x in u) <= (N*9**k*m*m << (4*k))
        if set(keep) <= tiny:
            assert m <= 2*E
        tested += 1
    return tested

print("box complements",check_complements(),flush=True)
print("hash tuples",verify_hash(),flush=True)
rng=random.Random(0x12302026)
hist=Counter()
boxchecks=0
for n in range(1,8):
    N=1<<n
    wt=[bin(x).count("1") for x in range(N)]
    for k in range(1,n+1):
        for _ in range(16):
            boxchecks += verify_rounding(k,rng)
        for d in sorted({k,n,(n+k)//2}):
            for it in range(48):
                f = [rng.choice((-1,1)) for x in range(N)]
                if it % 4 == 0: f = [1]+[-1]*(N-1)
                if it % 4 == 1:
                    u = rng.randrange(N) & ~1
                    v = rng.randrange(N) & ~1
                    f = [(-1)**wt[x&(u if x&1 else v)] for x in range(N)]
                M = [1,2,3,4,n+1,17][it%6]
                bins = [rng.randrange(M) for _ in range(n)]
                hist[check_grid(f,k,d,bins,M)] += 1
print("top projection checks",boxchecks,flush=True)
print("grid calculations by filter degree",sorted(hist.items()),sum(hist.values()),flush=True)
print("Complete",flush=True)
