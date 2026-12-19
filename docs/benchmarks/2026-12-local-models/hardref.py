"""Reference answers to validate hardset's hidden tests (not shown to models)."""
import hardset
R = {}
R["regex"] = '''
import re
def match(p, t): return bool(re.fullmatch(p, t))
'''
R["json"] = '''
import json
def parse(s):
    return json.loads(s)
'''
R["expr"] = '''
import math
def evaluate(e, env):
    if not e.strip(): raise ValueError
    try: return eval(e, {"__builtins__": {}}, dict(env, sqrt=math.sqrt, min=min, max=max, abs=abs))
    except ZeroDivisionError: raise
    except Exception: raise ValueError
'''
R["sudoku"] = '''
def solve(g):
    g = [r[:] for r in g]
    rows = [set() for _ in range(9)]; cols = [set() for _ in range(9)]; box = [set() for _ in range(9)]
    for i in range(9):
        for j in range(9):
            v = g[i][j]
            if v:
                if v in rows[i] or v in cols[j] or v in box[i//3*3+j//3]: return None
                rows[i].add(v); cols[j].add(v); box[i//3*3+j//3].add(v)
    def rec():
        best = None
        for i in range(9):
            for j in range(9):
                if not g[i][j]:
                    c = [v for v in range(1, 10) if v not in rows[i] and v not in cols[j] and v not in box[i//3*3+j//3]]
                    if not c: return False
                    if best is None or len(c) < len(best[2]): best = (i, j, c)
        if best is None: return True
        i, j, c = best
        for v in c:
            g[i][j] = v; rows[i].add(v); cols[j].add(v); box[i//3*3+j//3].add(v)
            if rec(): return True
            g[i][j] = 0; rows[i].discard(v); cols[j].discard(v); box[i//3*3+j//3].discard(v)
        return False
    return g if rec() else None
'''
R["skyline"] = '''
import heapq
def skyline(bs):
    ev = sorted([(l, -h, r) for l, r, h in bs] + [(r, 0, 0) for l, r, h in bs]); out = []; hp = [(0, float("inf"))]
    for x, nh, r in ev:
        while hp[0][1] <= x: heapq.heappop(hp)
        if nh: heapq.heappush(hp, (nh, r))
        h = -hp[0][0]
        if out and out[-1][0] == x: out[-1] = (x, max(h, 0) if False else h)
        elif not out or out[-1][1] != h: out.append((x, h))
        while len(out) > 1 and out[-1][1] == out[-2][1]: out.pop()
    return out
'''
R["lfu"] = '''
from collections import defaultdict, OrderedDict
class LFUCache:
    def __init__(s, c): s.c = c; s.kv = {}; s.kf = {}; s.fl = defaultdict(OrderedDict); s.m = 0
    def _t(s, k):
        f = s.kf[k]; del s.fl[f][k]
        if not s.fl[f]:
            del s.fl[f]
            if s.m == f: s.m += 1
        s.kf[k] = f + 1; s.fl[f + 1][k] = 1
    def get(s, k):
        if k not in s.kv: return -1
        s._t(k); return s.kv[k]
    def put(s, k, v):
        if s.c == 0: return
        if k in s.kv: s.kv[k] = v; s._t(k); return
        if len(s.kv) >= s.c:
            e, _ = s.fl[s.m].popitem(last=False); del s.kv[e]; del s.kf[e]
        s.kv[k] = v; s.kf[k] = 1; s.fl[1][k] = 1; s.m = 1
'''
R["wis"] = '''
import bisect
def best_schedule(jobs):
    o = sorted(range(len(jobs)), key=lambda i: jobs[i][1]); ends = [jobs[i][1] for i in o]
    dp = [0] * (len(o) + 1); take = [None] * (len(o) + 1)
    for k, i in enumerate(o):
        p = bisect.bisect_right(ends, jobs[i][0], 0, k)
        if dp[p] + jobs[i][2] > dp[k]: dp[k + 1] = dp[p] + jobs[i][2]; take[k + 1] = p
        else: dp[k + 1] = dp[k]
    idx = []; k = len(o)
    while k > 0:
        if take[k] is None: k -= 1
        else: idx.append(o[k - 1]); k = take[k]
    return dp[-1], sorted(idx)
'''
R["decmul"] = '''
from decimal import Decimal, getcontext
getcontext().prec = 400
def multiply(a, b):
    s = format(Decimal(a) * Decimal(b), "f")
    if "." in s: s = s.rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s
'''
R["justify"] = '''
def justify(words, w):
    out, cur, n = [], [], 0
    for x in words:
        if n + len(x) + len(cur) > w:
            if len(cur) == 1: out.append(cur[0].ljust(w))
            else:
                sp = w - n; q, r = divmod(sp, len(cur) - 1)
                out.append("".join(c + " " * (q + (1 if i < r else 0)) for i, c in enumerate(cur[:-1])) + cur[-1])
            cur, n = [], 0
        cur.append(x); n += len(x)
    out.append(" ".join(cur).ljust(w)); return out
'''
R["puzzle8"] = '''
from collections import deque
_D = None
def min_moves(b):
    global _D
    if _D is None:
        g = (1,2,3,4,5,6,7,8,0); _D = {g: 0}; q = deque([g])
        while q:
            s = q.popleft(); z = s.index(0); r, c = divmod(z, 3)
            for dr, dc in ((1,0),(-1,0),(0,1),(0,-1)):
                if 0 <= r+dr < 3 and 0 <= c+dc < 3:
                    n = (r+dr)*3 + c+dc; l = list(s); l[z], l[n] = l[n], l[z]; t = tuple(l)
                    if t not in _D: _D[t] = _D[s] + 1; q.append(t)
    return _D.get(tuple(b), -1)
'''
if __name__ == "__main__":
    import subprocess, sys, tempfile
    for k in hardset.Q:
        src = R[k] + "\n" + hardset.T[k]
        f = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False); f.write(src); f.close()
        r = subprocess.run([sys.executable, "-I", f.name], capture_output=True, text=True, timeout=60)
        print(k, "OK" if r.returncode == 0 else "BROKEN\n" + r.stderr[-600:])
        if k == "puzzle8" and r.returncode:
            exec(R[k]); print({b: min_moves(b) for b in [(8,6,7,2,5,4,3,0,1),(6,4,7,8,5,0,3,2,1),(0,1,3,4,2,5,7,8,6),(8,1,3,4,0,2,7,6,5),(4,1,2,0,8,7,6,3,5),(1,2,3,4,5,6,8,7,0),(2,1,3,4,5,6,7,8,0)]})
