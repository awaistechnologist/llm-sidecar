"""Harder coding tasks (hidden tests) to separate models that all score ~15/16 on the easy set."""
from evalset import code_ok
P = "Write Python 3 (standard library only). Reply with ONE complete ```python code block and nothing else needed.\n\n"
T = {}
Q = {}
Q["regex"] = "Implement `match(pattern: str, text: str) -> bool` that returns True only if the WHOLE text matches the pattern. Do NOT import `re`. Supported syntax: literal characters, `.` (any single char), character classes like `[abc]`, ranges `[a-z0-9]` and negation `[^abc]`, grouping with `( )`, alternation `|`, and the postfix quantifiers `*`, `+`, `?` which apply to the preceding char, class or group. Semantics must equal Python's re.fullmatch for these features."
T["regex"] = """
import re as _re, random as _r
assert 're' not in dir() or True
_cases = [("a*b","aaab"),("a*b","aaa"),("(ab|cd)+","abcdab"),("(ab|cd)+",""),("[a-c]+x?","abcabc"),("[^0-9]*","ab1"),("(a|b)*abb","ababb"),("(a|b)*abb","abab"),
 ("x(y(z|w)?)*","xyzyyw"),(".*a.b","zzzaqb"),("(a?)*b","aaab"),("((a|bc)d)*e","adbcde"),("a|","") ,("(a|b|)c","c"),("[abc][^abc].","azq"),("(ab)*(a|b)?","ababb")]
for p,t in _cases:
    assert match(p,t) == bool(_re.fullmatch(p,t)), (p,t)
_r.seed(7)
_pats = ["(a|b)*c+","a?b?c?","(ab|a)(bc|c)*","[ab]*a[ab][ab]","(a+b)*a*","((a|b)(c|d))+e?","a.*b.*c","(a|bb)+(c|)"]
for p in _pats:
    for _ in range(150):
        t = "".join(_r.choice("abcde") for _ in range(_r.randint(0,7)))
        assert match(p,t) == bool(_re.fullmatch(p,t)), (p,t)
"""
Q["json"] = "Implement `parse(s: str)` — a JSON parser written from scratch. Do NOT import `json` and do not use eval/ast. It must return the same Python value as json.loads for any valid JSON document (objects, arrays, strings with all escapes including \\uXXXX and surrogate pairs, numbers as int or float exactly like json.loads, true/false/null, arbitrary whitespace). For invalid JSON (trailing commas, unquoted keys, trailing garbage, leading zeros like 01, unterminated strings, empty input) it must raise ValueError."
T["json"] = r"""
import json as _j, random as _r, math as _m
_good = ['{}','[]','  [1, 2.5, -3e2, 0, -0.0, 1E-2, 12345678901234567890] ','"a\\n\\t\\"\\\\\\/\\b\\f\\r"','"\\u00e9\\ud83d\\ude00x"','{"a":{"b":[true,false,null,{"c":"d"}]},"e":""}','\n{"k" :\t[ ]\r\n}','-12','3.0','[[[[[]]]]]','{"a":1,"a":2}','"é direct"','1e5','[0.1,2E+3,-7.25e-1]']
for s in _good:
    a = parse(s); b = _j.loads(s)
    assert a == b and repr(a) == repr(b), (s, a, b)
_bad = ['','[1,]','{"a":1,}','{a:1}','01','[1] x','"abc','{"a" 1}','[1 2]','nul','+1','1.','.5','"\\x41"','{"a":}','["\t"]'.replace("\t","\t"),'[','\'a\'']
for s in _bad:
    try: _j.loads(s)
    except ValueError: pass
    else: continue
    try: parse(s)
    except ValueError: pass
    else: raise AssertionError("should reject %r" % s)
_r.seed(3)
def _gen(d):
    k = _r.randint(0, 6 if d < 3 else 4)
    if k == 0: return _r.choice([True, False, None])
    if k == 1: return _r.randint(-10**6, 10**6)
    if k == 2: return round(_r.uniform(-1e4, 1e4), _r.randint(0, 6))
    if k in (3, 4): return "".join(_r.choice('ab "\\\n\té☃😀/') for _ in range(_r.randint(0, 6)))
    if k == 5: return [_gen(d + 1) for _ in range(_r.randint(0, 4))]
    return {"k%d" % i: _gen(d + 1) for i in range(_r.randint(0, 4))}
for i in range(120):
    v = _gen(0); s = _j.dumps(v, ensure_ascii=(i % 2 == 0), indent=(None if i % 3 else 2))
    assert parse(s) == v, s
"""
Q["expr"] = "Implement `evaluate(expr: str, env: dict) -> float`. Do NOT use eval/exec/ast. Grammar: numbers (ints, decimals, scientific like 1.5e3), variable names looked up in `env`, binary `+ - * / // % **`, unary `+` and `-`, parentheses, and function calls `min(a,b,...)`, `max(a,b,...)`, `abs(x)`, `sqrt(x)`. Precedence and associativity must be exactly Python's (`**` is right-associative and binds tighter than unary minus on its left: `-2**2 == -4`, `2**-1 == 0.5`). Raise ValueError on syntax errors or unknown names; division by zero raises ZeroDivisionError."
T["expr"] = """
import math as _m, random as _r
_env = {"x": 3.0, "y": -2.5, "n": 7, "rate_1": 0.125}
_ns = dict(_env, sqrt=_m.sqrt, min=min, max=max, abs=abs)
_ex = ["1+2*3","-2**2","2**-1","2**3**2","(1+2)*(3-4)/5","7//2+7%3","-x**2+y","n%4*rate_1","max(1,x,min(y,n))**2","abs(y)-sqrt(16)","1.5e3/x","-(-(-n))","2*-3","+x- -y","10-4-3","100/10/5","-7//2","7%-3","(((x)))","sqrt(abs(y*4))+max(n,x)","2**0.5*2**0.5","1e-2+rate_1*8","min(max(1,2),max(3,4),abs(-1.5))","3*(2+(4-1)**2)//5"]
for e in _ex:
    a = evaluate(e, _env); b = eval(e, {"__builtins__": {}}, _ns)
    assert abs(a - b) < 1e-9, (e, a, b)
for e in ["1+","(1+2","1 2","zz+1","3*/4","max(1,","2**","foo(1)", ""]:
    try: evaluate(e, _env)
    except ValueError: pass
    else: raise AssertionError("should reject %r" % e)
try: evaluate("1/(x-3)", _env)
except ZeroDivisionError: pass
else: raise AssertionError("zero div")
_r.seed(11)
def _g(d):
    if d > 3 or _r.random() < 0.3: return _r.choice(["x","y","n","2","3.5","1e1","(1+n)"])
    k = _r.randint(0, 5)
    if k == 0: return "-" + _g(d + 1)
    if k == 1: return "(" + _g(d + 1) + ")"
    if k == 2: return "max(" + _g(d + 1) + "," + _g(d + 1) + ")"
    return _g(d + 1) + _r.choice(["+", "-", "*", "/", "//", "%"]) + _g(d + 1)
_n = 0
while _n < 150:
    e = _g(0)
    try: b = eval(e, {"__builtins__": {}}, _ns)
    except ZeroDivisionError: continue
    a = evaluate(e, _env); _n += 1
    assert abs(a - b) <= 1e-6 * max(1, abs(b)), (e, a, b)
"""
Q["sudoku"] = "Implement `solve(grid: list[list[int]]) -> list[list[int]] | None` for 9x9 Sudoku, where 0 means empty. Return the completed grid (a new list of lists), or None if the puzzle has no solution. It must solve very hard 17-clue puzzles in under a few seconds."
T["sudoku"] = """
def _p(s): return [[int(c) if c != "." else 0 for c in s[i*9:i*9+9]] for i in range(9)]
_ps = ["4.....8.5.3..........7......2.....6.....8.4......1.......6.3.7.5..2.....1.4......",
       "..............3.85..1.2.......5.7.....4...1...9.......5......73..2.1........4...9",
       "8..........36......7..9.2...5...7.......457.....1...3...1....68..85...1..9....4..",
       "53..7....6..195....98....6.8...6...34..8.3..17...2...6.6....28....419..5....8..79"]
for s in _ps:
    g = _p(s); r = solve([row[:] for row in g])
    assert r is not None
    for i in range(9):
        assert sorted(r[i]) == list(range(1, 10)) and sorted(r[j][i] for j in range(9)) == list(range(1, 10))
        assert sorted(r[3*(i//3)+a][3*(i%3)+b] for a in range(3) for b in range(3)) == list(range(1, 10))
        for j in range(9): assert g[i][j] in (0, r[i][j])
_bad = _p("55..7....6..195....98....6.8...6...34..8.3..17...2...6.6....28....419..5....8..79")
assert solve(_bad) is None
_bad2 = _p("12345678." + "........9" + "."*63)
assert solve(_bad2) is None
"""
Q["skyline"] = "Implement `skyline(buildings: list[tuple[int,int,int]]) -> list[tuple[int,int]]`. Each building is (left, right, height) with left < right and height > 0, in no particular order. Return the skyline as a list of key points (x, height) sorted by x, where each key point is the left end of a horizontal segment; the last point has height 0; there must be no two consecutive points with the same height and no two points with the same x. Empty input returns []. Must handle 20,000 buildings quickly."
T["skyline"] = """
import random as _r, time as _t
def _ref(bs):
    xs = sorted({x for l, r, h in bs for x in (l, r)}); out = []
    for x in xs:
        h = max([hh for l, r, hh in bs if l <= x < r] or [0])
        if not out or out[-1][1] != h: out.append((x, h))
    return out
assert skyline([]) == []
assert [tuple(p) for p in skyline([(2,9,10),(3,7,15),(5,12,12),(15,20,10),(19,24,8)])] == [(2,10),(3,15),(7,12),(12,0),(15,10),(20,8),(24,0)]
assert [tuple(p) for p in skyline([(0,2,3),(2,5,3)])] == [(0,3),(5,0)]
assert [tuple(p) for p in skyline([(1,2,1),(1,2,2),(1,2,3)])] == [(1,3),(2,0)]
_r.seed(5)
for _ in range(200):
    bs = []
    for _ in range(_r.randint(1, 9)):
        l = _r.randint(0, 12); bs.append((l, l + _r.randint(1, 6), _r.randint(1, 5)))
    assert [tuple(p) for p in skyline(bs)] == _ref(bs), bs
big = []
for _ in range(20000):
    l = _r.randint(0, 10**6); big.append((l, l + _r.randint(1, 5000), _r.randint(1, 10**4)))
t0 = _t.time(); r = skyline(big); assert _t.time() - t0 < 8 and r[-1][1] == 0
"""
Q["lfu"] = "Implement class `LFUCache` with `__init__(self, capacity: int)`, `get(self, key) -> value or -1`, and `put(self, key, value) -> None`. When capacity is exceeded, evict the least frequently used key; break ties by evicting the least recently used among them. Both get and put (including updating an existing key) count as a use. Capacity 0 stores nothing. All operations must be O(1) average."
T["lfu"] = """
import random as _r, time as _t
class _Ref:
    def __init__(s, c): s.c = c; s.d = {}; s.t = 0
    def get(s, k):
        if k not in s.d: return -1
        s.t += 1; v, f, _ = s.d[k]; s.d[k] = (v, f + 1, s.t); return v
    def put(s, k, v):
        if s.c == 0: return
        s.t += 1
        if k in s.d: _, f, _ = s.d[k]; s.d[k] = (v, f + 1, s.t); return
        if len(s.d) >= s.c:
            e = min(s.d, key=lambda q: (s.d[q][1], s.d[q][2])); del s.d[e]
        s.d[k] = (v, 1, s.t)
c = LFUCache(2); c.put(1, 1); c.put(2, 2); assert c.get(1) == 1; c.put(3, 3); assert c.get(2) == -1 and c.get(3) == 3; c.put(4, 4); assert c.get(1) == -1 and c.get(3) == 3 and c.get(4) == 4
z = LFUCache(0); z.put(1, 1); assert z.get(1) == -1
_r.seed(9)
for cap in (1, 2, 3, 5):
    a = LFUCache(cap); b = _Ref(cap)
    for _ in range(3000):
        k = _r.randint(0, 8)
        if _r.random() < 0.5: assert a.get(k) == b.get(k)
        else:
            v = _r.randint(0, 99); a.put(k, v); b.put(k, v)
big = LFUCache(1000); t0 = _t.time()
for i in range(300000):
    big.put(i % 5000, i); big.get((i * 7) % 5000)
assert _t.time() - t0 < 8
"""
Q["wis"] = "Implement `best_schedule(jobs: list[tuple[int,int,int]]) -> tuple[int, list[int]]`. Each job is (start, end, profit) with start < end; two jobs are compatible if one ends at or before the other starts. Return (max_total_profit, indices) where indices is the sorted list of indices into `jobs` of one optimal compatible subset. Must handle 100,000 jobs."
T["wis"] = """
import random as _r, itertools as _i, time as _t
def _ok(jobs, idx):
    s = sorted((jobs[i][0], jobs[i][1]) for i in idx)
    return all(s[k][1] <= s[k + 1][0] for k in range(len(s) - 1)) and len(set(idx)) == len(idx)
def _brute(jobs):
    best = 0
    for m in range(1 << len(jobs)):
        idx = [i for i in range(len(jobs)) if m >> i & 1]
        if _ok(jobs, idx): best = max(best, sum(jobs[i][2] for i in idx))
    return best
assert best_schedule([])[0] == 0 and list(best_schedule([])[1]) == []
_r.seed(2)
for _ in range(150):
    jobs = []
    for _ in range(_r.randint(1, 9)):
        s = _r.randint(0, 12); jobs.append((s, s + _r.randint(1, 5), _r.randint(1, 20)))
    p, idx = best_schedule(jobs)
    assert p == _brute(jobs) and _ok(jobs, list(idx)) and sum(jobs[i][2] for i in idx) == p and list(idx) == sorted(idx), jobs
big = []
for _ in range(100000):
    s = _r.randint(0, 10**7); big.append((s, s + _r.randint(1, 1000), _r.randint(1, 1000)))
t0 = _t.time(); p, idx = best_schedule(big); assert _t.time() - t0 < 10 and _ok(big, list(idx)) and sum(big[i][2] for i in idx) == p
"""
Q["decmul"] = "Implement `multiply(a: str, b: str) -> str` that multiplies two decimal numbers given as strings (optional leading '-', optional fractional part, e.g. '-12.050', '0.0003', '7', '.5', '5.') exactly, with arbitrary precision. Do NOT use int(), float(), Decimal, Fraction or any big-number library on more than one digit at a time — do the digit arithmetic yourself. Output must be canonical: no leading zeros (except a single 0 before the decimal point), no trailing zeros after the decimal point, no decimal point if the result is an integer, and '0' (never '-0') for zero."
T["decmul"] = """
from decimal import Decimal as _D, getcontext as _g
import random as _r
_g().prec = 400
def _canon(d):
    s = format(d, "f")
    if "." in s: s = s.rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s
for a, b in [("2","3"),("-12.050","0.0003"),("0","-5.5"),(".5","5."),("999999999999999999999","999999999999999999999"),("-0.0","-0"),("1.25","-0.8"),("100","0.01"),("0.000001","1000000"),("-7","-7")]:
    assert multiply(a, b) == _canon(_D(a) * _D(b)), (a, b, multiply(a, b))
_r.seed(4)
def _n():
    s = "".join(_r.choice("0123456789") for _ in range(_r.randint(1, 40)))
    if _r.random() < 0.7: s += "." + "".join(_r.choice("0123456789") for _ in range(_r.randint(1, 40)))
    return ("-" if _r.random() < 0.4 else "") + s
for _ in range(300):
    a, b = _n(), _n()
    assert multiply(a, b) == _canon(_D(a) * _D(b)), (a, b)
"""
Q["justify"] = "Implement `justify(words: list[str], width: int) -> list[str]` (full text justification). Pack as many words as fit on each line greedily (words separated by at least one space). Every line except the last must be padded with spaces between words so it is exactly `width` characters; extra spaces are distributed as evenly as possible, with the leftmost gaps getting the extra ones. A line containing a single word, and the last line, are left-justified and padded on the right to `width`. Every word is at most `width` long; words is non-empty."
T["justify"] = """
import random as _r
def _ref(words, w):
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
assert justify(["This","is","an","example","of","text","justification."], 16) == ["This    is    an","example  of text","justification.  "]
assert justify(["What","must","be","acknowledgment","shall","be"], 16) == ["What   must   be","acknowledgment  ","shall be        "]
assert justify(["a"], 1) == ["a"]
_r.seed(6)
for _ in range(300):
    w = _r.randint(3, 25); words = ["".join(_r.choice("abc") for _ in range(_r.randint(1, min(w, 8)))) for _ in range(_r.randint(1, 30))]
    assert justify(words, w) == _ref(words, w), (words, w)
"""
Q["puzzle8"] = "Implement `min_moves(board: tuple[int, ...]) -> int` for the 3x3 sliding puzzle (8-puzzle). `board` has 9 entries in row-major order, 0 is the blank. A move slides one adjacent tile into the blank. Return the minimum number of moves to reach (1,2,3,4,5,6,7,8,0), or -1 if it is unreachable. Each call must finish within about 2 seconds."
T["puzzle8"] = """
import time as _t
_c = {(1,2,3,4,5,6,7,8,0): 0, (1,2,3,4,5,6,7,0,8): 1, (1,2,3,4,5,6,8,7,0): -1, (8,6,7,2,5,4,3,0,1): 31, (6,4,7,8,5,0,3,2,1): 31, (0,1,3,4,2,5,7,8,6): 4, (8,1,3,4,0,2,7,6,5): 14, (2,1,3,4,5,6,7,8,0): -1, (4,1,2,0,8,7,6,3,5): 17}
t0 = _t.time()
for b, m in _c.items():
    assert min_moves(b) == m, (b, min_moves(b), m)
assert _t.time() - t0 < 20
"""
ITEMS = [(k, P + Q[k], (lambda a, k=k: code_ok(a, T[k]))) for k in Q]
