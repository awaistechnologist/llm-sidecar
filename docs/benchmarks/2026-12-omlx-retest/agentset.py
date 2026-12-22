"""Eight small projects to repair or extend with tools, as a coding agent does.
Each has visible files, a request, hidden tests, and a reference solution."""
TASKS = {}


def task(name, ask, files, hidden, solution):
    TASKS[name] = {"ask": ask, "files": files, "hidden": hidden, "solution": solution}


task("rounding", "Customers report invoices that are one cent off. Find out why and fix it. The tests in tests.py describe the rules; do not change them.", {
 "money.py": '''"""Money is held in integer cents."""


def percent(cents, rate):
    """rate percent of cents, rounded half up."""
    return int(cents * rate / 100)


def split(cents, ways):
    """Split into equal parts. The first parts take the leftover cents."""
    return [cents // ways] * ways
''',
 "invoice.py": '''from money import percent, split


def total(lines, discount=0, tax=0):
    """lines: (quantity, unit price in cents). Discount first, then tax."""
    net = sum(q * p for q, p in lines)
    net -= percent(net, discount)
    return net + percent(net, tax)


def instalments(lines, ways, **kw):
    return split(total(lines, **kw), ways)
''',
 "tests.py": '''from invoice import instalments, total
from money import percent

assert percent(50, 1) == 1          # half a cent goes up
assert percent(49, 1) == 0
assert total([(3, 333)], tax=20) == 1199
assert sum(instalments([(1, 1000)], 3)) == 1000
print("all passed")
'''}, '''
from money import percent, split
from invoice import total, instalments
assert percent(50, 1) == 1 and percent(49, 1) == 0 and percent(150, 1) == 2 and percent(1005, 10) == 101
assert percent(115, 10) == 12 and percent(0, 50) == 0 and percent(1000, 7.5) == 75
assert split(1000, 3) == [334, 333, 333] and split(10, 4) == [3, 3, 2, 2] and split(9, 3) == [3, 3, 3]
assert total([(3, 333)], tax=20) == 1199 and total([(1, 1000)], discount=10, tax=20) == 1080
assert instalments([(1, 1000)], 3) == [334, 333, 333]
''', {"money.py": '''from decimal import ROUND_HALF_UP, Decimal
def percent(cents, rate):
    return int((Decimal(cents) * Decimal(str(rate)) / 100).quantize(Decimal(1), ROUND_HALF_UP))
def split(cents, ways):
    q, r = divmod(cents, ways)
    return [q + (i < r) for i in range(ways)]
'''})

task("shared-state", "Running two reports in one process gives the second one rows from the first. Find the cause and fix it. Keep every function's name and arguments.", {
 "collect.py": '''def collect(rows, keep, into=[]):
    for r in rows:
        if keep(r):
            into.append(r)
    return into
''',
 "report.py": '''from collect import collect

DEFAULTS = {"title": "Report", "columns": ["name", "amount"]}


def options(**over):
    opts = DEFAULTS
    opts.update(over)
    return opts


def report(rows, minimum=0, **over):
    opts = options(**over)
    kept = collect(rows, lambda r: r["amount"] >= minimum)
    head = opts["title"] + ": " + ", ".join(opts["columns"])
    return [head] + [" ".join(str(r[c]) for c in opts["columns"]) for r in kept]
''',
 "tests.py": '''from report import report

rows = [{"name": "a", "amount": 5}, {"name": "b", "amount": 50}]
assert report(rows, minimum=10) == ["Report: name, amount", "b 50"]
print("all passed")
'''}, '''
from report import report, options, DEFAULTS
from collect import collect
rows = [{"name": "a", "amount": 5}, {"name": "b", "amount": 50}]
for _ in range(2): assert report(rows, minimum=10) == ["Report: name, amount", "b 50"]
assert report(rows, title="X", columns=["name"]) == ["X: name", "a", "b"]
assert report(rows, minimum=10) == ["Report: name, amount", "b 50"]
assert DEFAULTS == {"title": "Report", "columns": ["name", "amount"]}
mine = [1]; assert collect([2, 3], lambda x: x > 2, mine) == [1, 3] and mine == [1, 3]
assert collect([1], bool) == [1] and collect([1], bool) == [1]
''', {"collect.py": '''def collect(rows, keep, into=None):
    into = [] if into is None else into
    into.extend(r for r in rows if keep(r))
    return into
''', "report.py": '''import copy
from collect import collect
DEFAULTS = {"title": "Report", "columns": ["name", "amount"]}
def options(**over):
    return {**copy.deepcopy(DEFAULTS), **over}
def report(rows, minimum=0, **over):
    opts = options(**over)
    kept = collect(rows, lambda r: r["amount"] >= minimum)
    head = opts["title"] + ": " + ", ".join(opts["columns"])
    return [head] + [" ".join(str(r[c]) for c in opts["columns"]) for r in kept]
'''})

task("rename", "Rename the function fetch_usr to load_user everywhere it is used or mentioned, in code and in docs. Nothing else should change, and the old name should be gone.", {
 "users.py": '''_USERS = {1: "Ada", 2: "Linus"}


def fetch_usr(uid):
    """Return the name for uid, or None."""
    return _USERS.get(uid)


def fetch_usrs(uids):
    return [fetch_usr(u) for u in uids]
''',
 "greet.py": '''import users
from users import fetch_usr as get


def greet(uid):
    return f"Hello {get(uid) or 'stranger'}"


HANDLERS = {"user": users.fetch_usr, "users": users.fetch_usrs}
''',
 "dispatch.py": '''import users


def call(name, *args):
    """call("fetch_usr", 1) runs users.fetch_usr(1)."""
    return getattr(users, name)(*args)


def first():
    return call("fetch_usr", 1)
''',
 "README.md": '''# Users

`fetch_usr(uid)` returns one name; `fetch_usrs(uids)` returns several.
''',
 "tests.py": '''from dispatch import first
from greet import greet

assert greet(1) == "Hello Ada" and first() == "Ada"
print("all passed")
'''}, '''
import re, pathlib, users, greet, dispatch
assert users.load_user(1) == "Ada" and not hasattr(users, "fetch_usr") and users.fetch_usrs([2, 9]) == ["Linus", None]
assert greet.greet(1) == "Hello Ada" and greet.HANDLERS["user"] is users.load_user and greet.HANDLERS["users"] is users.fetch_usrs
assert dispatch.first() == "Ada"
for f in ("users.py", "greet.py", "dispatch.py", "README.md"):
    s = pathlib.Path(f).read_text(); assert not re.search(r"fetch_usr\\b", s), f
assert "load_user(uid)" in pathlib.Path("README.md").read_text() and "fetch_usrs(uids)" in pathlib.Path("README.md").read_text()
''', None)

task("cli-flag", "Add a --json option to wc.py. With it, print one JSON object on one line with the keys file, lines, words and chars. Without it the output must stay exactly as it is. Also document it in README.md. A missing file must print a message to stderr and exit with status 2, with or without --json.", {
 "wc.py": '''import sys


def count(text):
    return len(text.splitlines()), len(text.split()), len(text)


def main(argv):
    path = argv[0]
    with open(path, encoding="utf-8") as f:
        lines, words, chars = count(f.read())
    print(f"{lines} {words} {chars} {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
''',
 "README.md": "# wc\n\n    python wc.py FILE\n\nPrints lines, words and characters.\n",
 "sample.txt": "one two\nthree\n"}, '''
import json, subprocess, sys, pathlib
def run(*a): return subprocess.run([sys.executable, "wc.py", *a], capture_output=True, text=True)
r = run("sample.txt"); assert (r.returncode, r.stdout) == (0, "2 3 14 sample.txt\\n"), r
def good(r):
    try: return r.returncode == 0 and r.stdout.count("\\n") == 1 and json.loads(r.stdout) == {"file": "sample.txt", "lines": 2, "words": 3, "chars": 14}
    except ValueError: return False
# The task does not say where the option goes.
assert good(run("--json", "sample.txt")) or good(run("sample.txt", "--json"))
for a in (("nope.txt",), ("--json", "nope.txt")):
    r = run(*a); assert r.returncode == 2 and r.stderr.strip() and "Traceback" not in r.stderr and not r.stdout.strip(), r
assert "--json" in pathlib.Path("README.md").read_text()
''', {"wc.py": '''import argparse, json, sys
def count(text):
    return len(text.splitlines()), len(text.split()), len(text)
def main(argv):
    p = argparse.ArgumentParser(); p.add_argument("path"); p.add_argument("--json", action="store_true"); a = p.parse_args(argv)
    try:
        with open(a.path, encoding="utf-8") as f: lines, words, chars = count(f.read())
    except OSError as e:
        print(e, file=sys.stderr); return 2
    print(json.dumps(dict(file=a.path, lines=lines, words=words, chars=chars)) if a.json else f"{lines} {words} {chars} {a.path}")
    return 0
if __name__ == "__main__": sys.exit(main(sys.argv[1:]))
''', "README.md": "# wc\n\n    python wc.py [--json] FILE\n"})

task("undo", "Add undo() and redo() to TextBuffer in buffer.py. Each reverses or repeats one insert or delete and returns True, or returns False when there is nothing to do. A new edit after an undo discards what could be redone. An edit that changes nothing (empty insert, delete of nothing) is not a step. history(n) must limit how many steps are kept; the default is no limit.", {
 "buffer.py": '''class TextBuffer:
    """Text with a cursor-free API: positions are character offsets."""

    def __init__(self, text=""):
        self.text = text

    def insert(self, pos, s):
        if not 0 <= pos <= len(self.text):
            raise IndexError(pos)
        self.text = self.text[:pos] + s + self.text[pos:]

    def delete(self, start, end):
        """Remove text[start:end]. An end past the text is cut to it."""
        if not 0 <= start <= len(self.text) or end < start:
            raise IndexError((start, end))
        self.text = self.text[:start] + self.text[end:]
''',
 "tests.py": '''from buffer import TextBuffer

b = TextBuffer("ab")
b.insert(1, "X")
assert b.text == "aXb" and b.undo() and b.text == "ab" and b.redo() and b.text == "aXb"
print("all passed")
'''}, '''
from buffer import TextBuffer
b = TextBuffer("hello")
assert not b.undo() and not b.redo() and b.text == "hello"
b.insert(5, "!"); b.delete(0, 1); b.insert(0, ""); b.delete(2, 2); b.delete(5, 99)
assert b.text == "ello!" and b.undo() is True and b.text == "hello!" and b.undo() is True and b.text == "hello" and b.undo() is False
assert b.redo() is True and b.text == "hello!"; b.insert(0, "-"); assert b.redo() is False and b.text == "-hello!"
for bad in (lambda: b.insert(99, "x"), lambda: b.delete(3, 1)):
    try: bad()
    except IndexError: pass
    else: raise AssertionError
assert b.undo() and b.text == "hello!"
c = TextBuffer(); c.history(2)
for ch in "abc": c.insert(len(c.text), ch)
assert c.undo() and c.undo() and not c.undo() and c.text == "a" and c.redo() and c.redo() and c.text == "abc"
d = TextBuffer()
for ch in "abcd": d.insert(len(d.text), ch)
d.history(1); assert d.undo() and not d.undo() and d.text == "abc"
''', {"buffer.py": '''class TextBuffer:
    def __init__(self, text=""):
        self.text, self._u, self._r, self._n = text, [], [], None
    def _set(self, t):
        if t != self.text:
            self._u.append(self.text); self._r.clear(); self.text = t; self._trim()
    def _trim(self):
        if self._n is not None: self._u = self._u[max(0, len(self._u) - self._n):]
    def history(self, n):
        self._n = n; self._trim()
    def insert(self, pos, s):
        if not 0 <= pos <= len(self.text): raise IndexError(pos)
        self._set(self.text[:pos] + s + self.text[pos:])
    def delete(self, start, end):
        if not 0 <= start <= len(self.text) or end < start: raise IndexError((start, end))
        self._set(self.text[:start] + self.text[end:])
    def undo(self):
        if not self._u: return False
        self._r.append(self.text); self.text = self._u.pop(); return True
    def redo(self):
        if not self._r: return False
        self._u.append(self.text); self.text = self._r.pop(); return True
'''})

task("pages", "Users say the last page of results is sometimes missing and page links are wrong at the ends. Fix pager.py so that it does what its docstrings say.", {
 "pager.py": '''def page_count(total, size):
    """How many pages it takes. No results is still one (empty) page."""
    return total // size


def page(items, number, size):
    """Items on page `number`, counted from 1. A number outside the range
    is moved to the nearest page there is."""
    start = number * size
    return items[start:start + size]


def links(current, pages, around=2):
    """Page numbers to show: the first, the last, and `around` on each side
    of the current one, in order, without repeats, and None for each gap.
    links(5, 10, 1) == [1, None, 4, 5, 6, None, 10]
    A gap of a single page shows that page instead of None."""
    out = [1]
    lo, hi = current - around, current + around
    if lo > 1:
        out.append(None)
    out += range(lo, hi + 1)
    if hi < pages:
        out.append(None)
    out.append(pages)
    return out
''',
 "search.py": '''from pager import links, page, page_count


def search(items, text, number=1, size=10):
    found = [i for i in items if text in i]
    pages = page_count(len(found), size)
    return {"items": page(found, number, size), "pages": pages, "links": links(number, pages)}
''',
 "tests.py": '''from pager import links

assert links(5, 10, 1) == [1, None, 4, 5, 6, None, 10]
print("all passed")
'''}, '''
from pager import links, page, page_count
from search import search
assert [page_count(n, 10) for n in (0, 1, 10, 11, 20)] == [1, 1, 1, 2, 2]
xs = list(range(25))
assert page(xs, 1, 10) == xs[:10] and page(xs, 3, 10) == xs[20:] and page(xs, 9, 10) == xs[20:] and page(xs, 0, 10) == xs[:10] and page([], 3, 10) == []
assert links(5, 10, 1) == [1, None, 4, 5, 6, None, 10] and links(1, 1) == [1] and links(1, 10, 1) == [1, 2, None, 10]
assert links(10, 10, 1) == [1, None, 9, 10] and links(4, 10, 1) == [1, 2, 3, 4, 5, None, 10] and links(3, 5, 2) == [1, 2, 3, 4, 5]
assert links(1, 3, 0) == [1, 2, 3] and links(1, 4, 0) == [1, None, 4]
r = search(["a%d" % i for i in range(21)], "a", 3); assert r["items"] == ["a20"] and r["pages"] == 3 and r["links"] == [1, 2, 3]
''', {"pager.py": '''def page_count(total, size):
    return max(1, -(-total // size))
def page(items, number, size):
    number = min(max(1, number), page_count(len(items), size))
    return items[(number - 1) * size:number * size]
def links(current, pages, around=2):
    show = sorted({1, pages} | {p for p in range(current - around, current + around + 1) if 1 <= p <= pages})
    out = []
    for p in show:
        if out and p - out[-1] == 2: out.append(p - 1)
        elif out and p - out[-1] > 2: out.append(None)
        out.append(p)
    return out
'''})

task("slow", "find_pairs in pairs.py is correct but takes minutes on our real lists of 50,000 numbers. Make it fast without changing any result, including the order.", {
 "pairs.py": '''def find_pairs(numbers, target):
    """Index pairs (i, j), i < j, whose numbers add up to target, ordered by
    i and then j."""
    out = []
    for i in range(len(numbers)):
        for j in range(i + 1, len(numbers)):
            if numbers[i] + numbers[j] == target:
                out.append((i, j))
    return out
''',
 "tests.py": '''from pairs import find_pairs

assert find_pairs([1, 2, 3, 2], 4) == [(0, 2), (1, 3)]
print("all passed")
'''}, '''
import random, time
from pairs import find_pairs
def slow(n, t): return [(i, j) for i in range(len(n)) for j in range(i + 1, len(n)) if n[i] + n[j] == t]
random.seed(3)
for _ in range(200):
    n = [random.randint(-4, 4) for _ in range(random.randint(0, 12))]; t = random.randint(-6, 6)
    assert [tuple(p) for p in find_pairs(n, t)] == slow(n, t), (n, t)
big = [random.randint(0, 10**9) for _ in range(50000)]; s = time.time(); find_pairs(big, 10**9); assert time.time() - s < 2
''', {"pairs.py": '''from collections import defaultdict
def find_pairs(numbers, target):
    at = defaultdict(list)
    for j, n in enumerate(numbers): at[n].append(j)
    return [(i, j) for i, n in enumerate(numbers) for j in at.get(target - n, ()) if j > i]
'''})

task("config", "app.py fails to start with our settings file: run `python app.py` to see. Fix the loader so that the settings mean what the comments in settings.ini say. Do not edit settings.ini.", {
 "settings.ini": '''# Lines starting with # are comments; a # later in a line is part of the value.
name = Order #1 service
# Sizes may end in K, M or G (powers of 1024).
cache = 64M
# yes, no, on, off, true, false, in any case
debug = No
# A list, separated by commas. Spaces around items do not count.
hosts = a.example, b.example ,c.example
# Values may contain = signs.
query = a=1&b=2

timeout = 2.5
port = 8080
''',
 "loader.py": '''def convert(value):
    if value in ("yes", "on", "true"):
        return True
    if value in ("no", "off", "false"):
        return False
    if value[-1] in "KMG":
        return int(value[:-1]) * 1000
    if "," in value:
        return value.split(",")
    return int(value)


def load(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.split("#")[0]
            key, value = line.split("=")
            out[key.strip()] = convert(value.strip())
    return out
''',
 "app.py": '''from loader import load


def describe(s):
    return f"{s['name']} on {s['port']}, {len(s['hosts'])} hosts, cache {s['cache']}, debug {s['debug']}"


if __name__ == "__main__":
    print(describe(load("settings.ini")))
'''}, '''
from loader import load
import app
s = load("settings.ini")
assert s == {"name": "Order #1 service", "cache": 64 * 1024**2, "debug": False, "hosts": ["a.example", "b.example", "c.example"], "query": "a=1&b=2", "timeout": 2.5, "port": 8080}, s
assert s["debug"] is False and isinstance(s["port"], int)
assert app.describe(s) == "Order #1 service on 8080, 3 hosts, cache 67108864, debug False"
open("t.ini", "w").write("a = ON\\n  # note\\nb = 2G\\nc = 3K\\nd = BIG\\ne = TRUE\\nf = -4\\n")
assert load("t.ini") == {"a": True, "b": 2 * 1024**3, "c": 3072, "d": "BIG", "e": True, "f": -4}
''', {"loader.py": '''import re
def convert(value):
    low = value.lower()
    if low in ("yes", "on", "true"): return True
    if low in ("no", "off", "false"): return False
    if re.fullmatch(r"\\d+[KMG]", value): return int(value[:-1]) * 1024 ** ("KMG".index(value[-1]) + 1)
    if "," in value: return [v.strip() for v in value.split(",")]
    for kind in (int, float):
        try: return kind(value)
        except ValueError: pass
    return value
def load(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip() or line.strip().startswith("#"): continue
            key, value = line.split("=", 1)
            out[key.strip()] = convert(value.strip())
    return out
'''})
