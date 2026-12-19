"""Small general-purpose eval: every item has a checkable answer."""
import re, subprocess, sys, tempfile, textwrap
def num(ans):  # last number in the reply
    m = re.findall(r"-?\d[\d,]*\.?\d*", ans.replace("**", ""))
    return m[-1].replace(",", "").rstrip(".") if m else None
def final(ans):
    m = re.findall(r"(?i)final answer\s*[:\-]?\s*(.+)", ans.replace("*", ""))
    return (m[-1] if m else ans.strip().splitlines()[-1] if ans.strip() else "").strip().strip(".").strip()
def code_ok(ans, tests):
    m = re.findall(r"```(?:python)?\n(.*?)```", ans, re.S)
    if not m: return False
    src = max(m, key=len) + "\n" + textwrap.dedent(tests)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f: f.write(src)
    try: return subprocess.run([sys.executable, "-I", f.name], capture_output=True, timeout=20).returncode == 0
    except Exception: return False
S = " End with a line 'Final answer: <answer>'."
ITEMS = [
 ("math-arith", "What is 4873 * 9261 - 1234567?" + S, lambda a: num(final(a)) == str(4873*9261-1234567)),
 ("math-word", "A tank holds 2400 litres. Pipe A fills it in 40 minutes, pipe B in 60 minutes, and a drain empties a full tank in 120 minutes. All three are opened on an empty tank. After how many minutes is it full?" + S, lambda a: num(final(a)) in ("30", "30.0")),
 ("math-prob", "Three fair six-sided dice are rolled. What is the probability that the sum is exactly 10? Give a reduced fraction." + S, lambda a: "1/8" in final(a).replace(" ", "")),
 ("math-modular", "What is the remainder when 7^222 is divided by 13?" + S, lambda a: num(final(a)) == str(pow(7,222,13))),
 ("logic-order", "Five people finish a race with no ties. Ana finished before Ben. Cy finished after Dee but before Ana. Eli finished last. Who finished third?" + S, lambda a: "ana" in final(a).lower()),
 ("logic-knights", "On an island, knights always tell the truth and knaves always lie. A says: 'B is a knave.' B says: 'A and C are the same type.' Is C a knight or a knave?" + S, lambda a: "knave" in final(a).lower() and "knight" not in final(a).lower()),
 ("logic-trick", "I have 3 apples today. Yesterday I ate 2 apples. How many apples do I have today?" + S, lambda a: num(final(a)) == "3"),
 ("count-letters", "How many times does the letter 'r' appear in the phrase 'strawberry raspberry cranberry'?" + S, lambda a: num(final(a)) == str("strawberry raspberry cranberry".count("r"))),
 ("spatial", "A cube is painted red on all faces, then cut into 4x4x4 = 64 equal small cubes. How many small cubes have exactly two red faces?" + S, lambda a: num(final(a)) == "24"),
 ("science", "A 2 kg block slides from rest down a frictionless incline, dropping 5 m in height. Using g = 9.8 m/s^2, what is its speed at the bottom in m/s, rounded to one decimal place?" + S, lambda a: num(final(a)) in ("9.9",)),
 ("knowledge", "Which element has atomic number 74, and what is its chemical symbol?" + S, lambda a: "tungsten" in a.lower() and re.search(r"\bW\b", a) is not None),
 ("instruction", "Output exactly five words, all lowercase, no punctuation, each starting with the letter t, forming a grammatical sentence. Output only the sentence.", lambda a: (lambda w: len(w) == 5 and all(x[0] == "t" and x.isalpha() and x.islower() for x in w))(a.strip().split())),
 ("json", "Return only a JSON object (no code fence, no prose) with keys 'primes' (the list of primes between 80 and 110, ascending) and 'count' (how many).", lambda a: (lambda t: '"primes"' in t and re.sub(r"\s", "", t).find("[83,89,97,101,103,107,109]") >= 0 and re.search(r'"count"\s*:\s*7\b', t) is not None)(a)),
 ("code-intervals", "Write a Python function merge_intervals(intervals) that takes a list of [start, end] lists (unsorted, may overlap or touch) and returns the merged list sorted by start. Touching intervals like [1,2] and [2,3] merge. Reply with one python code block.",
  lambda a: code_ok(a, """
    assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]
    assert merge_intervals([[5,7],[1,2],[2,3]]) == [[1,3],[5,7]]
    assert merge_intervals([]) == []
    assert merge_intervals([[1,10],[2,3],[4,5]]) == [[1,10]]
  """)),
 ("code-lru", "Write a Python class LRUCache with __init__(self, capacity), get(self, key) returning -1 if missing, and put(self, key, value). Both operations O(1). Evict the least recently used entry when over capacity. Reply with one python code block.",
  lambda a: code_ok(a, """
    c = LRUCache(2); c.put(1,1); c.put(2,2); assert c.get(1) == 1
    c.put(3,3); assert c.get(2) == -1
    c.put(4,4); assert c.get(1) == -1 and c.get(3) == 3 and c.get(4) == 4
    c.put(3,30); assert c.get(3) == 30
  """)),
 ("code-bug", "This function should return the n-th Fibonacci number with fib(0)=0, fib(1)=1, but it is wrong. Fix it and reply with one python code block containing the corrected function named fib.\n\ndef fib(n):\n    a, b = 0, 1\n    for _ in range(n - 1):\n        a, b = b, a + b\n    return a",
  lambda a: code_ok(a, "assert [fib(i) for i in range(10)] == [0,1,1,2,3,5,8,13,21,34]")),
]
