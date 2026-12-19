"""Coding eval: each task is checked by running hidden tests against the model's code."""
from evalset import code_ok
R = " Reply with one python code block containing only the solution (no tests, no example usage)."
def T(name, prompt, tests): return (name, prompt + R, lambda a, t=tests: code_ok(a, t))
ITEMS = [
 T("rpn", "Write a Python function rpn(expr: str) -> int that evaluates a space-separated Reverse Polish Notation expression with integer operands and the operators + - * /. Division truncates toward zero.",
   """
   assert rpn("3 4 +") == 7
   assert rpn("5 1 2 + 4 * + 3 -") == 14
   assert rpn("7 -2 /") == -3
   assert rpn("-7 2 /") == -3
   assert rpn("42") == 42
   """),
 T("palindrome", "Write a Python function longest_palindrome(s: str) -> str returning the longest palindromic substring of s. If several have the same maximal length, return the one that starts earliest. Empty string returns ''.",
   """
   assert longest_palindrome("babad") == "bab"
   assert longest_palindrome("cbbd") == "bb"
   assert longest_palindrome("") == ""
   assert longest_palindrome("a") == "a"
   assert longest_palindrome("forgeeksskeegfor") == "geeksskeeg"
   assert longest_palindrome("abcda") == "a"
   """),
 T("topk", "Write a Python function top_k_frequent(words: list[str], k: int) -> list[str] returning the k most frequent words, most frequent first, ties broken alphabetically.",
   """
   assert top_k_frequent(["i","love","leetcode","i","love","coding"], 2) == ["i","love"]
   assert top_k_frequent(["the","day","is","sunny","the","the","the","sunny","is","is"], 4) == ["the","is","sunny","day"]
   assert top_k_frequent(["b","a"], 2) == ["a","b"]
   assert top_k_frequent([], 3) == []
   """),
 T("roman", "Write two Python functions: int_to_roman(n: int) -> str for 1 <= n <= 3999 and roman_to_int(s: str) -> int, using standard subtractive notation.",
   """
   assert int_to_roman(1994) == "MCMXCIV" and int_to_roman(3999) == "MMMCMXCIX" and int_to_roman(4) == "IV" and int_to_roman(58) == "LVIII"
   assert roman_to_int("MCMXCIV") == 1994 and roman_to_int("III") == 3
   assert all(roman_to_int(int_to_roman(i)) == i for i in range(1, 4000))
   """),
 T("dijkstra", "Write a Python function dijkstra(graph: dict, src) -> dict. graph maps each node to a list of (neighbour, weight) tuples with non-negative weights; every node appears as a key. Return a dict mapping every reachable node (including src) to its shortest distance from src. Unreachable nodes are omitted.",
   """
   g = {"a": [("b", 7), ("c", 9), ("f", 14)], "b": [("a", 7), ("c", 10), ("d", 15)], "c": [("a", 9), ("b", 10), ("d", 11), ("f", 2)], "d": [("b", 15), ("c", 11), ("e", 6)], "e": [("d", 6), ("f", 9)], "f": [("a", 14), ("c", 2), ("e", 9)], "z": []}
   assert dijkstra(g, "a") == {"a": 0, "b": 7, "c": 9, "f": 11, "d": 20, "e": 20}
   assert dijkstra(g, "z") == {"z": 0}
   assert dijkstra({1: [(2, 0)], 2: [(1, 5)]}, 1) == {1: 0, 2: 0}
   """),
 T("duration", "Write a Python function parse_duration(s: str) -> int that converts strings like '1h30m15s', '2d', '45m', '1d2h3m4s' to total seconds. Units are d, h, m, s, each at most once, in that order, each with a non-negative integer. Raise ValueError for anything else, including the empty string, wrong order, repeated units, or missing numbers.",
   """
   assert parse_duration("1h30m15s") == 5415 and parse_duration("2d") == 172800 and parse_duration("45m") == 2700 and parse_duration("1d2h3m4s") == 93784 and parse_duration("0s") == 0
   for bad in ["", "h", "1x", "30m1h", "1h1h", "1.5h", "1h 30m", "-1h", "10"]:
       try: parse_duration(bad)
       except ValueError: pass
       else: raise AssertionError(bad)
   """),
 T("trie", "Write a Python class Trie with methods insert(word), search(word) -> bool (exact word), starts_with(prefix) -> bool, count_prefix(prefix) -> int (how many inserted words, counting duplicates, start with prefix) and delete(word) -> bool (remove one occurrence; return False if the word is not present).",
   """
   t = Trie()
   for w in ["apple", "app", "apply", "apt", "app"]: t.insert(w)
   assert t.search("app") and not t.search("ap") and t.starts_with("ap") and not t.starts_with("b")
   assert t.count_prefix("app") == 4 and t.count_prefix("ap") == 5 and t.count_prefix("") == 5 and t.count_prefix("x") == 0
   assert t.delete("app") and t.search("app") and t.count_prefix("app") == 3
   assert t.delete("app") and not t.search("app") and t.search("apple") and t.count_prefix("app") == 2
   assert not t.delete("app") and not t.delete("zzz")
   """),
 T("editdist", "Write a Python function edit_distance(a: str, b: str) -> int computing the Levenshtein distance (insert, delete, substitute each cost 1).",
   """
   assert edit_distance("kitten", "sitting") == 3 and edit_distance("", "abc") == 3 and edit_distance("abc", "abc") == 0
   assert edit_distance("intention", "execution") == 5 and edit_distance("a" * 300, "b" * 300) == 300
   """),
 T("spiral", "Write a Python function spiral(matrix: list[list[int]]) -> list[int] returning the elements of a rectangular matrix in clockwise spiral order starting at the top-left. An empty matrix returns [].",
   """
   assert spiral([[1,2,3],[4,5,6],[7,8,9]]) == [1,2,3,6,9,8,7,4,5]
   assert spiral([[1,2,3,4],[5,6,7,8],[9,10,11,12]]) == [1,2,3,4,8,12,11,10,9,5,6,7]
   assert spiral([[1],[2],[3]]) == [1,2,3] and spiral([[1,2,3]]) == [1,2,3] and spiral([]) == [] and spiral([[7]]) == [7]
   """),
 T("calc", "Write a Python function calc(expr: str) -> float that evaluates an arithmetic expression containing non-negative decimal numbers, + - * /, parentheses, unary minus and arbitrary spaces, with normal precedence and left associativity. Do not use eval, exec or ast. Raise ValueError on malformed input.",
   """
   import inspect, sys
   src = inspect.getsource(sys.modules[__name__])
   assert "eval(" not in src.split("import inspect")[0] and "exec(" not in src.split("import inspect")[0]
   close = lambda x, y: abs(x - y) < 1e-9
   assert close(calc("2*(3+4)-5/2"), 11.5) and close(calc(" 1 + 2 * 3 "), 7) and close(calc("-(2+3)*-2"), 10) and close(calc("8/4/2"), 1) and close(calc("2-3-4"), -5) and close(calc("1.5*4"), 6) and close(calc("((7))"), 7)
   for bad in ["2+", "(1+2", "1 2", "", "2*/3", ")("]:
       try: calc(bad)
       except ValueError: pass
       else: raise AssertionError(bad)
   """),
 T("nqueens", "Write a Python function n_queens(n: int) -> int returning the number of distinct ways to place n non-attacking queens on an n x n board.",
   """
   assert [n_queens(i) for i in range(1, 9)] == [1, 0, 0, 2, 10, 4, 40, 92]
   """),
 T("toposort", "Write a Python function topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]. Nodes are 0..n-1 and an edge (a, b) means a must come before b. Return any valid ordering of all n nodes, or an empty list if the graph has a cycle.",
   """
   def ok(n, edges):
       r = topo_sort(n, edges)
       pos = {v: i for i, v in enumerate(r)}
       return sorted(r) == list(range(n)) and all(pos[a] < pos[b] for a, b in edges)
   assert ok(6, [(5, 2), (5, 0), (4, 0), (4, 1), (2, 3), (3, 1)]) and ok(3, []) and ok(1, [])
   assert topo_sort(3, [(0, 1), (1, 2), (2, 0)]) == [] and topo_sort(2, [(0, 0)]) == []
   """),
 T("bsearch-bug", "This function should return the index of the first element >= target in a sorted list (len(xs) if none), but it has bugs. Fix it, keeping the name lower_bound.\n\ndef lower_bound(xs, target):\n    lo, hi = 0, len(xs) - 1\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if xs[mid] < target:\n            lo = mid\n        else:\n            hi = mid - 1\n    return lo",
   """
   import bisect, random
   random.seed(1)
   for _ in range(300):
       xs = sorted(random.randint(0, 20) for _ in range(random.randint(0, 12))); t = random.randint(-1, 22)
       assert lower_bound(xs, t) == bisect.bisect_left(xs, t), (xs, t)
   """),
 T("tokenbucket", "Write a Python class TokenBucket(rate: float, capacity: float, clock) where clock is a zero-argument function returning the current time in seconds. The bucket starts full. allow(cost: float = 1) -> bool refills by rate tokens per second since the last call (capped at capacity), then if at least cost tokens are available consumes them and returns True, otherwise returns False and consumes nothing.",
   """
   now = [0.0]
   b = TokenBucket(2, 5, lambda: now[0])
   assert all(b.allow() for _ in range(5)) and not b.allow()
   now[0] = 1.0; assert b.allow() and b.allow() and not b.allow()
   now[0] = 100.0; assert b.allow(5) and not b.allow(0.5)
   now[0] = 100.25; assert b.allow(0.5) and not b.allow(0.1)
   now[0] = 101.0; assert not b.allow(3) and b.allow(1.5)
   """),
 T("flatten", "Write a Python function flatten(obj, sep: str = '.') -> dict that flattens nested dicts and lists into a single-level dict whose keys are paths joined by sep; list indices are used as path parts. Empty dicts and empty lists are kept as values. A non-container top-level value returns {'': value}.",
   """
   assert flatten({"a": 1, "b": {"c": 2, "d": [3, {"e": 4}]}}) == {"a": 1, "b.c": 2, "b.d.0": 3, "b.d.1.e": 4}
   assert flatten({"a": {}, "b": [], "c": {"d": {}}}) == {"a": {}, "b": [], "c.d": {}}
   assert flatten([1, [2, 3]], sep="/") == {"0": 1, "1/0": 2, "1/1": 3}
   assert flatten(5) == {"": 5}
   """),
 T("lru-ttl", "Write a Python class TTLCache(capacity: int, ttl: float, clock) where clock is a zero-argument function returning seconds. get(key) returns the value or None if missing or expired (an entry expires when clock() - time_it_was_last_set >= ttl). set(key, value) stores it and resets its expiry. When a set would exceed capacity, first drop expired entries, then evict the least recently used (get and set both count as use). len(cache) returns the number of unexpired entries.",
   """
   now = [0.0]
   c = TTLCache(2, 10, lambda: now[0])
   c.set("a", 1); c.set("b", 2); assert c.get("a") == 1
   c.set("c", 3); assert c.get("b") is None and c.get("a") == 1 and c.get("c") == 3 and len(c) == 2
   now[0] = 9.0; c.set("a", 10); now[0] = 10.0
   assert c.get("c") is None and c.get("a") == 10 and len(c) == 1
   c.set("d", 4); c.set("e", 5); assert c.get("a") is None and c.get("d") == 4 and c.get("e") == 5
   now[0] = 30.0; assert len(c) == 0 and c.get("d") is None
   """),
]
# ---- tool-calling checks (what an agent harness depends on) ----
TOOLS = [
 {"type": "function", "function": {"name": "read_file", "description": "Read a text file and return its contents.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
 {"type": "function", "function": {"name": "write_file", "description": "Create or overwrite a text file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
 {"type": "function", "function": {"name": "run_command", "description": "Run a shell command in the project directory and return its output.", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
]
SYS = "You are a coding agent working in a project directory. Use the tools when you need to inspect or change files or run commands. Answer directly when no tool is needed."
