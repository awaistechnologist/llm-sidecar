"""Ten harder image questions. The first set (visionset.py) was too easy:
every model got all of it."""
import math, os, random, re
import old  # noqa: F401 (makes visionset importable)
import visionset as v
from evalset import final, num
F, new, COL = v.F, v.new, v.COL
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images"); os.makedirs(D, exist_ok=True)
ITEMS = []


def add(name, im, q, check):
    p = os.path.join(D, name + ".png"); im.save(p); ITEMS.append((name, v.content(q + v.S, p), check))


r = random.Random(5)
cols, rows = ["Site", "Q1", "Q2", "Q3", "Q4", "Staff", "Cost"], ["Ashby", "Brill", "Corve", "Dunmere", "Elstow", "Farley", "Goring", "Hythe", "Ilsley", "Jarrow", "Kelso", "Lydd", "Malden", "Nairn"]
data = {s: [r.randint(100, 999) for _ in cols[1:]] for s in rows}
im, d = new(1100, 640)
for c, h in enumerate(cols): d.text((30 + c * 150, 14), h, font=F(19, True), fill="black")
for i, s in enumerate(rows):
    y = 50 + i * 41; d.line([20, y - 4, 1080, y - 4], fill=(210, 210, 210)); d.text((30, y), s, font=F(18), fill="black")
    for c, x in enumerate(data[s]): d.text((180 + c * 150, y), str(x), font=F(18), fill="black")
add("dense-cell", im, "In this table, what is the Q3 value for Hythe?", lambda a: num(final(a)) == str(data["Hythe"][2]))
add("dense-max", im, "In this table, which site has the highest Cost?", lambda a: max(rows, key=lambda s: data[s][5]).lower() in final(a).lower())
im, d = new(900, 600); dots = []
while len(dots) < 23:
    x, y = r.randint(40, 860), r.randint(40, 560)
    if all(math.hypot(x - a, y - b) > 52 for a, b in dots): dots.append((x, y))
for i, (x, y) in enumerate(dots): d.ellipse([x - 18, y - 18, x + 18, y + 18], fill=COL["blue" if i < 14 else "orange"])
add("count-14", im, "How many blue dots are in this image?", lambda a: num(final(a)) == "14")
im, d = new(800, 520); d.text((40, 20), "Delivery form", font=F(30, True), fill="black")
boxes = [("Fragile", 1), ("Signature required", 0), ("Leave with neighbour", 1), ("Express", 0), ("Refrigerated", 1), ("Return label", 0)]
for i, (t, on) in enumerate(boxes):
    y = 90 + i * 66; d.rectangle([50, y, 84, y + 34], outline="black", width=3); d.text((110, y), t, font=F(26), fill="black")
    if on: d.line([55, y + 6, 79, y + 29], fill="black", width=4); d.line([79, y + 6, 55, y + 29], fill="black", width=4)
add("checkboxes", im, "Which options are ticked on this form? List them separated by commas.", lambda a: (lambda f: all((t.lower() in f) == bool(on) for t, on in boxes))(final(a).lower()))
add("clock-2", v.clock(7, 38), "What time does this analogue clock show? The short thick black hand is the hour hand and the long thin blue hand is the minute hand. Answer as H:MM.", lambda a: any(t in final(a) for t in ("7:37", "7:38", "7:39")))
im, d = new(900, 600); d.line([90, 520, 860, 520], fill="black", width=3); d.line([90, 520, 90, 70], fill="black", width=3); st = [("2022", 20, 30, 15), ("2023", 35, 15, 25), ("2024", 25, 40, 10), ("2025", 45, 20, 20)]
for g in range(0, 101, 20): y = 520 - g * 4.3; d.line([85, y, 860, y], fill=(205, 205, 205)); d.text((35, y - 12), str(g), font=F(22), fill="black")
for i, (yr, *p) in enumerate(st):
    b = 0
    for q, c in zip(p, ("blue", "orange", "green")): d.rectangle([150 + i * 175, 520 - (b + q) * 4.3, 250 + i * 175, 520 - b * 4.3], fill=COL[c]); b += q
    d.text((172 + i * 175, 530), yr, font=F(24), fill="black")
for i, (n, c) in enumerate((("Home", "blue"), ("Office", "orange"), ("Travel", "green"))): d.rectangle([330 + i * 150, 25, 355 + i * 150, 50], fill=COL[c]); d.text((362 + i * 150, 24), n, font=F(22), fill="black")
add("stacked", im, "In this stacked bar chart, in which year is the Office part the largest?", lambda a: "2024" in final(a))
im, d = new(900, 300); t = v.Image.new("RGB", (560, 80), "white"); v.ImageDraw.Draw(t).text((10, 14), "Serial 7H4-QX92-0815", font=F(40), fill="black"); im.paste(t.rotate(14, expand=True, fillcolor="white"), (160, 30))
add("tilted-text", im, "What is the serial number on this tilted label?", lambda a: "7h4-qx92-0815" in final(a).lower().replace(" ", ""))
im, d = new(1000, 420)
for ox in (20, 520):
    r2 = random.Random(9); d.rectangle([ox, 20, ox + 460, 400], outline="black", width=3)
    for i in range(12):
        x, y = ox + 50 + (i % 4) * 110, 70 + (i // 4) * 115; c = r2.choice(list(COL)); c = "green" if (i == 6 and ox > 100) else "red" if i == 6 else c
        (d.ellipse if r2.random() < .5 else d.rectangle)([x, y, x + 62, y + 62], fill=COL[c])
add("difference", im, "The left and right panels are the same except for one shape. In which row (from the top) and column (from the left) is it? Answer as 'row R, column C'.", lambda a: re.findall(r"\d", final(a)) == ["2", "3"])
code = ["def g(n):", "    seen = []", "    while n not in seen:", "        seen.append(n)", "        n = sum(int(c) ** 2 for c in str(n))", "    return len(seen), n", "", "print(g(44))"]
im, d = new(900, 380); d.rectangle([0, 0, 900, 380], fill=(30, 32, 40))
for i, l in enumerate(code): d.text((36, 24 + i * 40), l, font=F(23, mono=True), fill=(225, 225, 210))
def _g(n):
    s = []
    while n not in s: s.append(n); n = sum(int(c) ** 2 for c in str(n))
    return len(s), n
add("code-trace", im, "What exactly does this Python program print?", lambda a: "".join(final(a).split()).strip("`") in (str(_g(44)).replace(" ", ""), str(_g(44)).replace(" ", "").strip("()")))
im, d = new(900, 420); lines = [("Coffee beans 1kg", 14.50), ("Oat milk x3", 5.85), ("Filters", 3.20), ("Mug", 8.00)]
d.text((250, 14), "CORNER GROCER", font=F(26, True), fill="black")
for i, (n, p) in enumerate(lines): d.text((60, 70 + i * 46), n, font=F(23, mono=True), fill="black"); d.text((700, 70 + i * 46), f"{p:.2f}", font=F(23, mono=True), fill="black")
d.text((60, 270), "TOTAL", font=F(24, True), fill="black"); d.text((700, 270), "33.55", font=F(23, mono=True), fill="black")
add("receipt-check", im, "The printed total on this receipt is wrong. What should the total be? Give two decimals.", lambda a: num(final(a)) == "31.55")
