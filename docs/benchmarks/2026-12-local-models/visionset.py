"""Image-understanding eval: images are drawn here, so every answer is known exactly."""
import base64, io, math, os, random
from PIL import Image, ImageDraw, ImageFont
from evalset import num, final
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vision-images"); os.makedirs(D, exist_ok=True)
def F(sz, bold=False, mono=False):
    for p in (["/System/Library/Fonts/Menlo.ttc"] if mono else ["/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc"]):
        try: return ImageFont.truetype(p, sz)
        except Exception: pass
    return ImageFont.load_default()
def new(w=900, h=600): im = Image.new("RGB", (w, h), "white"); return im, ImageDraw.Draw(im)
COL = {"red": (220, 40, 40), "blue": (40, 80, 220), "green": (30, 160, 70), "orange": (245, 150, 20), "purple": (140, 60, 190), "black": (20, 20, 20)}
S = " End with a line 'Final answer: <answer>'."
ITEMS = []
def add(name, im, q, check): im.save(os.path.join(D, name + ".png")); ITEMS.append((name, q + S, check, os.path.join(D, name + ".png")))
def has(*w): return lambda a: all(x in final(a).lower() for x in w)

im, d = new(900, 420); d.text((40, 30), "NORTHWIND SUPPLIES LTD", font=F(34, True), fill="black"); d.text((40, 110), "Invoice No:  QX-48217-B", font=F(28), fill="black"); d.text((40, 160), "Date:  14 March 2025", font=F(28), fill="black"); d.text((40, 210), "Customer ref:  ZT/0093", font=F(28), fill="black"); d.text((40, 300), "Amount due:  EUR 1,947.60", font=F(30, True), fill="black")
add("ocr-invoice", im, "What is the invoice number shown in this image?", lambda a: "qx-48217-b" in a.lower().replace(" ", ""))

random.seed(1); im, d = new(); shapes = [("circle", "red")] * 7 + [("circle", "blue")] * 4 + [("square", "red")] * 5 + [("square", "green")] * 3; random.shuffle(shapes)
cells = [(x, y) for x in range(6) for y in range(4)]; random.shuffle(cells)
for (kind, c), (cx, cy) in zip(shapes, cells):
    x = 60 + cx * 140 + random.randint(-15, 15); y = 60 + cy * 135 + random.randint(-12, 12); r = 38
    (d.ellipse if kind == "circle" else d.rectangle)([x - r + 40, y - r + 40, x + r + 40, y + r + 40], fill=COL[c])
add("count-shapes", im, "How many red circles are in this image? (Count only shapes that are both red and circular.)", lambda a: num(final(a)) == "7")

vals = {"Mon": 34, "Tue": 58, "Wed": 47, "Thu": 71, "Fri": 26, "Sat": 63}
def bars(title):
    im, d = new(); d.text((300, 15), title, font=F(28, True), fill="black"); d.line([90, 520, 860, 520], fill="black", width=3); d.line([90, 520, 90, 70], fill="black", width=3)
    for g in range(0, 81, 20): y = 520 - g * 5.5; d.line([85, y, 860, y], fill=(200, 200, 200)); d.text((40, y - 12), str(g), font=F(22), fill="black")
    for i, (k, v) in enumerate(vals.items()):
        x = 130 + i * 120; d.rectangle([x, 520 - v * 5.5, x + 70, 520], fill=COL["blue"]); d.text((x + 12, 530), k, font=F(24), fill="black")
    return im, d
im, d = bars("Orders per day")
for i, (k, v) in enumerate(vals.items()): d.text((130 + i * 120 + 18, 520 - v * 5.5 - 30), str(v), font=F(22), fill="black")
add("chart-sum", im, "This bar chart shows orders per day with the value written above each bar. What is the total number of orders across all six days?", lambda a: num(final(a)) == str(sum(vals.values())))
im, d = bars("Orders per day")
add("chart-second", im, "In this bar chart (no value labels), which day has the SECOND highest bar?", has("sat"))

rows = [("Item", "Qty", "Unit price"), ("Widget A", "4", "12.50"), ("Gasket set", "2", "7.25"), ("Bearing 6204", "6", "3.10"), ("Drive belt", "1", "19.90"), ("Lubricant", "3", "5.40")]
im, d = new(900, 480)
for r, row in enumerate(rows):
    y = 40 + r * 65; d.line([40, y, 860, y], fill="black", width=2)
    for c, cell in enumerate(row): d.text((60 + c * 290, y + 16), cell, font=F(28, r == 0), fill="black")
d.line([40, 40 + 6 * 65, 860, 40 + 6 * 65], fill="black", width=2)
tot = 4 * 12.5 + 2 * 7.25 + 6 * 3.1 + 19.9 + 3 * 5.4
add("table-total", im, "This table lists items with quantity and unit price. The total is not shown. What is the total cost of the order (sum of quantity x unit price over all rows)? Give a number with two decimals.", lambda a: (num(final(a)) or "x") in ("%.2f" % tot, "%.1f" % tot))

im, d = new(900, 360); order = [("green", "triangle"), ("blue", "square"), ("orange", "circle"), ("purple", "square"), ("red", "triangle")]
for i, (c, k) in enumerate(order):
    x = 100 + i * 170; y = 180
    if k == "square": d.rectangle([x - 55, y - 55, x + 55, y + 55], fill=COL[c])
    elif k == "circle": d.ellipse([x - 55, y - 55, x + 55, y + 55], fill=COL[c])
    else: d.polygon([(x, y - 60), (x - 60, y + 55), (x + 60, y + 55)], fill=COL[c])
add("spatial-row", im, "Five shapes are in a row. What is the colour and shape of the object immediately to the RIGHT of the orange circle?", has("purple", "square"))

code = ["def f(xs):", "    total = 0", "    for i, x in enumerate(xs):", "        if i % 2 == 0:", "            total += x * 2", "        else:", "            total -= x", "    return total", "", "print(f([5, 3, 8, 1, 4]))"]
im, d = new(900, 470); d.rectangle([0, 0, 900, 470], fill=(30, 32, 40))
for i, l in enumerate(code): d.text((40, 30 + i * 42), l, font=F(28, mono=True), fill=(225, 225, 210))
add("code-screenshot", im, "This is a screenshot of a Python program. What exactly does it print when run?", lambda a: num(final(a)) == str(5 * 2 - 3 + 8 * 2 - 1 + 4 * 2))

def clock(h, m):
    im, d = new(600, 600); cx = cy = 300; d.ellipse([40, 40, 560, 560], outline="black", width=6)
    for n in range(1, 13):
        a = math.radians(n * 30 - 90); d.text((cx + 215 * math.cos(a) - 14, cy + 215 * math.sin(a) - 18), str(n), font=F(34, True), fill="black")
    a = math.radians((h % 12 + m / 60) * 30 - 90); d.line([cx, cy, cx + 130 * math.cos(a), cy + 130 * math.sin(a)], fill="black", width=12)
    a = math.radians(m * 6 - 90); d.line([cx, cy, cx + 200 * math.cos(a), cy + 200 * math.sin(a)], fill=COL["blue"], width=6); d.ellipse([288, 288, 312, 312], fill="black"); return im
add("clock", clock(4, 10), "What time does this analogue clock show? The short thick black hand is the hour hand and the long thin blue hand is the minute hand. Answer as H:MM.", lambda a: "4:10" in final(a).replace("04:10", "4:10"))

nodes = {"START": (120, 80), "K": (420, 80), "R": (720, 80), "M": (120, 300), "T": (420, 300), "Z": (720, 300), "Q": (420, 500)}
edges = [("START", "T"), ("T", "R"), ("R", "Z"), ("Z", "Q"), ("K", "M"), ("M", "Q")]
im, d = new(860, 600)
def arrow(a, b):
    (x1, y1), (x2, y2) = nodes[a], nodes[b]; ang = math.atan2(y2 - y1, x2 - x1); sx, sy = x1 + 62 * math.cos(ang), y1 + 62 * math.sin(ang); ex, ey = x2 - 62 * math.cos(ang), y2 - 62 * math.sin(ang)
    d.line([sx, sy, ex, ey], fill="black", width=4); d.polygon([(ex, ey), (ex - 22 * math.cos(ang - 0.4), ey - 22 * math.sin(ang - 0.4)), (ex - 22 * math.cos(ang + 0.4), ey - 22 * math.sin(ang + 0.4))], fill="black")
for a, b in edges: arrow(a, b)
for n, (x, y) in nodes.items(): d.ellipse([x - 58, y - 40, x + 58, y + 40], outline="black", width=4, fill=(235, 240, 255)); d.text((x - 9 * len(n), y - 16), n, font=F(28, True), fill="black")
add("flow-path", im, "This diagram shows labelled nodes connected by arrows. Starting at the node START and following the arrows, list the nodes visited in order until no arrow leaves the current node. Give the answer as letters separated by '>' (not including START).", lambda a: "".join(ch for ch in final(a).upper().replace("START", "") if ch.isalpha()) == "TRZQ")

months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug"]; s1 = [20, 35, 30, 50, 44, 62, 40, 55]; s2 = [45, 40, 52, 38, 66, 48, 58, 30]
im, d = new(); d.line([90, 520, 860, 520], fill="black", width=3); d.line([90, 520, 90, 60], fill="black", width=3)
for g in range(0, 81, 20): y = 520 - g * 5.5; d.line([85, y, 860, y], fill=(205, 205, 205)); d.text((40, y - 12), str(g), font=F(22), fill="black")
for i, m in enumerate(months): d.text((110 + i * 100, 530), m, font=F(22), fill="black")
for s, c in ((s1, "red"), (s2, "blue")):
    pts = [(130 + i * 100, 520 - v * 5.5) for i, v in enumerate(s)]; d.line(pts, fill=COL[c], width=5)
    for p in pts: d.ellipse([p[0] - 7, p[1] - 7, p[0] + 7, p[1] + 7], fill=COL[c])
d.rectangle([620, 70, 650, 90], fill=COL["red"]); d.text((660, 66), "Product A", font=F(22), fill="black"); d.rectangle([620, 105, 650, 125], fill=COL["blue"]); d.text((660, 101), "Product B", font=F(22), fill="black")
add("line-peak", im, "This line chart shows two products over eight months. In which month does Product B (the blue line) reach its highest value?", has("may"))
add("line-cross", im, "In this line chart, in how many of the eight months is Product A (red) higher than Product B (blue)?", lambda a: num(final(a)) == str(sum(a_ > b_ for a_, b_ in zip(s1, s2))))

random.seed(8); im, d = new(900, 520); words = "the quick amber falcon glides over seven quiet harbour towns while distant copper bells mark each passing hour and nobody below notices the silver kite drifting north".split()
lines = [" ".join(words[i:i + 6]) for i in range(0, len(words), 6)]
for i, l in enumerate(lines): d.text((40, 40 + i * 70), l, font=F(30), fill="black")
add("ocr-word", im, "Read the text in this image. What is the 4th word on the 3rd line?", has(lines[2].split()[3]))

grid = [["red", "blue", "green", "orange"], ["purple", "green", "red", "blue"], ["orange", "red", "purple", "green"]]
im, d = new(800, 600)
for r in range(3):
    for c in range(4): d.rectangle([20 + c * 195, 15 + r * 195, 200 + c * 195, 195 + r * 195], fill=COL[grid[r][c]])
add("grid-colour", im, "This is a grid of coloured squares with 3 rows and 4 columns. What colour is the square in row 2 (second from the top), column 3 (third from the left)?", has(grid[1][2]))

im, d = new(900, 300); d.text((60, 90), "(17 x 23) + 144 / 12 - 9", font=F(64, True), fill="black")
add("math-image", im, "Evaluate the arithmetic expression shown in the image.", lambda a: num(final(a)) in (str(17 * 23 + 12 - 9), "%d.0" % (17 * 23 + 12 - 9)))

def content(q, path):
    return [{"type": "text", "text": q}, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(open(path, "rb").read()).decode()}}]
CHAT_ITEMS = [(n, content(q, p), c) for n, q, c, p in ITEMS]
if __name__ == "__main__": print(len(ITEMS), "images in", D)
