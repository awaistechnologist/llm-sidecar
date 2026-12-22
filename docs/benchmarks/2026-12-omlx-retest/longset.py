"""Questions about long made-up documents. A new document for every run, so
no server can answer from its prompt cache the first time."""
import random, re
SIZES = {"8k": 8_000, "32k": 32_000, "64k": 64_000}
TOWNS = "Ashby Brill Corve Dunmere Elstow Farley Goring Hythe Ilsley Jarrow Kelso Lydd Malden Nairn Otley Penrith Ripon Selby Tarland Usk".split()
NAMES = "Amara Bilal Chen Dana Emre Freya Goran Hana Idris Jonas Kira Leo Mina Nadia Omar Priya Quinn Rosa Sven Tara".split()
THINGS = "pump valve cable sensor bracket filter hinge gasket motor panel".split()


def document(tokens, seed):
    r = random.Random(seed)
    # About 34 tokens a line.
    n = tokens // 34
    lines = []
    for i in range(n):
        lines.append(f"{i + 1:05d} | {r.choice(TOWNS)} depot | {r.choice(NAMES)} checked {r.randint(2, 90)} {r.choice(THINGS)}s, "
                     f"shelf {r.choice('ABCDEFGH')}{r.randint(1, 60)}, no fault found.")
    at = sorted(r.sample(range(n // 20, n - n // 20), 12))
    code, courier = f"{r.choice('KLMNP')}{r.randint(1000, 9999)}", r.choice(NAMES)
    town, plate = r.choice(TOWNS), f"{r.choice('BCDF')}{r.choice('GHJK')}{r.randint(10, 99)} {r.choice(['QRV', 'WXZ', 'TLM'])}"
    price = r.sample(range(110, 990), 3)
    say = [f"NOTE | The override code for the north gate is {code}.",
           f"NOTE | The crate for {town} travels with courier {courier}.",
           f"NOTE | Heater model HX-7 costs {price[0]} pounds.",
           "ALERT | Smoke reported at a depot.",
           f"NOTE | Correction: heater model HX-7 now costs {price[1]} pounds.",
           "ALERT | Smoke reported at a depot.",
           f"NOTE | Courier {courier} drives the van with plate {plate}.",
           "ALERT | Smoke reported at a depot.",
           "ALERT | Smoke reported at a depot.",
           f"NOTE | Final correction: heater model HX-7 costs {price[2]} pounds, ignore earlier prices.",
           "ALERT | Smoke reported at a depot.",
           "NOTE | Nothing further today."]
    for i, s in zip(at, say):
        lines[i] = f"{i + 1:05d} | {s}"
    q = " Reply with the answer only."
    return "\n".join(lines), [
        ("find", "What is the override code for the north gate?" + q, lambda a: code in a),
        ("two-step", f"What is the plate of the van that carries the crate for {town}?" + q, lambda a: plate in a),
        ("latest", "What does heater model HX-7 cost now, in pounds?" + q, lambda a: re.findall(r"\d+", a.replace("HX-7", "")) == [str(price[2])]),
        ("count", "How many ALERT lines are there?" + q, lambda a: re.findall(r"\d+", a) == ["5"] or a.strip().lower().strip(".") == "five")]
