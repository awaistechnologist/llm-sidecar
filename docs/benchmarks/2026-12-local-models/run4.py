"""run3 plus two extra sets: hard (10 harder coding tasks, 360 s cap) and vision (14 image questions, 240 s cap)."""
import json, sys
import run3, hardset, visionset
_orig = run3.variant
def variant(model, tag, extra, sets):
    v = _orig(model, tag, extra, sets)
    if "hard" in sets:
        run3.CAP = 360; v["hard"] = run3.run_set(model, tag, extra, "hard", hardset.ITEMS); run3.CAP = 240
    if "vision" in sets: v["vision"] = run3.run_set(model, tag, extra, "vision", visionset.CHAT_ITEMS)
    return v
run3.variant = variant
if __name__ == "__main__":
    model, place, sets = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
    variants = json.loads(sys.argv[4]) if len(sys.argv) > 4 else [["default", {}]]
    o = run3.main(model, place, variants, sets)
    json.dump(o, open("r4-%s-%s-%s.json" % (model.split("/")[-1], place.replace(":", "_"), "+".join(sets)), "w"), indent=1)
