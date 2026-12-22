"""Search matching: 40 short notes, 40 questions that mostly avoid the note's
own words, each with one right note. Notes come in near-pairs, so a model that
only gets the topic right picks the wrong one half the time.
    OMLX_KEY=... python searchset.py http://127.0.0.1:8140 MODEL [MODEL ...]"""
import math, os, sys, time
import httpx

P = [
 ("Refunds are paid to the original card within five working days.", "How long until I get my money back?"),
 ("Exchanges for another size are free if posted within 30 days.", "The jumper is too small, can I swap it?"),
 ("The office closes at 6 pm; after that use the side entrance with a badge.", "How do I get into the building in the evening?"),
 ("Visitors must sign in at reception and wear a sticker.", "My client is coming for a meeting, what do they do on arrival?"),
 ("Restart the router by holding the rear button for ten seconds.", "The wifi is down, how do I reset the box?"),
 ("The guest wireless password changes every Monday and is printed in the lobby.", "Where can someone from outside find the internet login?"),
 ("Annual leave requests need two weeks' notice.", "How far ahead should I ask for a holiday?"),
 ("Call your manager before 9 am if you are ill.", "I woke up with a fever, who do I tell?"),
 ("Database backups run nightly at 02:00 and are kept for 30 days.", "Can we recover a table deleted last week?"),
 ("Log files are deleted after seven days to save disk space.", "Why can't I see server messages from last month?"),
 ("Deploys to production are frozen from 20 December to 3 January.", "Can I ship a release at Christmas?"),
 ("Every pull request needs one approval and green tests before merging.", "What has to happen before my code goes in?"),
 ("Expenses over 50 pounds need a receipt.", "Do I have to keep the bill for a 70 pound dinner?"),
 ("Train travel is booked through the portal, standard class only.", "How do I get tickets to Leeds for work?"),
 ("The cat should have half a tin of food twice a day.", "How much do I feed the kitty while you're away?"),
 ("The dog must not be let off the lead near the road.", "Can the puppy run free on the walk?"),
 ("Water the tomatoes every morning, the cactus once a month.", "Which plants need a daily drink?"),
 ("Prune the roses in late winter, just above a bud.", "When should I cut back the flowers?"),
 ("Bake the loaf at 220 degrees for 35 minutes.", "How hot should the oven be for bread?"),
 ("Let the dough rise until doubled, about an hour.", "How long do I leave the mixture before shaping?"),
 ("The boiler pressure should read between 1 and 1.5 bar.", "What is normal on the heating gauge?"),
 ("Bleed the radiators each autumn, starting downstairs.", "The top of the heater is cold, what should I do?"),
 ("Bins are collected on Tuesday; recycling on alternate Fridays.", "What day does the rubbish go out?"),
 ("Large items such as sofas are taken by the council for a fee.", "How do I get rid of an old couch?"),
 ("The warranty covers faults for two years but not accidental damage.", "I dropped my phone and the glass broke, is it covered?"),
 ("Batteries are guaranteed to hold 80 percent of their charge for one year.", "It runs flat by lunchtime after six months, is that normal?"),
 ("Take the tablets with food, never on an empty stomach.", "Can I have my medicine before breakfast?"),
 ("Do not drive for 24 hours after the anaesthetic.", "Can I take the car home from the operation?"),
 ("The lease ends on 31 May and needs two months' notice.", "By when must I tell the landlord I'm moving out?"),
 ("The deposit is held by a scheme and returned after the inspection.", "When do I get back what I paid at the start of renting?"),
 ("The function returns None when the key is missing instead of raising.", "What happens if I look up something that isn't in the dictionary?"),
 ("Requests are retried three times with exponential backoff.", "Does the client try again when the server fails?"),
 ("API keys are rotated every 90 days and stored in the vault.", "Where do we keep the access tokens?"),
 ("Two-factor login is required for all administrators.", "Do sysadmins need a code from their phone?"),
 ("The museum is free on the first Sunday of each month.", "When can we visit the exhibition without paying?"),
 ("The gallery cafe stops serving hot food at three.", "Can I still have a cooked lunch at four?"),
 ("The bus to the airport leaves every 20 minutes from stand B.", "How do I get to my flight by public transport?"),
 ("Bicycles may be taken on trains outside rush hour.", "Can I bring my bike on the 11 am service?"),
 ("The interest rate is fixed at 4.2 percent for five years.", "Will my mortgage payment change next year?"),
 ("Paying off the loan early costs one percent of the balance.", "Is there a charge if I clear my debt ahead of time?"),
]
STYLES = {"plain": ("", ""),
          "gemma": ("task: search result | query: ", "title: none | text: "),
          "bge": ("Represent this sentence for searching relevant passages: ", "")}


def main():
    base, models = sys.argv[1], sys.argv[2:]
    http = httpx.Client(timeout=60, headers={"Authorization": f"Bearer {os.environ.get('OMLX_KEY', '')}"})

    def embed(m, texts):
        r = http.post(base + "/v1/embeddings", json={"model": m, "input": texts}); r.raise_for_status()
        out = [d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"])]
        return [[x / (math.sqrt(sum(y * y for y in v)) or 1) for x in v] for v in out]
    for m in models:
        embed(m, ["warm up"])
        for s, (q0, d0) in STYLES.items():
            if s != "plain" and s not in m: continue
            t = time.time(); D = embed(m, [d0 + d for d, _ in P]); Q = embed(m, [q0 + q for _, q in P]); t = time.time() - t
            ranks = [sorted(range(len(P)), key=lambda j: -sum(a * b for a, b in zip(q, D[j]))).index(i) for i, q in enumerate(Q)]
            print(f"{m} {s}: first {sum(r == 0 for r in ranks)}/{len(P)}, in top 3 {sum(r < 3 for r in ranks)}/{len(P)}, "
                  f"{t * 1000 / 80:.1f} ms each, size {len(D[0])}; missed {[P[i][1][:34] for i, r in enumerate(ranks) if r]}")


if __name__ == "__main__":
    main()
