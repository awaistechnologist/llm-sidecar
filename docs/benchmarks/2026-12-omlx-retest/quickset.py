"""Short jobs, as the `fast` tier gets them: label, extract, rewrite."""
import json, re
LABELS = "billing, bug, feature request, account access, praise"
TICKETS = [
 ("I was charged twice for March, please refund one of them.", "billing"),
 ("The export button does nothing when I click it in Safari.", "bug"),
 ("It would be lovely if I could schedule reports for Mondays.", "feature request"),
 ("My reset email never arrives and I am locked out.", "account access"),
 ("Just wanted to say the new editor is a joy to use.", "praise"),
 ("Why does my invoice show VAT when we are a charity?", "billing"),
 ("Since the update the app closes itself when I open settings.", "bug"),
 ("Two-factor codes are rejected, so I cannot sign in.", "account access"),
 ("Any chance of a dark theme one day?", "feature request"),
 ("Love it! Though the total on my receipt is off by ten pounds, can you correct what I paid?", "billing"),
]


def js(a):
    m = re.search(r"\{.*\}", a, re.S)
    try: return json.loads(m.group(0)) if m else None
    except ValueError: return None


ITEMS = [(f"label-{i}", f"Label this support message with exactly one of: {LABELS}. Reply with the label only.\n\n{t}",
          lambda a, w=want: a.strip().strip(".\"'").lower() == w) for i, (t, want) in enumerate(TICKETS)]
X = "Reply with one JSON object and nothing else."
ITEMS += [
 ("json-contact", f'Extract name, email and phone (null if absent) from: "Hi, this is Marta Nowak, reach me at marta.n@example.org any time." {X}',
  lambda a: js(a) == {"name": "Marta Nowak", "email": "marta.n@example.org", "phone": None}),
 ("json-order", f'Extract items as a list of objects with "sku" and "qty" (integer), in order, under the key "items": "Please send two of AX-10, a dozen BR-7 and one CZ-99." {X}',
  lambda a: js(a) == {"items": [{"sku": "AX-10", "qty": 2}, {"sku": "BR-7", "qty": 12}, {"sku": "CZ-99", "qty": 1}]}),
 ("json-date", f'Today is Tuesday 22 December 2026. Give {{"date": "YYYY-MM-DD", "time": "HH:MM"}} for: "Let us meet next Monday at quarter past three in the afternoon." {X}',
  lambda a: js(a) == {"date": "2026-12-28", "time": "15:15"}),
 ("json-money", f'Give {{"total": number, "currency": ISO code}} for: "The bill came to one thousand two hundred and five euros and fifty cents." {X}',
  lambda a: js(a) == {"total": 1205.5, "currency": "EUR"}),
 ("translate", "Translate to French. Reply with the translation only: The library closes at six.",
  lambda a: "biblioth" in a.lower() and "ferme" in a.lower() and ("18" in a or "six" in a.lower()) and len(a) < 80),
 ("title", "Write a title of at most six words, with no quotation marks, for an article about bees returning to city rooftops. Reply with the title only.",
  lambda a: 1 < len(a.split()) <= 6 and not set('"“”') & set(a) and "\n" not in a.strip()),
 ("summary", "Summarise in one sentence of at most 20 words, and keep the number: The council voted on Tuesday, after a debate that ran past midnight, to spend 4.2 million pounds repairing the old swimming pool instead of building a new one, a choice many residents had asked for.",
  lambda a: "4.2" in a and len(a.split()) <= 20 and "pool" in a.lower()),
 ("grammar", "Correct the grammar. Reply with the corrected sentence only: Me and him goes to the shop yesterday.",
  lambda a: re.sub(r"[^a-z ]", "", a.lower()).strip() == "he and i went to the shop yesterday"),
 ("yes-no", "Does this sentence contain a date? Reply yes or no only: We signed the lease on the third of May.",
  lambda a: a.strip().strip(".").lower() == "yes"),
 ("sort", "Sort alphabetically and reply with the words separated by commas and nothing else: pear, fig, apple, date, cherry",
  lambda a: re.sub(r"\s", "", a.strip().strip(".").lower()) == "apple,cherry,date,fig,pear"),
]
