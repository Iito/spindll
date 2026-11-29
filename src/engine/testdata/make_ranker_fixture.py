"""Makes ranker-moe-tiny.rank and the scores it should give, with TsumuKey's trainer.

usage: python3 make_ranker_fixture.py PATH/TO/tsumukey-train   (needs torch and numpy)

The trainer's model.py builds the network and its export.py writes the file,
at sizes small enough to check in: 16 buckets, 4 context tokens, 2 languages,
8 dims, one transformer layer, a router over 2 experts of 3 hidden units, and
a shared head of 5. Every weight is random, then rounded to what the file
stores (fp16, and the embedding to int8 times an fp16 row scale, as export.py
quantizes it), so the model's own forward pass in eval mode gives the scores
spindll should read back from the file. Those go to ranker-moe-tiny.json.

Nothing is written into the trainer's checkout.
"""
import json
import os
import runpy
import sys
import tempfile
import types

trainer = os.path.abspath(sys.argv[1])
here = os.path.dirname(os.path.abspath(__file__))

# The trainer's sizes live in common.py; these replace them.
common = types.ModuleType("common")
common.BUCKETS, common.CTX, common.MAXNG, common.NL = 16, 4, 8, 2
sys.modules["common"] = common
sys.dont_write_bytecode = True
sys.path.insert(0, trainer)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from model import Ranker  # noqa: E402

B, CTX, MAXNG, NL = common.BUCKETS, common.CTX, common.MAXNG, common.NL
D, LAYERS, HIDDEN, EXPERTS, EHIDDEN = 8, 1, 5, 2, 3
NF = NL + 2  # export.py's feature count without the typed-word and task flags
HEADS = 4  # model.py's Block(d, 4)

torch.manual_seed(1)
rng = np.random.default_rng(1)
model = Ranker(D, LAYERS, HIDDEN, EXPERTS, shared=True, ehidden=EHIDDEN, nfeat=NF, nlang=NL)
model.eval()


def vectors(words):
    """model.wordvec over rows padded to MAXNG n-grams."""
    rows = torch.full((len(words), MAXNG), B, dtype=torch.long)
    for i, w in enumerate(words):
        rows[i, : len(w)] = torch.tensor(w, dtype=torch.long)
    return model.wordvec(rows)


def context(tokens, languages):
    """h for the last CTX tokens, padded in front as train.py's batches are."""
    used = tokens[-CTX:]
    x = torch.zeros(1, CTX, D)
    x[0, CTX - len(used):] = vectors(used)
    pad = torch.ones(1, CTX, dtype=torch.bool)
    pad[0, CTX - len(used):] = False
    langs = torch.tensor([[float(languages >> lang & 1) for lang in range(NL)]])
    return model.context(x, pad, langs)


def ngram_ids(count):
    return [int(i) for i in rng.integers(0, B, count)]


def random_tokens(count):
    return [ngram_ids(int(rng.integers(1, 7))) for _ in range(count)]


def gap(tokens, languages):
    """Router logit of expert 0 minus expert 1."""
    logits = model.router(context(tokens, languages))[0]
    return float(logits[0] - logits[1])


with torch.no_grad():
    for p in model.parameters():
        p.copy_((torch.randn_like(p) * 0.5).half().float())
    emb = model.emb.weight[:B].numpy().astype(np.float32)
    scale = np.abs(emb).max(1) / 127
    q = np.clip(np.round(emb / scale[:, None]), -127, 127)
    model.emb.weight[:B] = torch.from_numpy(q * scale.astype(np.float16).astype(np.float32)[:, None])
    model.emb.weight[B] = 0  # the padding row
    # Random weights can leave one expert winning every context; moving
    # expert 1's bias by the median gap splits random contexts between them.
    gaps = [gap(random_tokens(int(rng.integers(1, CTX + 3))), int(rng.integers(0, 1 << NL))) for _ in range(200)]
    model.router.bias[1] += float(np.median(gaps))
    model.router.bias.copy_(model.router.bias.half().float())

with tempfile.TemporaryDirectory() as tmp:
    checkpoint = os.path.join(tmp, "model.pt")
    args = dict(dim=D, layers=LAYERS, hidden=HIDDEN, experts=EXPERTS, shared=True, ehidden=EHIDDEN)
    torch.save({"args": args, "state": model.state_dict()}, checkpoint)
    sys.argv = ["export.py", checkpoint, os.path.join(here, "ranker-moe-tiny.rank")]
    runpy.run_path(os.path.join(trainer, "export.py"), run_name="__main__")

# Words of every length up to MAXNG, one with no n-grams and one with a repeat.
words = [ngram_ids(n) for n in range(1, MAXNG + 1)] + [[], [5, 5, 9]]
features = (rng.integers(-32, 33, (len(words), NF)) / 16).astype(np.float32)

def find(tokens_count, languages, expert=None):
    """A random context with a clear router winner, so that rounding in
    spindll can't flip it, and that winner `expert` if one is asked for."""
    for _ in range(1000):
        tokens = random_tokens(tokens_count)
        g = gap(tokens, languages)
        if abs(g) > 0.2 and expert in (None, int(g < 0)):
            return tokens
    return None


cases = []
with torch.no_grad():
    c = model.cproj(vectors(words))[None]

    def add(tokens, languages):
        h = context(tokens, languages)
        scores, _ = model.head(h, c, torch.from_numpy(features)[None])
        cases.append(dict(tokens=tokens, languages=languages, expert=int(model.last_top[0]),
                          context=[float(v) for v in h[0]], scores=[float(v) for v in scores[0]]))
        print(f"case {len(cases) - 1}: {len(tokens)} tokens, languages {languages:#04b}, "
              f"expert {cases[-1]['expert']}, router gap {gap(tokens, languages):+.2f}")

    # Fewer tokens than CTX, exactly CTX and more, and every language mask.
    for tokens_count, languages in [(1, 1), (2, 2), (4, 3), (6, 1), (3, 0), (5, 3)]:
        tokens = find(tokens_count, languages)
        if tokens is None:
            sys.exit(f"no clear router winner with {tokens_count} tokens; try another seed")
        add(tokens, languages)
    # Then at least two contexts for each expert.
    pool = [(t, lang) for t in range(1, CTX + 3) for lang in range(1 << NL)]
    for expert in range(EXPERTS):
        while sum(case["expert"] == expert for case in cases) < 2:
            found = [(t, lang, find(t, lang, expert)) for t, lang in pool]
            found = [(tokens, lang) for t, lang, tokens in found if tokens is not None]
            if not found:
                sys.exit(f"no context routes to expert {expert}; try another seed")
            add(*found[0])

with open(os.path.join(here, "ranker-moe-tiny.json"), "w") as f:
    json.dump(dict(heads=HEADS, words=words, features=[float(v) for v in features.flatten()], cases=cases), f, indent=1)
    f.write("\n")
