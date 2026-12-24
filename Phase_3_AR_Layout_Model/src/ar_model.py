"""Autoregressive layout model and the two reference likelihoods it must beat.

Every model scores a token only against the values legal for its field
(position -> field is fixed), so uniform, factorised and AR likelihoods are
directly comparable. The two condition tokens are given, not scored.
"""
import math
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from layouts import EOS, FIELDS, INSTANCE, MAX_LEN, OFFSET, SIZES, VOCAB, field_at

FIELD_MASK = torch.full((MAX_LEN, VOCAB), float('-inf'))
for _pos in range(MAX_LEN):
    _f = field_at(_pos)
    FIELD_MASK[_pos, OFFSET[_f]:OFFSET[_f] + SIZES[_f]] = 0


class LayoutAR(nn.Module):
    def __init__(self, d=64, layers=2, heads=4, dropout=0.1):
        super().__init__()
        self.tok = nn.Embedding(VOCAB + 1, d)  # last index = padding
        self.pos = nn.Embedding(MAX_LEN, d)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, layers)
        self.head = nn.Linear(d, VOCAB)

    def forward(self, tokens):
        n = tokens.shape[1]
        causal = torch.triu(torch.full((n, n), float('-inf'), device=tokens.device), 1)
        h = self.tok(tokens) + self.pos(torch.arange(n, device=tokens.device))
        logits = self.head(self.body(h, mask=causal))
        # Logit at position i predicts token i+1; restrict it to that token's field.
        return logits + FIELD_MASK[1:n + 1].to(tokens.device)


def batch(seqs):
    x = torch.full((len(seqs), MAX_LEN), VOCAB, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s)
    return x


def ar_nll(model, seqs):
    """Summed NLL (nats) of the non-condition tokens of each sequence."""
    x = batch(seqs)
    model.eval()
    with torch.no_grad():
        logp = F.log_softmax(model(x[:, :-1]), -1)
    out = []
    for i, s in enumerate(seqs):
        out.append(-sum(logp[i, p - 1, s[p]].item() for p in range(2, len(s))))
    return np.array(out)


def train_ar(train, val, steps, seed, lr=1e-3):
    torch.manual_seed(seed)
    model = LayoutAR()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    x = batch(train)
    target = x[:, 1:].clone()
    target[:, 0] = -100  # the view token is a condition, not a prediction
    target[target == VOCAB] = -100
    best, best_state, history = math.inf, None, []
    for step in range(1, steps + 1):
        model.train()
        logits = model(x[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, VOCAB), target.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 25 == 0:
            v = ar_nll(model, val).mean()
            history.append({'step': step, 'train_token_nll': loss.item(), 'val_sequence_nll': v})
            # Early stopping on the validation group, the same selection rule as the detector.
            if v < best:
                best, best_state = v, {k: t.clone() for k, t in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model.eval(), history


@torch.no_grad()
def sample_ar(model, comp_tok, view_tok, n, seed, temperature=1.0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        s = [comp_tok, view_tok]
        while len(s) < MAX_LEN:
            logits = model(torch.tensor([s]))[0, -1] / temperature
            if len(s) == 2:
                logits[OFFSET['cls'] + EOS] = float('-inf')  # every real image has >= 1 joint
            if len(s) == MAX_LEN - 1:
                s.append(OFFSET['cls'] + EOS)
                break
            tok = int(torch.multinomial(F.softmax(logits, -1), 1, generator=g))
            s.append(tok)
            if field_at(len(s) - 1) == 'cls' and tok == OFFSET['cls'] + EOS:
                break
        out.append(s)
    return out


class Factorised:
    """Independent fields given the view; class/EOS also given the instance index. Add-one smoothing."""
    def __init__(self, seqs):
        self.counts = Counter()
        for s in seqs:
            for p in range(2, len(s)):
                self.counts[self.key(s, p) + (s[p],)] += 1
        self.totals = Counter()
        for k, c in self.counts.items():
            self.totals[k[:-1]] += c

    @staticmethod
    def key(s, p):
        f = field_at(p)
        return (s[1], f, (p - 2) // len(INSTANCE) if f == 'cls' else None)

    def logp(self, s, p):
        k = self.key(s, p)
        return math.log((self.counts[k + (s[p],)] + 1) / (self.totals[k] + SIZES[field_at(p)]))

    def nll(self, seqs):
        return np.array([-sum(self.logp(s, p) for p in range(2, len(s))) for s in seqs])

    def sample(self, comp_tok, view_tok, n, seed):
        rng = np.random.default_rng(seed)
        out = []
        for _ in range(n):
            s = [comp_tok, view_tok]
            while len(s) < MAX_LEN - 1:
                f = field_at(len(s))
                vals = np.arange(OFFSET[f], OFFSET[f] + SIZES[f])
                p = np.exp([self.logp(s + [v], len(s)) for v in vals])
                if len(s) == 2:
                    p[EOS] = 0
                s.append(int(rng.choice(vals, p=p / p.sum())))
                if f == 'cls' and s[-1] == OFFSET['cls'] + EOS:
                    break
            if s[-1] != OFFSET['cls'] + EOS:
                s = s[:MAX_LEN - 1] + [OFFSET['cls'] + EOS]
            out.append(s)
        return out


def uniform_nll(seqs):
    return np.array([sum(math.log(SIZES[field_at(p)]) for p in range(2, len(s))) for s in seqs])
