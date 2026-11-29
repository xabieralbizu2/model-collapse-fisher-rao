"""Nivel 3: bucle recursivo de entrenamiento con datos sintéticos en un modelo de lenguaje real.

Generación 0 = modelo preentrenado TinyStories-33M (entrenado solo con historias humanas).
En cada generación k = 0..K:
  1. Evaluar el modelo actual en historias humanas reservadas (perplejidad, entropía predictiva).
  2. Generar n_syn historias con temperatura T (texto sintético) y medir su diversidad.
  3. (si k < K) Añadir n_syn historias sintéticas y mu * n_syn historias humanas nuevas al conjunto
     acumulado D (como en el artículo) y ajustar el modelo desde sus pesos actuales con
     train_steps pasos de gradiente sobre lotes muestreados de D.
Opcional: --lam > 0 añade lam * KL(p_ref || p_modelo) por token, con p_ref = el modelo de la
generación 0 congelado (regularizador de la sección 7.2).

Uso típico (GPU):
    python lm_loop.py --mus 0,1,4 --T 0.7 --K 4
Prueba rápida sin descargas (procesador, modelo aleatorio diminuto, texto local):
    python lm_loop.py --smoke --smoke_text ../../data/gutenberg/carroll-alice.txt
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import DynamicCache


# ----------------------------------------------------------------------------- argumentos
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="roneneldan/TinyStories-33M")
    p.add_argument("--tokenizer", default="EleutherAI/gpt-neo-125M")
    p.add_argument("--mus", default="0,1,4", help="lista de mu separada por comas")
    p.add_argument("--T", type=float, default=0.7, help="temperatura de generación")
    p.add_argument("--K", type=int, default=4, help="número de reentrenamientos")
    p.add_argument("--n_syn", type=int, default=2000, help="historias sintéticas por generación")
    p.add_argument("--n_init", type=int, default=2000, help="historias humanas en D_0")
    p.add_argument("--pool_stories", type=int, default=200_000, help="historias humanas disponibles")
    p.add_argument("--eval_stories", type=int, default=500)
    p.add_argument("--max_new", type=int, default=400, help="tokens máximos por historia generada")
    p.add_argument("--gen_batch", type=int, default=200)
    p.add_argument("--train_steps", type=int, default=400)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--micro", type=int, default=4, help="microlote (acumulación de gradiente)")
    p.add_argument("--seq", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=0, help="pasos de calentamiento; >0 activa además el "
                   "decaimiento lineal de la tasa de aprendizaje hasta cero en cada generación")
    p.add_argument("--human_only", action="store_true",
                   help="control: en cada generación se añaden (1 + mu) * n_syn historias humanas y ninguna sintética")
    p.add_argument("--lam", type=float, default=0.0, help="peso del regularizador KL (0 = sin él)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results_lm")
    p.add_argument("--mem_frac", type=float, default=0.7, help="tope de memoria de la tarjeta (fracción)")
    p.add_argument("--smoke", action="store_true", help="prueba sin descargas con modelo diminuto")
    p.add_argument("--smoke_text", default="../../data/gutenberg/carroll-alice.txt")
    return p.parse_args()


# ----------------------------------------------------------------------------- tokenizadores
class HFTok:
    """Envoltorio mínimo del tokenizador de Hugging Face."""

    def __init__(self, name):
        from transformers import AutoTokenizer
        self.t = AutoTokenizer.from_pretrained(name)
        self.eos = self.t.eos_token_id
        self.bos = self.t.bos_token_id if self.t.bos_token_id is not None else self.eos
        self.vocab_size = len(self.t)

    def encode(self, s):
        return self.t(s, add_special_tokens=False)["input_ids"]

    def encode_many(self, texts, bs=2000):
        out = []
        for i in range(0, len(texts), bs):
            out.extend(self.t(texts[i:i + bs], add_special_tokens=False)["input_ids"])
        return out

    def decode(self, ids):
        return self.t.decode(ids)


class WordTok:
    """Tokenizador por palabras para la prueba rápida (sin descargas)."""

    def __init__(self, texts, n=1000):
        words = Counter(w for s in texts for w in re.findall(r"[a-z']+|[.,!?]", s.lower()))
        self.itos = ["<eos>", "<unk>"] + [w for w, _ in words.most_common(n - 2)]
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.eos = self.bos = 0
        self.vocab_size = len(self.itos)

    def encode(self, s):
        return [self.stoi.get(w, 1) for w in re.findall(r"[a-z']+|[.,!?]", s.lower())]

    def encode_many(self, texts):
        return [self.encode(s) for s in texts]

    def decode(self, ids):
        return " ".join(self.itos[i] for i in ids)


# ----------------------------------------------------------------------------- datos
def load_stories(args):
    if args.smoke:
        text = Path(args.smoke_text).read_text(encoding="latin-1")
        words = text.split()
        chunks = [" ".join(words[i:i + 120]) for i in range(0, len(words) - 120, 120)]
        random.Random(0).shuffle(chunks)
        return chunks[:-60], chunks[-60:]
    from datasets import load_dataset
    train = load_dataset("roneneldan/TinyStories", split=f"train[:{args.pool_stories}]")["text"]
    valid = load_dataset("roneneldan/TinyStories", split="validation")["text"]
    train = [s.strip() for s in train if len(s.strip()) > 0]
    valid = [s.strip() for s in valid if len(s.strip()) > 0]
    return train, valid


def make_batch(D, tok, batch, seq, rng, device):
    """Lote de historias de D concatenadas (separadas por fin de texto) y cortadas en trozos de seq.

    Las historias sintéticas que alcanzan max_new sin terminar también llevan el separador; por eso
    conviene un max_new holgado (se mide en la columna frac_trunc)."""
    need = batch * seq
    stream = []
    while len(stream) < need:
        stream.extend(D[rng.randrange(len(D))] + [tok.eos])
    x = torch.tensor(stream[:need], dtype=torch.long, device=device).view(batch, seq)
    return x


# ----------------------------------------------------------------------------- modelo
def load_model(args, tok, device):
    if args.smoke:
        from transformers import GPTNeoConfig, GPTNeoForCausalLM
        cfg = GPTNeoConfig(vocab_size=tok.vocab_size, hidden_size=64, num_layers=2, num_heads=4,
                           attention_types=[[["global"], 2]], max_position_embeddings=512,
                           bos_token_id=tok.bos, eos_token_id=tok.eos)
        return GPTNeoForCausalLM(cfg).to(device)
    from transformers import AutoModelForCausalLM
    # Pesos en precisión simple (float32): la precisión mixta la aplica autocast al entrenar.
    return AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(device)


class PreallocCache(DynamicCache):
    """Caché de claves y valores con memoria reservada de una vez. La de transformers crece en cada
    paso y fragmenta la memoria de la tarjeta (5,7 GB frente a 1 GB para 64 historias)."""

    def __init__(self, max_len):
        super().__init__()
        self.max_len, self.k, self.v, self.n = max_len, {}, {}, {}

    def update(self, key, value, layer_idx, *args, **kwargs):
        if layer_idx not in self.k:
            b, h, _, d = key.shape
            self.k[layer_idx] = key.new_empty(b, h, self.max_len, d)
            self.v[layer_idx] = key.new_empty(b, h, self.max_len, d)
            self.n[layer_idx] = 0
        i, j = self.n[layer_idx], self.n[layer_idx] + key.shape[2]
        self.n[layer_idx] = j
        self.k[layer_idx][:, :, i:j], self.v[layer_idx][:, :, i:j] = key, value
        return self.k[layer_idx][:, :, :j], self.v[layer_idx][:, :, :j]

    def get_seq_length(self, layer_idx=0):
        return self.n.get(layer_idx, 0)


@torch.no_grad()
def generate(model, tok, n, T, max_new, bs, device):
    """Muestrea n historias desde el símbolo de inicio con softmax(logits / T), sin truncar.

    Devuelve las historias y la fracción que se cortó en max_new sin llegar al fin de texto."""
    model.eval()
    out, cut = [], 0
    for i in range(0, n, bs):
        free_cache(device)
        b = min(bs, n - i)
        cache = PreallocCache(max_new)
        x = torch.full((b, 1), tok.bos, dtype=torch.long, device=device)
        done = torch.zeros(b, dtype=torch.bool, device=device)
        toks = []
        for t in range(max_new):
            logits = model(input_ids=x, past_key_values=cache, use_cache=True,
                           position_ids=torch.full((1, 1), t, device=device)).logits[:, -1].float()
            x = torch.multinomial(torch.softmax(logits / T, -1), 1)
            toks.append(x)
            done |= x[:, 0] == tok.eos
            if t % 20 == 19 and bool(done.all()):
                break
        for row in torch.cat(toks, 1).tolist():
            if tok.eos in row:
                row = row[:row.index(tok.eos)]
            else:
                cut += 1
            if len(row) > 0:
                out.append(row)
    return out, cut / n


@torch.no_grad()
def evaluate(model, valid_ids, device, bs=4):
    """Perplejidad y entropía predictiva media sobre historias humanas reservadas."""
    model.eval()
    tot_nll, tot_ent, tot_n = 0.0, 0.0, 0
    for i in range(0, len(valid_ids), bs):
        chunk = [s[:512] for s in valid_ids[i:i + bs] if len(s) > 1]
        if not chunk:
            continue
        L = max(len(s) for s in chunk)
        x = torch.zeros((len(chunk), L), dtype=torch.long, device=device)
        m = torch.zeros((len(chunk), L), dtype=torch.bool, device=device)
        for j, s in enumerate(chunk):
            x[j, :len(s)] = torch.tensor(s, device=device)
            m[j, :len(s)] = True
        with autocast(device):
            logits = model(input_ids=x, attention_mask=m.long()).logits[:, :-1].float()
        tgt, mm = x[:, 1:], m[:, 1:]
        logp = F.log_softmax(logits, dim=-1)
        nll = -logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        ent = -(logp.exp() * logp).sum(-1)
        tot_nll += nll[mm].sum().item()
        tot_ent += ent[mm].sum().item()
        tot_n += mm.sum().item()
    return math.exp(tot_nll / tot_n), tot_ent / tot_n


def free_cache(device):
    """Libera la memoria reservada: si se llena la tarjeta, Windows la desborda y todo va lentísimo."""
    if device == "cuda":
        torch.cuda.empty_cache()


def autocast(device):
    if device == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


def train(model, ref, D, tok, args, device, rng):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    sched = None
    if args.warmup > 0:
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min((s + 1) / args.warmup, (args.train_steps - s) / (args.train_steps - args.warmup)))
    for step in range(args.train_steps):
        x = make_batch(D, tok, args.batch, args.seq, rng, device)
        opt.zero_grad(set_to_none=True)
        parts = x.split(args.micro)                    # microlotes: mismo gradiente, menos memoria
        for xb in parts:
            with autocast(device):
                logits = model(input_ids=xb).logits.float()
            logp = F.log_softmax(logits, dim=-1)
            loss = F.nll_loss(logp[:, :-1].flatten(0, 1), xb[:, 1:].flatten())
            if args.lam > 0:
                with torch.no_grad(), autocast(device):
                    ref_logits = ref(input_ids=xb).logits.float()
                ref_logp = F.log_softmax(ref_logits, dim=-1)
                loss = loss + args.lam * (ref_logp.exp() * (ref_logp - logp)).sum(-1).mean()
            (loss * len(xb) / len(x)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if sched is not None:
            sched.step()
    model.eval()


# ----------------------------------------------------------------------------- métricas de texto
def distinct(stories, k):
    grams, total = set(), 0
    for s in stories:
        for i in range(len(s) - k + 1):
            grams.add(tuple(s[i:i + k]))
            total += 1
    return len(grams) / max(total, 1)


def distinct_fixed(stories, k, budget):
    """Como distinct, pero sobre los primeros `budget` tokens: no depende de la longitud media."""
    out, n = [], 0
    for s in stories:
        s = s[:budget - n]
        out.append(s)
        n += len(s)
        if n >= budget:
            break
    return distinct(out, k)


def unigram(stories, V):
    c = np.bincount(np.concatenate([np.asarray(s) for s in stories]), minlength=V).astype(float)
    return c / c.sum()


def d_fr(p, q):
    return float(np.arccos(np.clip(np.sqrt(p * q).sum(), 0, 1)))


# ----------------------------------------------------------------------------- bucle
def run_mu(mu, args, tok, pool_ids, valid_ids, human_ref, device):
    rng = random.Random(1000 * args.seed + int(round(10 * mu)))
    torch.manual_seed(1000 * args.seed + int(round(10 * mu)))
    model = load_model(args, tok, device)
    ref = None
    if args.lam > 0:
        ref = load_model(args, tok, device)
        ref.load_state_dict(model.state_dict())
        ref.eval()
        for p_ in ref.parameters():
            p_.requires_grad_(False)
    order = list(range(len(pool_ids)))
    rng.shuffle(order)
    cursor = 0

    def take(n):
        nonlocal cursor
        idx = order[cursor:cursor + n]
        cursor += n
        if len(idx) < n:
            raise RuntimeError("Se acabaron las historias humanas: sube --pool_stories")
        return [pool_ids[i] for i in idx]

    D = take(args.n_init)
    human_used = args.n_init
    rows, out = [], Path(args.out)
    samples = open(out / f"samples_mu{mu}_lam{args.lam}.txt", "w", encoding="utf-8")
    for k in range(args.K + 1):
        t0 = time.time()
        ppl, ent = evaluate(model, valid_ids, device)
        free_cache(device)
        t1 = time.time()
        syn, frac_trunc = generate(model, tok, args.n_syn, args.T, args.max_new, args.gen_batch, device)
        t2 = time.time()
        budget = human_ref["budget"]
        rec = dict(mu=mu, T=args.T, lam=args.lam, gen=k, ppl_human=ppl, pred_entropy=ent,
                   distinct1=distinct(syn, 1), distinct2=distinct(syn, 2),
                   distinct2_ratio=distinct(syn, 2) / human_ref["distinct2"],
                   unigram_dfr=d_fr(unigram(syn, tok.vocab_size), human_ref["unigram"]),
                   distinct2_fixed_ratio=distinct_fixed(syn, 2, budget) / human_ref["distinct2_fixed"],
                   frac_trunc=frac_trunc, mean_len=float(np.mean([len(s) for s in syn])),
                   human_stories_used=human_used, D_size=len(D))
        samples.write(f"\n===== mu={mu} generación {k} =====\n")
        for s in syn[:5]:
            samples.write(tok.decode(s) + "\n---\n")
        samples.flush()
        free_cache(device)
        t3 = time.time()
        if k < args.K:
            hum = take(int(round((mu + args.human_only) * args.n_syn)))
            human_used += len(hum)
            D = D + ([] if args.human_only else syn) + hum                      # datos acumulados, como en el artículo
            train(model, ref, D, tok, args, device, rng)
        rec["sec_eval"], rec["sec_gen"], rec["sec_train"] = t1 - t0, t2 - t1, time.time() - t3
        rec["seconds"] = time.time() - t0
        rows.append(rec)
        print(json.dumps({k_: (round(v, 4) if isinstance(v, float) else v) for k_, v in rec.items()}),
              flush=True)
        pd.DataFrame(rows).to_csv(out / f"metrics_mu{mu}_lam{args.lam}.csv", index=False)
    samples.close()
    del model, ref
    if device == "cuda":
        torch.cuda.empty_cache()
    return rows


def setup_windows():
    """Solo para este proceso: evita la suspensión del equipo y que Windows ralentice el procesador
    por ir en segundo plano (sin esto, generar texto tarda unas diez veces más)."""
    if sys.platform != "win32":
        return
    import ctypes

    class Throttling(ctypes.Structure):
        _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]

    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    proc = ctypes.c_void_p(k32.GetCurrentProcess())
    state = Throttling(1, 1, 0)
    k32.SetProcessInformation(proc, 4, ctypes.byref(state), ctypes.sizeof(state))
    k32.SetPriorityClass(proc, 0x8000)                 # prioridad por encima de lo normal
    k32.SetThreadExecutionState(0x80000001)


def main():
    args = parse_args()
    if args.smoke:
        args.n_syn, args.n_init, args.eval_stories = 40, 40, 30
        args.max_new, args.gen_batch, args.train_steps, args.batch, args.seq = 40, 20, 20, 8, 64
        args.K = 2
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("dispositivo:", device, torch.cuda.get_device_name(0) if device == "cuda" else "", flush=True)
    setup_windows()
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.mem_frac)
    random.seed(args.seed)
    np.random.seed(args.seed)
    Path(args.out).mkdir(parents=True, exist_ok=True)

    pool, valid = load_stories(args)
    tok = WordTok(pool) if args.smoke else HFTok(args.tokenizer)
    print(f"historias humanas: {len(pool)} de entrenamiento, {len(valid)} de validación", flush=True)
    mus = [float(m) for m in args.mus.split(",")]
    need = args.n_init + args.K * int(round((max(mus) + args.human_only) * args.n_syn))
    if need > len(pool):
        raise SystemExit(f"Hacen falta {need} historias humanas y solo hay {len(pool)}: "
                         f"sube --pool_stories o baja --n_syn / --K.")
    valid_ids = tok.encode_many(valid[:args.eval_stories])
    t0 = time.time()
    pool_ids = tok.encode_many(pool)
    print(f"tokenización: {time.time() - t0:.0f} s", flush=True)
    # Referencia humana para la diversidad: n_syn historias humanas que no se usan para entrenar.
    ref_h = tok.encode_many(valid[-args.n_syn:]) if len(valid) > args.n_syn + args.eval_stories \
        else pool_ids[-args.n_syn:]
    ref_h = [s[:args.max_new] for s in ref_h]
    budget = int(0.5 * sum(len(s) for s in ref_h))     # mitad de la muestra humana: tokens comunes a todos
    human_ref = dict(distinct2=distinct(ref_h, 2), unigram=unigram(ref_h, tok.vocab_size), budget=budget,
                     distinct2_fixed=distinct_fixed(ref_h, 2, budget))
    h1, h2 = ref_h[::2], ref_h[1::2]
    info = dict(vars(args), human_mean_len=float(np.mean([len(s) for s in ref_h])),
                human_distinct2=human_ref["distinct2"], human_budget_tokens=budget,
                human_half_vs_half_dfr=d_fr(unigram(h1, tok.vocab_size), unigram(h2, tok.vocab_size)),
                device=torch.cuda.get_device_name(0) if device == "cuda" else "cpu")
    tag = "_".join(f"{m:g}" for m in mus)
    json.dump(info, open(Path(args.out) / f"config_mu{tag}_lam{args.lam}.json", "w"), indent=2)

    all_rows = []
    for mu in mus:
        all_rows += run_mu(mu, args, tok, pool_ids, valid_ids, human_ref, device)
    pd.DataFrame(all_rows).to_csv(Path(args.out) / f"metrics_all_lam{args.lam}.csv", index=False)
    print("terminado", flush=True)


if __name__ == "__main__":
    main()
