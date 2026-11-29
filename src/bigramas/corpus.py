"""Carga y tokenización del corpus humano para el nivel 2 (bigramas).

Corpus: selección de prosa narrativa de Project Gutenberg (corpus `gutenberg` de NLTK).
TinyStories no era accesible desde el entorno de ejecución; cualquier fichero de texto
plano sirve: basta con pasar otra lista de ficheros a `load_tokens`.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GUTENBERG = ROOT / "data" / "gutenberg"

# Prosa narrativa (se excluyen poesía, teatro y la Biblia, que tienen otra estructura).
PROSE_FILES = [
    "austen-emma.txt", "austen-persuasion.txt", "austen-sense.txt",
    "bryant-stories.txt", "burgess-busterbrown.txt", "carroll-alice.txt",
    "chesterton-ball.txt", "chesterton-brown.txt", "chesterton-thursday.txt",
    "edgeworth-parents.txt", "melville-moby_dick.txt",
]

TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|[.,;:!?]")


def load_tokens(files=PROSE_FILES, folder=GUTENBERG) -> list[str]:
    """Texto -> lista de tokens (palabras en minúscula y signos de puntuación)."""
    toks: list[str] = []
    for f in files:
        text = (folder / f).read_text(encoding="latin-1").lower()
        toks.extend(TOKEN_RE.findall(text))
    return toks


def build_ids(tokens: list[str], n: int) -> tuple[np.ndarray, list[str]]:
    """Vocabulario = n-1 tokens más frecuentes + <unk>. Devuelve ids (int32) y vocabulario."""
    common = [w for w, _ in Counter(tokens).most_common(n - 1)]
    vocab = common + ["<unk>"]
    index = {w: i for i, w in enumerate(common)}
    unk = n - 1
    ids = np.fromiter((index.get(t, unk) for t in tokens), dtype=np.int32, count=len(tokens))
    return ids, vocab


def bigram_counts(ids: np.ndarray, n: int) -> np.ndarray:
    """Matriz de conteos C[a, b] = nº de veces que b sigue a a."""
    pair = ids[:-1].astype(np.int64) * n + ids[1:]
    return np.bincount(pair, minlength=n * n).reshape(n, n).astype(np.float64)
