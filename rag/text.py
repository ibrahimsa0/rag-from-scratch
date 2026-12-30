"""Metin işleme: Türkçe'ye uygun küçük harfe çevirme ve token'laştırma."""
import re

TOKEN_RE = re.compile(r"\w+", re.UNICODE)

STOPWORDS = {
    "ve", "ile", "bir", "bu", "şu", "o", "mi", "mı", "mu", "mü", "ne", "nasıl",
    "için", "da", "de", "ki", "kaç", "kadar", "gibi", "çok", "en", "daha", "ya",
    "veya", "ise", "ama", "fakat", "ben", "sen", "biz", "var", "yok", "olan",
    "olarak", "lazım", "gerek", "gerekir", "mı", "midir", "mıdır",
}

STEM_LEN = 5


def turkish_lower(s: str) -> str:
    step1 = s.replace("İ", "i")
    step2 = step1.replace("I", "ı")
    return step2.lower()


def tokenize(text: str, stem: bool = True) -> list[str]:
    lowered = turkish_lower(text)
    raw_tokens = TOKEN_RE.findall(lowered)
    tokens: list[str] = []

    for tok in raw_tokens:
        if tok in STOPWORDS:
            continue

        if stem:
            piece = tok[:STEM_LEN]
        else:
            piece = tok

        tokens.append(piece)

    return tokens