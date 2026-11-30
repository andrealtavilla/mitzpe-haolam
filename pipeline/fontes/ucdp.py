"""Conflitos entre Estados desde 1946 (UCDP/PRIO, conjunto Dyadic), download
gratuito e sem cadastro. Usado só para a taxa-base (prior) antes de 2018."""
import csv
import io
import zipfile

from ..util import baixar

URLS = ["https://ucdp.uu.se/downloads/dyadic/ucdp-dyadic-251-csv.zip",
        "https://ucdp.uu.se/downloads/dyadic/ucdp-dyadic-241-csv.zip"]

# Como cada país aparece nos nomes dos lados no UCDP
NOMES = {
    "IRN": ["Iran"], "ISR": ["Israel"], "USA": ["United States"],
    "RUS": ["Russia", "Soviet Union"], "CHN": ["China"], "TWN": ["Taiwan"],
}


def _tem(lado, codigos):
    return any(n in lado for c in codigos for n in NOMES.get(c, [c]))


def anos_ativos(lados_a, lados_b):
    """Anos em que houve díade interestatal ativa entre os dois lados."""
    ultimo_erro = None
    for url in URLS:
        try:
            r = baixar(url, timeout=120)
            break
        except Exception as e:
            ultimo_erro = e
    else:
        raise ultimo_erro
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        nome = next(n for n in z.namelist() if n.endswith(".csv"))
        linhas = list(csv.DictReader(io.TextIOWrapper(z.open(nome), encoding="utf-8", errors="replace")))
    anos = set()
    for l in linhas:
        if str(l.get("type_of_conflict")) != "2":   # 2 = interestatal
            continue
        a, b = l.get("side_a", ""), l.get("side_b", "")
        if (_tem(a, lados_a) and _tem(b, lados_b)) or (_tem(a, lados_b) and _tem(b, lados_a)):
            anos.add(int(l["year"]))
    return sorted(anos)
