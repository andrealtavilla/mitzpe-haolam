"""Coleta de eventos do GDELT 2.0 e agregação diária por frente.

Arquivos de 15 em 15 minutos (gdeltv2/...export.CSV.zip), gratuitos e sem
cadastro. O histórico de 90 dias e a janela das últimas 24 horas vêm da MESMA
fonte, para que a comparação com o normal seja justa. (Na primeira versão o
histórico vinha do GDELT 1.0 diário, que conta eventos de outro jeito e fazia
as últimas 24h parecerem até 10× abaixo do normal.)
"""
import csv
import io
import zipfile
from datetime import date, datetime, timedelta, timezone

from ..config import FRENTES
from ..util import baixar

# Índices das colunas no CSV do GDELT
C_A1_PAIS, C_A2_PAIS = 7, 17
C_RAIZ = 28          # EventRootCode (CAMEO, 2 dígitos)
C_GOLDSTEIN = 30
C_ARTIGOS = 33
C_TOM = 34

URL_ULTIMO = "http://data.gdeltproject.org/gdeltv2/lastupdate.txt"
URL_15MIN = "http://data.gdeltproject.org/gdeltv2/{ts}.export.CSV.zip"

# Lados de cada frente como conjuntos, para busca rápida
_LADOS = {f: (set(a), set(b)) for f, (a, b) in FRENTES.items()}


def frente_do_evento(a1, a2):
    """Devolve a frente a que o par de atores pertence, ou None.

    Conta nas duas direções (A ataca B ou B ataca A). Eventos dentro do mesmo
    lado (ex.: Israel e EUA) não contam.
    """
    if not a1 or not a2 or a1 == a2:
        return None
    for f, (x, y) in _LADOS.items():
        if (a1 in x and a2 in y) or (a1 in y and a2 in x):
            return f
    return None


def novo_agregado():
    return {"eventos": 0, "ameacas_13": 0, "postura_15": 0, "forca_18_20": 0,
            "artigos": 0, "soma_goldstein": 0.0, "soma_tom": 0.0}


def agregar_linhas(linhas, acumulado=None):
    """Soma as métricas por frente a partir das linhas do CSV (listas de campos)."""
    acc = acumulado if acumulado is not None else {f: novo_agregado() for f in FRENTES}
    acc.setdefault("_total", 0)
    for c in linhas:
        if len(c) <= C_TOM:
            continue
        acc["_total"] += 1  # todos os eventos do mundo, para normalizar
        f = frente_do_evento(c[C_A1_PAIS], c[C_A2_PAIS])
        if f is None:
            continue
        a = acc[f]
        a["eventos"] += 1
        raiz = c[C_RAIZ]
        if raiz == "13":
            a["ameacas_13"] += 1
        elif raiz == "15":
            a["postura_15"] += 1
        elif raiz in ("18", "19", "20"):
            a["forca_18_20"] += 1
        try:
            a["artigos"] += int(c[C_ARTIGOS] or 0)
            a["soma_goldstein"] += float(c[C_GOLDSTEIN] or 0)
            a["soma_tom"] += float(c[C_TOM] or 0)
        except ValueError:
            pass
    return acc


def finalizar(acc):
    """Transforma somas em médias."""
    saida = {"_total_eventos": acc.get("_total", 0)}
    for f, a in acc.items():
        if f.startswith("_"):
            continue
        n = a["eventos"]
        saida[f] = {
            "eventos": n,
            "ameacas_13": a["ameacas_13"],
            "postura_15": a["postura_15"],
            "forca_18_20": a["forca_18_20"],
            "artigos": a["artigos"],
            "goldstein_medio": round(a["soma_goldstein"] / n, 3) if n else None,
            "tom_medio": round(a["soma_tom"] / n, 3) if n else None,
        }
    return saida


def _linhas_do_zip(conteudo):
    with zipfile.ZipFile(io.BytesIO(conteudo)) as z:
        with z.open(z.namelist()[0]) as fh:
            texto = io.TextIOWrapper(fh, encoding="utf-8", errors="replace")
            yield from csv.reader(texto, delimiter="\t")


def _coletar_janela(fim, n_arquivos, acc=None):
    """Agrega n arquivos de 15 min terminando em `fim` (inclusive)."""
    acc = acc if acc is not None else {f: novo_agregado() for f in FRENTES}
    acc.setdefault("_total", 0)
    ok = 0
    for i in range(n_arquivos):
        t = fim - timedelta(minutes=15 * i)
        try:
            r = baixar(URL_15MIN.format(ts=t.strftime("%Y%m%d%H%M%S")), tentativas=2, timeout=60)
            agregar_linhas(_linhas_do_zip(r.content), acc)
            ok += 1
        except Exception:
            continue  # o GDELT às vezes pula um intervalo
    return acc, ok


def coletar_dia(d: date):
    """Métricas por frente de um dia UTC inteiro (96 arquivos de 15 min).

    Levanta erro se faltar mais de 10% dos arquivos, para o dia ser
    tentado de novo na próxima execução em vez de entrar incompleto.
    """
    fim = datetime(d.year, d.month, d.day, 23, 45, tzinfo=timezone.utc)
    acc, ok = _coletar_janela(fim, 96)
    if ok < 86:
        raise RuntimeError(f"só {ok} de 96 arquivos")
    saida = finalizar(acc)
    saida["_arquivos"] = ok
    return saida


def coletar_ultimas_24h():
    """Métricas por frente das últimas 24 horas (96 arquivos de 15 minutos).

    Devolve (métricas, arquivos_ok, arquivos_total). Arquivos faltando são
    ignorados: o GDELT às vezes pula um intervalo.
    """
    ultimo = baixar(URL_ULTIMO, timeout=30).text.split()
    url_export = next(x for x in ultimo if x.endswith(".export.CSV.zip"))
    ts = datetime.strptime(url_export.rsplit("/", 1)[1][:14], "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    acc, ok = _coletar_janela(ts, 96)
    return finalizar(acc), ok, 96, ts.isoformat()


URL_DIARIO_V1 = "http://data.gdeltproject.org/events/{d}.export.CSV.zip"


def coletar_dia_v1(d: date):
    """Métricas de um dia a partir do arquivo diário do GDELT 1.0.

    Usado só no backtest (2018 em diante), porque baixar 96 arquivos de
    15 minutos por dia para 9 anos seria pesado demais. A contagem de
    eventos bate com a do 2.0 (conferido na Fase 2) e tudo é normalizado
    pelo total global, então as duas séries são comparáveis.
    """
    r = baixar(URL_DIARIO_V1.format(d=d.strftime("%Y%m%d")), timeout=300)
    return finalizar(agregar_linhas(_linhas_do_zip(r.content)))
