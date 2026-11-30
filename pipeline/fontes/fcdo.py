"""Avisos de viagem do governo do Reino Unido (FCDO), via API pública do GOV.UK.

Cada mudança no aviso de um país vem com data e uma nota curta. Contamos
as mudanças ligadas a segurança (tensão, espaço aéreo, ataques...) por dia.
Isso tem histórico desde o fim de 2018 e é gratuito, sem cadastro.
"""
import re

from ..util import baixar

PAISES = {
    "ira-israel": ["israel", "iran"],
    "russia-otan": ["russia", "estonia", "latvia", "lithuania", "poland", "finland"],
    "china-taiwan": ["taiwan", "china"],
}

# Palavras que indicam mudança de segurança (as notas são em inglês)
SEGURANCA = re.compile(
    r"tension|military|missile|airspace|air space|conflict|strike|attack|escalat|evacuat|"
    r"leave .*(now|immediately)|drone|rocket|hostilit|security situation|war\b|shelter",
    re.I,
)


def historico_pais(pais):
    j = baixar(f"https://www.gov.uk/api/content/foreign-travel-advice/{pais}", timeout=60).json()
    out = []
    for c in (j.get("details") or {}).get("change_history") or []:
        nota = c.get("note") or ""
        out.append({"data": c["public_timestamp"][:10], "seguranca": bool(SEGURANCA.search(nota)), "nota": nota[:200]})
    return out


def coletar(registro=None):
    """Devolve {frente: {data: {'mudancas': n, 'seguranca': n}}}."""
    saida, erros = {}, []
    for frente, paises in PAISES.items():
        dias = {}
        for p in paises:
            try:
                for c in historico_pais(p):
                    d = dias.setdefault(c["data"], {"mudancas": 0, "seguranca": 0})
                    d["mudancas"] += 1
                    d["seguranca"] += int(c["seguranca"])
            except Exception as e:
                erros.append(f"{p}: {e}")
        saida[frente] = dias
    if registro is not None:
        if any(saida.values()):
            registro.ok("fcdo", f"{sum(len(v) for v in saida.values())} dias com mudanças" + (f"; {len(erros)} falhas" if erros else ""))
        else:
            registro.falha("fcdo", "; ".join(erros))
    return saida
