"""Configuração central: frentes, códigos de país e parâmetros."""

# Códigos CAMEO de país (3 letras) usados pelo GDELT.
# Membros da OTAN em 2026 (32 países).
OTAN = [
    "ALB", "BEL", "BGR", "CAN", "HRV", "CZE", "DNK", "EST", "FIN", "FRA", "DEU",
    "GRC", "HUN", "ISL", "ITA", "LVA", "LTU", "LUX", "MNE", "NLD", "MKD", "NOR",
    "POL", "PRT", "ROU", "SVK", "SVN", "ESP", "SWE", "TUR", "GBR", "USA",
]

# Cada frente tem dois lados. Um evento conta para a frente quando o ator 1
# está de um lado e o ator 2 do outro (em qualquer direção).
FRENTES = {
    "ira-israel": (["IRN"], ["ISR", "USA"]),
    "russia-otan": (["RUS"], OTAN),
    "china-taiwan": (["CHN"], ["TWN"]),
}

# Janela da linha de base para os z-scores (dias)
JANELA_BASE = 90

# Tickers de mercado (Yahoo Finance), com alternativa no Stooq
MERCADOS = {
    "brent": {"yahoo": "BZ=F", "stooq": "cb.f", "nome": "Petróleo Brent"},
    "ouro": {"yahoo": "GC=F", "stooq": "gc.f", "nome": "Ouro"},
    "ita": {"yahoo": "ITA", "stooq": "ita.us", "nome": "ETF de defesa ITA"},
    "usd_ils": {"yahoo": "ILS=X", "stooq": "usdils", "nome": "Dólar/shekel"},
    "usd_rub": {"yahoo": "RUB=X", "stooq": "usdrub", "nome": "Dólar/rublo"},
    "usd_twd": {"yahoo": "TWD=X", "stooq": "usdtwd", "nome": "Dólar/dólar taiwanês"},
}

# Palavras-chave para procurar mercados de previsão candidatos.
# O mapeamento final (quais perguntas batem com a definição de evento)
# é feito à mão em pipeline/mapeamento_mercados.json.
BUSCA_MERCADOS = {
    "ira-israel": ["Iran Israel", "Iran strike", "Israel strike Iran", "US strike Iran",
                   "Israel x Iran ceasefire", "US x Iran ceasefire"],
    "russia-otan": ["Russia NATO", "Russia attack NATO", "Article 5", "NATO x Russia military clash"],
    "china-taiwan": ["China Taiwan", "China invade Taiwan", "Taiwan blockade", "China x Taiwan military clash"],
}

USER_AGENT = "MitzpeHaOlam/0.2 (+https://github.com/andrealtavilla/mitzpe-haolam)"
