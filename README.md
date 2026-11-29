# Mitzpe HaOlam · Monitor de Risco de Guerra

**Mitzpe HaOlam** (מצפה העולם, "Observatório do Mundo") é um portal em português que estima a probabilidade de troca de ataques militares diretos em 3 frentes:

1. Irã x Israel/EUA
2. Rússia x OTAN
3. China x Taiwan

Cada frente mostra a chance em 24 horas, 7 dias e 30 dias.

> **Estado atual: protótipo com dados fictícios (Fase 1).** Nenhum número do site é uma estimativa real ainda.

## Estrutura

```
site/            site estático publicado no GitHub Pages
  index.html
  data/          latest.json e history.json (gerados pelo pipeline, Fase 2+)
pipeline/        coleta de dados e modelo em Python (Fase 2+)
tests/           testes do pipeline (pytest)
.github/workflows/  automação (GitHub Actions)
```

## Aviso

Modelo estatístico experimental. Não é profecia, análise de inteligência nem conselho de segurança.

## Créditos

Mapa gerado a partir do [Natural Earth](https://www.naturalearthdata.com/) (domínio público), via o pacote world-atlas. Bandeiras desenhadas em SVG a partir das bandeiras oficiais (domínio público).
