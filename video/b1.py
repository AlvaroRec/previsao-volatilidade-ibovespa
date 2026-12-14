"""Bloco 1 – Abertura e pergunta (áudio: Bloco 1.m4a, 1:11)."""
import math
from datetime import date
from comum import *

DUR = 70.677
D = dados()
# fala (pelas pausas): título 0–16,3 | volatilidade 16,3–36,4 | pergunta 37,1–52,5 | hipóteses 52,9–fim
LEG = [
    (16.6, 25.0, "Cada ponto é o retorno de um dia, de 2000 a 2026"),
    (25.4, 30.3, "A medida de risco mais usada no mercado"),
    (30.5, 36.4, "Não dá para observar: precisa ser estimada e prevista"),
]

X0, X1, Y0, Y1 = 200, 1760, 300, 820
d0, d1 = date(2000, 1, 1), date(2026, 12, 31)


def xdata(s):
    d = date.fromisoformat(s)
    return X0 + (d - d0).days / (d1 - d0).days * (X1 - X0)


def yret(r):
    return (Y0 + Y1) / 2 - r * (Y1 - Y0) / 32


PONTOS = [(xdata(s), yret(r), abs(r)) for s, r in D["retornos"]]
GRUPOS = {}
for x, y, a in PONTOS:
    k = min(3, int(a / 1.5))
    GRUPOS.setdefault(k, []).append((x, y))
ALFA_G = {0: 0.35, 1: 0.6, 2: 0.85, 3: 1.0}


def quadro(t):
    s, c = superficie()
    # ---------------- título (0–16,3)
    a = ramp(t, 0.3, 1.0) * (1 - ramp(t, 15.4, 0.8))
    if a > 0:
        txt(c, "UFJF · INTRODUÇÃO À MODELAGEM ECONÔMICA E CIÊNCIA DE DADOS · 2026", 960, 330, 24, MONO, MUTED, a, "c")
        txt(c, "Previsão da volatilidade do Ibovespa", 960, 475, 80, DISP, TXT, a, "c", BOLD)
        txt(c, "modelos econométricos e machine learning fora da amostra", 960, 545, 40, SANS, MUTED, a, "c")
        c.set_source_rgba(*GRID, a); c.set_line_width(2)
        c.move_to(860, 615); c.line_to(1060, 615); c.stroke()
        a2 = a * ramp(t, 2.0, 0.8)
        txt(c, "Álvaro Henrique Melo Rodrigues", 960, 690, 38, SANS, TXT, a2, "c", BOLD)
        txt(c, "Prof. Paulo C. Coimbra", 960, 740, 26, MONO, MUTED, a2, "c")
    # ---------------- cabeçalho (a partir de 16,3)
    ah = ramp(t, 16.3, 0.7)
    if ah > 0:
        cabecalho(c, t, "BLOCO 1 · ABERTURA",
                  [(16.3, "Volatilidade: o quanto o preço oscila"), (37.1, "A pergunta"), (52.9, "Três hipóteses")], ah)
    # ---------------- retornos diários (16,3–37)
    vis = ramp(t, 16.5, 0.5) * (1 - 0.85 * ramp(t, 36.6, 0.8)) * (1 - ramp(t, 52.5, 0.8))
    if vis > 0:
        frente = X0 + (X1 - X0) * ease((t - 16.6) / 6.0)
        for k, pts in GRUPOS.items():
            c.set_source_rgba(*TXT, ALFA_G[k] * vis)
            for x, y in pts:
                if x <= frente:
                    c.rectangle(x - 1.6, y - 1.6, 3.2, 3.2)
            c.fill()
        ae = vis * ramp(t, 17.0, 0.8)
        for r in (-10, 0, 10):
            y = yret(r)
            c.set_source_rgba(*GRID, ae); c.set_line_width(1.2)
            c.move_to(X0, y); c.line_to(X1, y); c.stroke()
            txt(c, ("+" if r > 0 else "") + br(r, 0, pct=True), X0 - 16, y + 8, 22, MONO, MUTED, ae, "r")
        for ano in range(2000, 2027, 5):
            txt(c, str(ano), xdata(f"{ano}-01-01"), Y1 + 45, 22, MONO, MUTED, ae, "c")
        txt(c, "retorno diário do Ibovespa", X0, Y0 - 25, 22, MONO, MUTED, ae)
    # usos da volatilidade: três chips lado a lado, alinhados à direita, acima do gráfico
    USOS = ["preço de opções", "montagem de carteiras", "gestão de risco"]
    larg = [txt(c, r, 0, 0, 26, MONO, TXT, 0) + 56 for r in USOS]
    for i, (t0, rot) in enumerate(zip([25.4, 27.0, 28.6], USOS)):
        ac = ramp(t, t0, 0.5) * (1 - ramp(t, 36.4, 0.6))
        if ac > 0:
            xi = 1760 - sum(larg) - 20 * 2 + sum(larg[:i]) + 20 * i
            caixa(c, xi, 210, larg[i], 52, 26, HARC, 0.18 * ac); c.fill()
            caixa(c, xi, 210, larg[i], 52, 26, HARC, 0.9 * ac); c.set_line_width(2); c.stroke()
            txt(c, rot, xi + larg[i] / 2, 245, 26, MONO, TXT, ac, "c")
    # ---------------- pergunta (37,1–52,5)
    ap = ramp(t, 37.3, 0.8) * (1 - ramp(t, 52.3, 0.6))
    if ap > 0:
        linhas_txt(c, "Modelos de machine learning preveem a volatilidade do Ibovespa fora da amostra "
                      "melhor que o GARCH e o HAR?", 960, 420, 66, 1500, DISP, TXT, ap, "c", BOLD, 1.25)
        a3 = ap * ramp(t, 43.8, 0.6)
        txt(c, "fora da amostra = em dias que o modelo nunca viu", 960, 760, 30, MONO, MUTED, a3, "c")
    # ---------------- hipóteses (52,9–fim)
    HIP = [(54.6, "H1", "O HAR supera o GARCH", HARC),
           (58.4, "H2", "O machine learning com variáveis de mercado supera os dois, sobretudo em 22 dias", RFXC),
           (65.0, "H3", "O ganho do machine learning aparece nos períodos de estresse", GARC)]
    for i, (t0, rot, frase, cor) in enumerate(HIP):
        a = ramp(t, t0, 0.6)
        if a <= 0:
            continue
        x, y, w, h = 140 + i * 560, 330 + 30 * (1 - a), 520, 450
        caixa(c, x, y, w, h, 14, (1, 1, 1), 0.04 * a); c.fill()
        caixa(c, x, y, w, h, 14, cor, 0.85 * a); c.set_line_width(2.5); c.stroke()
        txt(c, rot, x + 40, y + 110, 84, DISP, cor, a, peso=BOLD)
        linhas_txt(c, frase, x + 40, y + 200, 36, w - 80, SANS, TXT, a)
    legenda(c, t, LEG)
    return s
