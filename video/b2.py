"""Bloco 2 – Dados e medida de volatilidade (áudio: Bloco 2.m4a, 1:27)."""
import math, random
from datetime import date
from comum import *

DUR = 87.277
D = dados()
# fala: dados 0–24,6 | medida 25,0–55,5 | Figura 1 55,8–fim
LEG = [
    (0.8, 8.3, "Só dados públicos e diários"),
    (8.6, 24.6, "Fontes: Yahoo Finance, Banco Central e FRED"),
    (25.0, 40.8, "Retorno ao quadrado: simples, mas com muito ruído"),
    (40.9, 47.6, "Dados minuto a minuto não são públicos para todo o período"),
    (47.8, 55.5, "Garman-Klass: abertura, máxima, mínima e fechamento"),
    (55.9, 62.4, "Volatilidade dos últimos 22 dias, de 2000 a 2026"),
    (62.6, 69.8, "Picos em 2008 e 2020, acima de 90% ao ano"),
    (70.0, 75.5, "2000–2006: só a primeira estimação · teste: 2007 a 2026"),
    (76.1, 87.3, "Faixas amarelas e linha tracejada: estresse (bloco 5)"),
]

# ---------------- trajetória ilustrativa de um pregão (não são dados)
random.seed(3)
N = 240
caminho, v = [], 0.0
for i in range(N):
    v += random.gauss(0, 0.22)
    caminho.append(v)
s_ = [i / (N - 1) for i in range(N)]
forma = [2.3 * math.sin(2 * math.pi * 0.9 * u) - 1.2 * math.sin(2 * math.pi * 2.1 * u) for u in s_]
caminho = [f + c - (caminho[-1] + forma[-1] - 0.15) * u for f, c, u in zip(forma, caminho, s_)]
caminho = [p - caminho[0] for p in caminho]
PX0, PX1, PYM, PESC = 260, 860, 590, 62
PATH = [(PX0 + u * (PX1 - PX0), PYM - p * PESC) for u, p in zip(s_, caminho)]
iH = min(range(N), key=lambda i: PATH[i][1])
iL = max(range(N), key=lambda i: PATH[i][1])

# ---------------- Figura 1
FX0, FX1, FY0, FY1 = 200, 1600, 270, 860
d0, d1 = date(2000, 1, 1), date(2026, 12, 31)
VMAX = 100


def fx(s):
    d = s if isinstance(s, date) else date.fromisoformat(s)
    return FX0 + (d - d0).days / (d1 - d0).days * (FX1 - FX0)


def fy(v):
    return FY1 - v / VMAX * (FY1 - FY0)


SERIE = [(fx(s), fy(v)) for s, v in D["vol22"]]
I08 = max((i for i, (s, v) in enumerate(D["vol22"]) if s.startswith("2008")), key=lambda i: D["vol22"][i][1])
I20 = max((i for i, (s, v) in enumerate(D["vol22"]) if s.startswith("2020")), key=lambda i: D["vol22"][i][1])
XT = fx(D["inicio_teste"])


def quadro(t):
    s, c = superficie()
    cabecalho(c, t, "BLOCO 2 · DADOS E MEDIDA" + ("" if t < 55.8 else " · FIGURA 1 DO ARTIGO"),
              [(0, "Dados públicos e diários"), (25.0, "Como medir a volatilidade de um dia?"),
               (55.8, "Volatilidade do Ibovespa, 2000 a 2026")])
    # ---------------- 1) dados
    a = ramp(t, 0.6, 0.6) * (1 - ramp(t, 24.4, 0.6))
    if a > 0:
        n = int(round(D["n_pregoes"] * ease((t - 0.6) / 3.5)))
        txt(c, br(n, 0), 960, 400, 160, MONO, TXT, a, "c", BOLD)
        txt(c, "pregões · 03/01/2000 a 23/10/2026", 960, 460, 30, MONO, MUTED, a, "c")
        FONTES = [(8.6, "Ibovespa", "abertura, máxima, mínima e fechamento", "Yahoo Finance"),
                  (17.7, "Dólar e Selic", "PTAX de venda e meta Selic", "Banco Central"),
                  (20.3, "VIX", "o medo no mercado americano", "FRED")]
        for i, (t0, nome, desc, fonte) in enumerate(FONTES):
            af = a * ramp(t, t0, 0.5)
            y = 600 + i * 85
            c.set_source_rgba(*GRID, af); c.set_line_width(1.5)
            c.move_to(360, y + 28); c.line_to(1560, y + 28); c.stroke()
            txt(c, nome, 360, y, 34, SANS, TXT, af, peso=BOLD)
            txt(c, desc, 640, y, 28, SANS, MUTED, af)
            txt(c, fonte, 1560, y, 28, MONO, HARC, af, "r")
    # ---------------- 2) medida
    a = ramp(t, 25.0, 0.6) * (1 - ramp(t, 55.3, 0.6))
    if a > 0:
        txt(c, "um pregão (ilustração)", PX0, 300, 22, MONO, MUTED, a)
        # fechamento anterior = abertura (linha de referência)
        tracejado(c, PX0 - 30, PYM, PX1 + 30, PYM, MUTED, 0.6 * a, 1.5, (6, 6))
        polilinha(c, PATH, ease((t - 25.3) / 5.0), TXT, a, 3)
        fim = ramp(t, 30.0, 0.5) * a
        # retorno ao quadrado: só o fechamento
        ar = fim * (1 - ramp(t, 47.4, 0.5))
        xC, yC = PATH[-1]
        c.new_path(); c.arc(xC, yC, 9, 0, 2 * math.pi); c.set_source_rgba(*GARC, ar); c.fill()
        txt(c, "fechamento", xC + 18, yC - 14, 24, MONO, GARC, ar)
        txt(c, "retorno do dia ≈ 0", xC + 18, yC + 22, 24, MONO, GARC, ar * ramp(t, 31.5, 0.5))
        # Garman-Klass: os quatro preços
        ag = a * ramp(t, 47.8, 0.6)
        for (x, y), rot, dx, dy, anc in [(PATH[0], "abertura", -18, 8, "r"), (PATH[iH], "máxima", 0, -22, "c"),
                                         (PATH[iL], "mínima", 0, 42, "c"), (PATH[-1], "fechamento", 18, 8, "l")]:
            c.new_path(); c.arc(x, y, 10, 0, 2 * math.pi); c.set_source_rgba(*RFXC, ag); c.fill()
            txt(c, rot, x + dx, y + dy, 24, MONO, RFXC, ag, anc)
        # painel de texto
        ITENS = [(28.4, "Retorno ao quadrado", "Usa só o fechamento. Num dia como este, que oscila muito e "
                                                   "fecha perto de onde abriu, ele marca quase zero.", GARC),
                 (40.9, "Dados minuto a minuto", "Seriam o ideal, mas não são públicos para todo o período.", MUTED),
                 (47.8, "Garman e Klass", "Usa abertura, máxima, mínima e fechamento. É o que todos os "
                                          "modelos tentam prever.", RFXC)]
        for i, (t0, tit, desc, cor) in enumerate(ITENS):
            ai = a * ramp(t, t0, 0.6)
            y = 330 + i * 190
            c.rectangle(1080, y - 36, 6, 150); c.set_source_rgba(*cor, ai); c.fill()
            txt(c, tit, 1110, y, 36, SANS, TXT, ai, peso=BOLD)
            linhas_txt(c, desc, 1110, y + 48, 27, 680, SANS, MUTED, ai)
    # ---------------- 3) Figura 1
    a = ramp(t, 55.8, 0.6)
    if a > 0:
        # faixa cinza 2000–2006 e faixas amarelas
        ag = a * ramp(t, 69.9, 0.6)
        c.rectangle(FX0, FY0, XT - FX0, FY1 - FY0); c.set_source_rgba(1, 1, 1, 0.06 * ag); c.fill()
        txt(c, "só estimação", (FX0 + XT) / 2, FY0 + 34, 22, MONO, MUTED, ag, "c")
        txt(c, "teste: 2007 a 2026", (XT + FX1) / 2, FY0 + 34, 22, MONO, MUTED, ag, "c")
        ay = a * ramp(t, 76.1, 0.6)
        for ano0, ano1 in ((2008, 2008), (2015, 2016), (2020, 2020)):
            x0, x1 = fx(date(ano0, 1, 1)), fx(date(ano1, 12, 31))
            c.rectangle(x0, FY0, x1 - x0, FY1 - FY0); c.set_source_rgba(*AMAR, 0.16 * ay); c.fill()
        # grade
        for v in (0, 25, 50, 75, 100):
            y = fy(v)
            c.set_source_rgba(*GRID, a); c.set_line_width(1.2)
            c.move_to(FX0, y); c.line_to(FX1, y); c.stroke()
            txt(c, f"{v}%", FX0 - 16, y + 8, 22, MONO, MUTED, a, "r")
        for ano in range(2000, 2027, 5):
            txt(c, str(ano), fx(date(ano, 1, 1)), FY1 + 40, 22, MONO, MUTED, a, "c")
        txt(c, "% ao ano", FX0, FY0 - 22, 22, MONO, MUTED, a)
        polilinha(c, SERIE, ease((t - 56.0) / 6.0), TXT, a, 2.2)
        # média
        am = a * ramp(t, 66.4, 0.6)
        tracejado(c, FX0, fy(D["media_vol"]), FX1, fy(D["media_vol"]), HARC, am, 2, (8, 8))
        txt(c, "média", FX1 + 14, fy(D["media_vol"]) + 18, 22, MONO, HARC, am)
        txt(c, f"{br(D['media_vol'])}% a.a.", FX1 + 14, fy(D["media_vol"]) + 44, 22, MONO, HARC, am)
        # picos
        for i, (idx, t0) in enumerate([(I08, 62.8), (I20, 64.6)]):
            ap = a * ramp(t, t0, 0.5)
            x, y = SERIE[idx]
            v = D["vol22"][idx][1]
            c.new_path(); c.arc(x, y, 14, 0, 2 * math.pi); c.set_source_rgba(*GARC, ap); c.set_line_width(3); c.stroke()
            k = ease((t - t0) / 1.2)
            txt(c, f"{br(v * k)}%", x + 22, y + 10, 34, MONO, GARC, ap, peso=BOLD)
            txt(c, D["vol22"][idx][0][:4], x + 22, y + 44, 22, MONO, MUTED, ap)
        # corte de estresse
        ac = a * ramp(t, 78.0, 0.6)
        tracejado(c, XT, fy(D["corte_estresse"]), FX1, fy(D["corte_estresse"]), TXT, ac, 2, (12, 8))
        txt(c, "corte de estresse", FX1 + 14, fy(D["corte_estresse"]) - 36, 22, MONO, TXT, ac)
        txt(c, f"{br(D['corte_estresse'])}% a.a.", FX1 + 14, fy(D["corte_estresse"]) - 10, 22, MONO, TXT, ac)
    legenda(c, t, LEG)
    return s
