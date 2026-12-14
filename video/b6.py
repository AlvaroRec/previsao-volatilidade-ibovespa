"""Bloco 6 – Diferença entre as medidas (áudio: Bloco 6.m4a, 1:20)."""
import math, random
from comum import *

DUR = 80.173
D = dados()
# fala: diferença 0–17,3 | explicação 1 17,3–37,2 | Figura 3 37,2–55 | explicação 2 55–67,4 | robustez 67,6–fim
LEG = [
    (1.0, 12.5, "A variância de Garman-Klass é cerca de 32% menor"),
    (12.8, 17.2, "O GARCH é estimado com o retorno², mas avaliado com Garman-Klass"),
    (17.4, 37.0, "Explicação 1: abertura defasada"),
    (37.3, 54.8, "Quanto mais tempo sem pregão, maior a diferença"),
    (55.0, 67.3, "Explicação 2: trajetória pouco detalhada. Os dados diários não separam as duas"),
    (67.7, 80.2, "Com o retorno² como alvo, a vantagem do HAR mantém a direção"),
]
RAZAO = 1.464        # média do retorno² ÷ média do GK (medidas.decomposicao, amostra toda)
GRUPOS = D["razao_grupos"]

# trajetória ilustrativa de dois pregões (não são dados)
random.seed(5)
def passeio(n, s):
    v, out = 0.0, []
    for _ in range(n):
        v += random.gauss(0, s); out.append(v)
    return out
P1 = passeio(120, 0.18)
P2 = passeio(120, 0.18)
SALTO = 2.6


def quadro(t):
    s, c = superficie()
    cabecalho(c, t, "BLOCO 6 · DIFERENÇA ENTRE AS MEDIDAS" + (" · FIGURA 3 DO ARTIGO" if 37.2 <= t < 55 else ""),
              [(0, "Garman-Klass × retorno ao quadrado"), (17.3, "Explicação 1: abertura defasada"),
               (37.2, "Quanto mais tempo sem pregão, maior a diferença"), (55.0, "Duas explicações compatíveis"),
               (67.6, "O resultado muda?")])
    # ---------------- 1) a diferença
    a = ramp(t, 0.8, 0.6) * (1 - ramp(t, 17.2, 0.6))
    if a > 0:
        X0, ESC = 560, 700
        for i, (rot, v, cor, t0) in enumerate([("retorno ao quadrado", RAZAO, GARC, 1.2), ("Garman-Klass", 1.0, RFXC, 2.2)]):
            ai = a * ramp(t, t0, 0.5)
            g = ease((t - t0) / 1.2)
            y = 330 + i * 130
            txt(c, rot, X0 - 30, y + 48, 32, SANS, TXT, ai, "r")
            caixa(c, X0, y, ESC * v / RAZAO * g, 72, 6, cor, ai); c.fill()
        ab = a * ramp(t, 4.0, 0.6)
        txt(c, "≈ 32% menor", X0 + ESC * 1 / RAZAO + 24, 330 + 130 + 50, 40, MONO, RFXC, ab, peso=BOLD)
        txt(c, f"razão das médias: {br(RAZAO, 2)}", X0, 690, 28, MONO, MUTED, ab)
        ag = a * ramp(t, 12.8, 0.6)
        if ag > 0:
            for i, (rot, sub, cor) in enumerate([("GARCH estimado com", "retorno ao quadrado", GARC),
                                                ("avaliado contra", "Garman-Klass", RFXC)]):
                x = 420 + i * 640
                caixa(c, x, 760, 520, 130, 12, cor, 0.85 * ag); c.set_line_width(2.5); c.stroke()
                txt(c, rot, x + 260, 812, 28, SANS, MUTED, ag, "c")
                txt(c, sub, x + 260, 860, 32, SANS, TXT, ag, "c", BOLD)
            txt(c, "→", 1000, 845, 48, SANS, TXT, ag, "c")
    # ---------------- 2) abertura defasada (ilustração)
    a = ramp(t, 17.3, 0.6) * (1 - ramp(t, 37.0, 0.6))
    if a > 0:
        txt(c, "dois pregões (ilustração)", LAB_X, 270, 22, MONO, MUTED, a)
        Y, E = 620, 42
        d1 = [(200 + i / 119 * 560, Y - p * E) for i, p in enumerate(P1)]
        polilinha(c, d1, ease((t - 17.6) / 2.5), TXT, a, 3)
        fecha = d1[-1][1]
        # noite
        an = a * ramp(t, 20.5, 0.5)
        c.rectangle(780, 330, 260, 520); c.set_source_rgba(1, 1, 1, 0.05 * an); c.fill()
        txt(c, "noite", 910, 380, 28, MONO, MUTED, an, "c")
        txt(c, "notícia", 910, 420, 28, MONO, AMAR, an * ramp(t, 22.0, 0.5), "c", BOLD)
        # dia 2: abre no fechamento anterior e corre no começo do pregão
        d2 = []
        for i, p in enumerate(P2):
            u = i / 119
            salto = SALTO * (1 - math.exp(-u / 0.05))
            d2.append((1060 + u * 560, fecha - (salto + p - P2[0]) * E))
        tracejado(c, d1[-1][0], fecha, 1060, fecha, MUTED, 0.8 * an, 2, (6, 6))
        polilinha(c, d2, ease((t - 23.0) / 2.5), TXT, a, 3)
        ao = a * ramp(t, 24.0, 0.5)
        c.new_path(); c.arc(1060, fecha, 10, 0, 2 * math.pi); c.set_source_rgba(*GARC, ao); c.fill()
        txt(c, "abertura no Yahoo", 1060, fecha + 50, 24, MONO, GARC, ao, "c")
        txt(c, "≈ fechamento anterior", 1060, fecha + 80, 24, MONO, GARC, ao, "c")
        am = a * ramp(t, 26.4, 0.5)
        xm, ym = d2[12]
        c.new_path(); c.arc(xm, ym, 44, 0, 2 * math.pi); c.set_source_rgba(*AMAR, am); c.set_line_width(3); c.stroke()
        txt(c, "movimento rápido no início do pregão", xm + 40, ym - 120, 26, SANS, AMAR, am)
        txt(c, "o estimador capta mal", xm + 40, ym - 86, 26, SANS, MUTED, am)
        ap = a * ramp(t, 31.0, 0.6)
        txt(c, "Se for isso, a diferença cresce com o tempo sem pregão.", 960, 900, 34, SANS, TXT, ap, "c", BOLD)
    # ---------------- 3) Figura 3: razão por tempo sem pregão
    a = ramp(t, 37.2, 0.6) * (1 - ramp(t, 54.9, 0.6))
    if a > 0:
        X0, ESC = 640, 420          # px por unidade de razão
        for i, (nome, dias, r) in enumerate(GRUPOS):
            t0 = 39.0 + 2.6 * i
            ai = a * ramp(t, t0, 0.5)
            g = ease((t - t0) / 1.3)
            y = 330 + i * 120
            txt(c, nome, X0 - 30, y + 46, 32, SANS, TXT, ai, "r")
            caixa(c, X0, y, ESC * r * g, 66, 6, HARC, ai); c.fill()
            txt(c, br(r * g, 2), X0 + ESC * r * g + 18, y + 48, 40, MONO, TXT, ai, peso=BOLD)
            txt(c, f"{br(dias, 0)} dias", X0 + ESC * r + 140, y + 46, 24, MONO, MUTED, ai)
        x1 = X0 + ESC
        ak = a * ramp(t, 38.0, 0.5)
        tracejado(c, x1, 300, x1, 820, TXT, ak, 2, (10, 8))
        txt(c, "premissa do Garman-Klass (razão = 1)", x1, 860, 24, MONO, MUTED, ak, "c")
        txt(c, "variância do retorno do pregão ÷ variância de Garman-Klass", X0, 280, 22, MONO, MUTED, ak)
    # ---------------- 4) duas explicações
    a = ramp(t, 55.0, 0.6) * (1 - ramp(t, 67.4, 0.6))
    if a > 0:
        for i, (tit, desc, t0) in enumerate([("1 · Abertura defasada", "A notícia da noite entra no começo do pregão.", 55.2),
                                            ("2 · Trajetória pouco detalhada", "A máxima e a mínima do índice vêm de uma "
                                             "trajetória com poucos pontos.", 56.5)]):
            ai = a * ramp(t, t0, 0.5)
            x = 160 + i * 820
            caixa(c, x, 300, 780, 330, 14, TXT, 0.6 * ai); c.set_line_width(2); c.stroke()
            txt(c, tit, x + 40, 380, 40, SANS, TXT, ai, peso=BOLD)
            linhas_txt(c, desc, x + 40, 450, 30, 700, SANS, MUTED, ai)
            txt(c, "✓ compatível com os dados", x + 40, 590, 28, MONO, OK, ai * ramp(t, t0 + 2.5, 0.5), peso=BOLD)
        txt(c, "Com dados diários, não dá para separar as duas.", 960, 780, 40, SANS, TXT, a * ramp(t, 63.6, 0.6), "c", BOLD)
    # ---------------- 5) robustez
    a = ramp(t, 67.6, 0.6)
    if a > 0:
        txt(c, "Refiz a comparação com o retorno ao quadrado como alvo:", 960, 400, 40, SANS, MUTED, a, "c")
        linhas_txt(c, "a vantagem do HAR sobre o GARCH e sobre o random forest manteve a mesma direção.",
                   960, 500, 56, 1500, DISP, TXT, a * ramp(t, 69.5, 0.6), "c", BOLD, 1.25)
        selo(c, t, 73.5, "MESMA DIREÇÃO", OK, 960, 790)
    legenda(c, t, LEG)
    return s
