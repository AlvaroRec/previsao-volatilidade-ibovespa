"""Bloco 3 – Modelos e avaliação (áudio: Bloco 3.m4a, 1:27)."""
import math
from comum import *

DUR = 87.213
# fala: modelos 0–42 (HAR 0,8 · GARCH 12,5 · RF 26,4) | horizontes 42,1–49,2 | teste justo 49,4–fim
LEG = [
    (0.8, 12.3, "HAR: médias do último dia, da última semana e do último mês"),
    (12.5, 26.2, "GARCH: o choque de ontem e a variância de ontem"),
    (26.4, 41.9, "Random forest: 500 árvores de decisão"),
    (42.1, 49.2, "Dois horizontes: 1 dia e 22 dias"),
    (49.4, 63.0, "Janela expansiva: todos reestimados a cada 22 dias"),
    (63.4, 75.5, "Duas medidas de erro: erro quadrático e QLIKE"),
    (76.1, 87.2, "Diebold-Mariano: a diferença é significativa?"),
]
N_BLOCOS = 224          # reestimações em h = 1 (artigo, seção 2.4; previsoes_h1.csv)

CARTOES = [
    (0.8, "HAR", "Corsi (2009)", HARC,
     "Regressão simples: prevê com a volatilidade média do último dia, da última semana e do último mês.",
     ["dia", "semana", "mês"]),
    (12.5, "GARCH", "Bollerslev (1986)", GARC,
     "A variância de hoje depende do choque de ontem e da variância de ontem.",
     ["GARCH", "GARCH-t", "GJR-GARCH", "GJR-GARCH-t"]),
    (26.4, "Random forest", "Breiman (2001)", RFXC,
     "Combina 500 árvores de decisão. Duas versões: só com as informações do HAR, e com "
     "retorno, VIX, dólar e Selic.", None),
]


def chips(c, itens, x, y, cor, a, tam=22, gap=12, larg_max=440):
    cx, cy = x, y
    for it in itens:
        w = txt(c, it, 0, 0, tam, MONO, TXT, 0) + 32
        if cx + w > x + larg_max:
            cx, cy = x, cy + 50
        caixa(c, cx, cy, w, 40, 20, cor, 0.16 * a); c.fill()
        caixa(c, cx, cy, w, 40, 20, cor, 0.8 * a); c.set_line_width(1.5); c.stroke()
        txt(c, it, cx + w / 2, cy + 28, tam, MONO, TXT, a, "c")
        cx += w + gap


def quadro(t):
    s, c = superficie()
    cabecalho(c, t, "BLOCO 3 · MODELOS E AVALIAÇÃO",
              [(0, "Três famílias de modelos"), (42.1, "Dois horizontes de previsão"), (49.4, "Para o teste ser justo")])
    # ---------------- cartões dos modelos
    sai = 1 - ramp(t, 41.8, 0.6)
    ativo = 0 if t < 12.5 else (1 if t < 26.4 else 2)
    for i, (t0, nome, ref, cor, desc, itens) in enumerate(CARTOES):
        a = ramp(t, t0, 0.6) * sai
        if a <= 0:
            continue
        foco = 1.0 if (i == ativo or t > 40.5) else 0.45
        a *= foco
        x, y, w, h = 140 + i * 560, 250, 520, 560
        caixa(c, x, y, w, h, 14, (1, 1, 1), 0.04 * a); c.fill()
        caixa(c, x, y, w, h, 14, cor, 0.85 * a); c.set_line_width(2.5); c.stroke()
        txt(c, nome, x + 40, y + 90, 60, DISP, cor, a, peso=BOLD)
        txt(c, ref, x + 40, y + 132, 22, MONO, MUTED, a)
        linhas_txt(c, desc, x + 40, y + 200, 30, w - 80, SANS, TXT, a)
        if itens == ["dia", "semana", "mês"]:
            for k, it in enumerate(itens):
                ak = a * ramp(t, t0 + 2.5 + 1.2 * k, 0.5)
                chips(c, [it], x + 40 + k * 130, y + 440, cor, ak)
            txt(c, "→ previsão", x + 40, y + 525, 26, MONO, cor, a * ramp(t, t0 + 6.5, 0.5))
        elif itens:
            chips(c, itens, x + 40, y + 400, cor, a * ramp(t, t0 + 4.0, 0.6))
            an = a * ramp(t, t0 + 7.0, 0.6)
            txt(c, "GJR: mais peso às quedas", x + 40, y + 512, 21, MONO, MUTED, an)
            txt(c, "t: caudas mais grossas", x + 40, y + 540, 21, MONO, MUTED, an)
        else:  # 500 árvores = 500 pontos
            n = int(500 * ease((t - t0 - 1.0) / 2.5))
            c.set_source_rgba(*cor, 0.9 * a)
            for k in range(n):
                cx_, cy_ = x + 46 + (k % 50) * 8.6, y + 440 + (k // 50) * 9
                c.rectangle(cx_ - 2.2, cy_ - 2.2, 4.4, 4.4)
            c.fill()
            txt(c, f"{n} árvores", x + 40, y + 548, 22, MONO, MUTED, a * ramp(t, t0 + 1.0, 0.4))
    # ---------------- horizontes
    a = ramp(t, 42.3, 0.6) * (1 - ramp(t, 49.0, 0.6))
    if a > 0:
        for i, (rot, sub, t0) in enumerate([("1 dia", "o centro do trabalho", 42.3), ("22 dias", "≈ 1 mês útil", 44.5)]):
            ai = a * ramp(t, t0, 0.5)
            x = 410 + i * 600
            caixa(c, x, 380, 500, 260, 20, TXT, 0.9 * ai); c.set_line_width(3); c.stroke()
            txt(c, rot, x + 250, 525, 100, DISP, TXT, ai, "c", BOLD)
            txt(c, sub, x + 250, 590, 28, MONO, MUTED, ai, "c")
    # ---------------- teste justo
    a = ramp(t, 49.4, 0.6)
    if a > 0:
        ITENS = [(49.6, "1", "Janela expansiva"), (63.4, "2", "Duas medidas de erro"), (76.1, "3", "Teste de Diebold-Mariano")]
        ys = [270, 570, 790]
        for (t0, num, tit), y in zip(ITENS, ys):
            ai = a * ramp(t, t0, 0.6)
            txt(c, num, LAB_X, y, 44, MONO, TXT, ai, peso=BOLD)
            txt(c, tit, LAB_X + 60, y, 40, SANS, TXT, ai, peso=BOLD)
        # 1) linha do tempo da janela expansiva
        a1 = a * ramp(t, 50.2, 0.6)
        X0, X1, Y = 170, 1750, 380
        def xa(ano):
            return X0 + (ano - 2000) / (2026.8 - 2000) * (X1 - X0)
        prog = ease((t - 52.0) / 9.0)
        n = max(1, int(round(1 + prog * (N_BLOCOS - 1))))
        fim_treino = 2007.0 + (n - 1) * (2026.8 - 2007.0) / N_BLOCOS
        if a1 > 0:
            c.rectangle(X0, Y, X1 - X0, 34); c.set_source_rgba(*GRID, a1); c.fill()
            c.rectangle(X0, Y, xa(fim_treino) - X0, 34); c.set_source_rgba(*HARC, 0.55 * a1); c.fill()
            xb = xa(fim_treino)
            c.rectangle(xb, Y, xa(fim_treino + (2026.8 - 2007) / N_BLOCOS) - xb + 2, 34)
            c.set_source_rgba(*AMAR, a1); c.fill()
            for ano in range(2000, 2027, 5):
                txt(c, str(ano), xa(ano), Y + 70, 22, MONO, MUTED, a1, "c")
            txt(c, "estimação: só dados conhecidos até a data", X0, Y - 18, 24, MONO, HARC, a1)
            txt(c, "previsão dos próximos 22 dias", X1, Y - 18, 24, MONO, AMAR, a1, "r")
            txt(c, f"reestimação {n} de {N_BLOCOS}", X1, Y + 110, 28, MONO, TXT, a1, "r", BOLD)
        # 2) medidas de erro
        a2 = a * ramp(t, 64.0, 0.6)
        if a2 > 0:
            for i, (nome, desc) in enumerate([("Erro quadrático", "pesa muito os poucos dias extremos"),
                                             ("QLIKE", "mede o erro em proporção e pune mais quem prevê volatilidade baixa demais")]):
                ai = a2 * ramp(t, 64.0 + 4.5 * i, 0.6)
                x = LAB_X + 60 + i * 830
                txt(c, nome, x, 640, 32, MONO, TXT, ai, peso=BOLD)
                linhas_txt(c, desc, x, 685, 27, 740, SANS, MUTED, ai)
        # 3) Diebold-Mariano
        a3 = a * ramp(t, 77.0, 0.6)
        if a3 > 0:
            linhas_txt(c, "A diferença de erro entre dois modelos é estatisticamente significativa "
                          "ou pode ser obra do acaso?", LAB_X + 60, 850, 28, 1200, SANS, MUTED, a3)
            selo(c, t, 81.5, "p < 0,05", TXT, 1640, 870, a)
    legenda(c, t, LEG)
    return s
