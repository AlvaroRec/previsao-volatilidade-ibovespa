"""Bloco 5 – Crises e estresse: H3 (áudio: Bloco 5.m4a, 1:37)."""
import math, random
from datetime import date
from comum import *

DUR = 96.855
D = dados()
# fala: definições 0–29,1 | Figura 4 (crises) 29,4–55,5 | Figura 5 (calma × estresse) 56,0–86,3 | motivo 86,7–fim
LEG = [
    (1.1, 8.9, "Cada ponto é um dia do teste"),
    (9.1, 14.7, "Estresse: os 20% de dias mais voláteis no mês anterior"),
    (15.0, 20.2, f"Corte de {br(D['corte_estresse'])}% ao ano: {br(D['dias_estresse'], 0)} dias de estresse"),
    (20.5, 29.1, "Definição secundária: os anos de crise"),
    (29.5, 46.0, "2008: a realizada chega a 91,8%; o random forest fica perto de 33%"),
    (46.3, 55.4, "2020: o GARCH chega a 90,1%; o random forest, a 44,9%"),
    (56.1, 65.9, "Erro em relação ao HAR: dias calmos e dias de estresse"),
    (66.1, 76.9, "Random forest: o erro relativo aumenta no estresse (sem significância)"),
    (77.1, 86.3, "GARCH: melhora no estresse, porque reage mais rápido"),
    (86.8, 92.7, "Uma árvore prevê a média de dias parecidos que já viu"),
]

# ---------------- 1) dias do teste
TX0, TX1, TY0, TY1 = 200, 1600, 270, 860
VMAX = 100
dt0, dt1 = date(2007, 1, 1), date(2026, 12, 31)


def tx(s):
    d = date.fromisoformat(s)
    return TX0 + (d - dt0).days / (dt1 - dt0).days * (TX1 - TX0)


def ty(v):
    return TY1 - min(v, VMAX) / VMAX * (TY1 - TY0)


corte = D["corte_estresse"]
# classificação exata do código (avaliacao.definicoes_estresse), não o corte arredondado
DIAS = [(tx(s), ty(v), e) for s, v, e in zip(D["datas_teste"], D["vol22_teste"], D["estresse_flag"])]
# posições nas duas pilhas (calma à esquerda, estresse à direita)
calma_i = [i for i, d in enumerate(DIAS) if not d[2]]
estr_i = [i for i, d in enumerate(DIAS) if d[2]]
PILHA = {}
for k, i in enumerate(calma_i):
    PILHA[i] = (300 + (k % 80) * 9.5, 380 + (k // 80) * 9.5)
for k, i in enumerate(estr_i):
    PILHA[i] = (1180 + (k % 40) * 9.5, 380 + (k // 40) * 9.5)

# ---------------- 2) crises (Figura 4)
CR = D["crises"]
PAIN = {"2008": (200, 900), "2020": (1060, 1760)}
CY0, CY1 = 330, 850
SERIES = [("realizada", TXT, 4.0), ("HAR", HARC, 2.5), ("GARCH", GARC, 2.5), ("RF", RFXC, 3.0)]


def cx(nome, i):
    x0, x1 = PAIN[nome]
    return x0 + i / (len(CR[nome]["datas"]) - 1) * (x1 - x0)


def cy(v):
    return CY1 - v / 100 * (CY1 - CY0)


PTS = {n: {k: [(cx(n, i), cy(v)) for i, v in enumerate(CR[n][k])] for k, _, _ in SERIES} for n in CR}
OUT08 = [i for i, s in enumerate(CR["2008"]["datas"]) if s.startswith("2008-10")]

# ---------------- 3) calma × estresse (Figura 5)
MODS = [("GARCH", "GARCH", GARC), ("GJR-GARCH-t", "GJR-GARCH-t", GARC),
        ("RF só HAR", "RF só HAR", RFHC), ("RF HAR + exógenas", "RF + exógenas", RFXC)]
FP = {"1": (520, 1120), "22": (1240, 1840)}
FMIN, FMAX = 0.75, 1.30
FROWS = [400, 510, 620, 730]


def fxp(h, v):
    x0, x1 = FP[h]
    return x0 + (v - FMIN) / (FMAX - FMIN) * (x1 - x0)


# ---------------- 4) folha da árvore (ilustração)
random.seed(11)
FOLHA = sorted(random.gauss(0, 1) for _ in range(36))


def circ(c, x, y, r):
    c.new_path(); c.arc(x, y, r, 0, 2 * math.pi)


def quadro(t):
    s, c = superficie()
    cabecalho(c, t, "BLOCO 5 · CRISES E ESTRESSE · H3" + (" · FIGURA 4" if 29.4 <= t < 56 else
                                                            " · FIGURA 5" if 56 <= t < 86.7 else ""),
              [(0, "Como defini estresse"), (29.4, "As duas maiores crises: previsões para 22 dias"),
               (56.0, "Erro relativo ao HAR: calma × estresse"), (86.7, "Por que o random forest não acompanha")])
    # ================= 1) definições
    a = ramp(t, 0.8, 0.6) * (1 - ramp(t, 29.0, 0.6))
    if a > 0:
        cor_on = ramp(t, 10.5, 0.8)
        junta = ramp(t, 14.8, 1.6) * (1 - ramp(t, 19.6, 1.4))
        frente = TX0 + (TX1 - TX0) * ease((t - 1.2) / 4.5)
        eixos = a * (1 - junta)
        # faixas dos anos de crise
        ay = a * ramp(t, 20.6, 0.6)
        for a0, a1 in ((2008, 2008), (2015, 2016), (2020, 2020)):
            x0, x1 = tx(f"{a0}-01-01"), tx(f"{a1}-12-31")
            c.rectangle(x0, TY0, x1 - x0, TY1 - TY0); c.set_source_rgba(*AMAR, 0.16 * ay); c.fill()
            txt(c, f"{a0}" + (f"–{a1}" if a1 != a0 else ""), (x0 + x1) / 2, TY0 - 14, 24, MONO, AMAR, ay, "c", BOLD)
        for v in (0, 25, 50, 75, 100):
            c.set_source_rgba(*GRID, eixos); c.set_line_width(1.2)
            c.move_to(TX0, ty(v)); c.line_to(TX1, ty(v)); c.stroke()
            txt(c, f"{v}%", TX0 - 16, ty(v) + 8, 22, MONO, MUTED, eixos, "r")
        for ano in range(2007, 2027, 3):
            txt(c, str(ano), tx(f"{ano}-01-01"), TY1 + 40, 22, MONO, MUTED, eixos, "c")
        txt(c, "volatilidade do último mês (% a.a.)", TX0, TY0 - 50, 22, MONO, MUTED, eixos * (1 - ay))
        # pontos
        for grupo, cor_g in ((False, MUTED), (True, GARC)):
            cor = tuple(lerp(TXT[k], cor_g[k], cor_on) for k in range(3))
            c.set_source_rgba(*cor, 0.85 * a)
            for i, (x, y, e) in enumerate(DIAS):
                if e != grupo or x > frente:
                    continue
                px, py = PILHA[i]
                xx, yy = lerp(x, px, junta), lerp(y, py, junta)
                c.rectangle(xx - 2.2, yy - 2.2, 4.4, 4.4)
            c.fill()
        # corte
        ac = a * ramp(t, 9.2, 0.6) * (1 - junta)
        tracejado(c, TX0, ty(corte), TX1, ty(corte), TXT, ac, 2.5, (12, 8))
        txt(c, "corte", TX1 + 14, ty(corte) - 10, 24, MONO, TXT, ac)
        txt(c, f"{br(corte)}% a.a.", TX1 + 14, ty(corte) + 20, 24, MONO, TXT, ac, peso=BOLD)
        # contadores das pilhas
        ap = a * junta
        nC, nE = len(calma_i), len(estr_i)
        txt(c, br(nC, 0), 300, 350, 64, MONO, TXT, ap, peso=BOLD)
        txt(c, "dias calmos", 300 + txt(c, br(nC, 0), 0, 0, 64, MONO, TXT, 0, peso=BOLD) + 20, 350, 30, SANS, MUTED, ap)
        txt(c, br(nE, 0), 1180, 350, 64, MONO, GARC, ap, peso=BOLD)
        txt(c, f"dias de estresse ({round(100 * nE / len(DIAS))}%)",
            1180 + txt(c, br(nE, 0), 0, 0, 64, MONO, GARC, 0, peso=BOLD) + 20, 350, 30, SANS, MUTED, ap)
    # ================= 2) crises
    a = ramp(t, 29.4, 0.6) * (1 - ramp(t, 55.6, 0.6))
    if a > 0:
        # legenda das linhas
        x = LAB_X
        for k, (nome, cor, lw) in enumerate(SERIES):
            rot = {"RF": "random forest com exógenas"}.get(nome, nome)
            c.new_path(); c.move_to(x, 245); c.line_to(x + 40, 245)
            c.set_source_rgba(*cor, a); c.set_line_width(lw); c.stroke()
            x += 52 + txt(c, rot, x + 52, 253, 24, MONO, TXT, a) + 50
        for nome, t0, tit in (("2008", 29.6, "Crise de 2008"), ("2020", 46.3, "Pandemia (2020)")):
            ap = a * ramp(t, t0 - 0.2, 0.5)
            x0, x1 = PAIN[nome]
            txt(c, tit, x0, CY0 - 22, 32, SANS, TXT, ap, peso=BOLD)
            for v in (0, 25, 50, 75, 100):
                c.set_source_rgba(*GRID, ap); c.set_line_width(1.2)
                c.move_to(x0, cy(v)); c.line_to(x1, cy(v)); c.stroke()
                if nome == "2008" or True:
                    txt(c, f"{v}%", x0 - 12, cy(v) + 8, 20, MONO, MUTED, ap, "r")
            ds = CR[nome]["datas"]
            for i, dd in enumerate(ds):
                if dd[8:10] <= "03" and (i == 0 or ds[i - 1][5:7] != dd[5:7]) and int(dd[5:7]) % 3 in (0, 1) and int(dd[5:7]) % 3 == (1 if nome == "2020" else 0):
                    m = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"][int(dd[5:7]) - 1]
                    txt(c, f"{m}/{dd[2:4]}", cx(nome, i), CY1 + 36, 20, MONO, MUTED, ap, "c")
            prog = ease((t - t0) / 5.5)
            for k, cor, lw in SERIES:
                polilinha(c, PTS[nome][k], prog, cor, ap, lw)
        # anotações 2008
        a8 = a * ramp(t, 36.5, 0.6)
        if a8 > 0:
            r = CR["2008"]["realizada"]
            im = max(range(len(r)), key=lambda i: r[i])
            x, y = PTS["2008"]["realizada"][im]
            circ(c, x, y, 12); c.set_source_rgba(*TXT, a8); c.set_line_width(3); c.stroke()
            txt(c, f"{br(max(r))}%", x + 20, y + 10, 34, MONO, TXT, a8, peso=BOLD)
            xs = [PTS["2008"]["RF"][i][0] for i in OUT08]
            ys = [PTS["2008"]["RF"][i][1] for i in OUT08]
            c.rectangle(min(xs), min(ys) - 14, max(xs) - min(xs), max(ys) - min(ys) + 28)
            c.set_source_rgba(*RFXC, 0.9 * a8 * ramp(t, 39.0, 0.5)); c.set_line_width(2.5); c.stroke()
            txt(c, "≈ 33% em out/2008", min(xs), cy(10), 28, MONO, RFXC, a8 * ramp(t, 39.0, 0.5), peso=BOLD)
        # anotações 2020
        a2 = a * ramp(t, 50.5, 0.6)
        if a2 > 0:
            for k, cor, dy, dx in (("realizada", TXT, -16, 16), ("GARCH", GARC, 34, 16), ("RF", RFXC, -14, 16)):
                v = CR["2020"][k]
                im = max(range(len(v)), key=lambda i: v[i])
                x, y = PTS["2020"][k][im]
                circ(c, x, y, 9); c.set_source_rgba(*cor, a2); c.fill()
                txt(c, f"{br(max(v))}%", x + dx, y + dy, 28, MONO, cor, a2, peso=BOLD)
    # ================= 3) calma × estresse
    a = ramp(t, 56.0, 0.6) * (1 - ramp(t, 86.4, 0.6))
    if a > 0:
        foco_rf = janela(t, 66.1, 77.0, 0.5)
        foco_g = janela(t, 77.1, 86.4, 0.5)
        # legenda
        circ(c, 1280, 236, 10); c.set_source_rgba(*TXT, a); c.set_line_width(2.5); c.stroke()
        txt(c, "dias calmos", 1300, 244, 24, MONO, TXT, a)
        circ(c, 1520, 236, 11); c.set_source_rgba(*TXT, a); c.fill()
        txt(c, "dias de estresse", 1540, 244, 24, MONO, TXT, a)
        for h, tit in (("1", "1 dia"), ("22", "22 dias")):
            x0, x1 = FP[h]
            txt(c, tit, x0, 320, 32, SANS, TXT, a, peso=BOLD)
            for v in (0.8, 0.9, 1.0, 1.1, 1.2, 1.3):
                xv = fxp(h, v)
                c.set_source_rgba(*(TXT if v == 1.0 else GRID), a * (1 if v == 1.0 else 1)); c.set_line_width(2 if v == 1.0 else 1.2)
                c.new_path(); c.move_to(xv, 350); c.line_to(xv, 780); c.stroke()
                txt(c, br(v, 1), xv, 815, 20, MONO, MUTED, a, "c")
            txt(c, "= HAR", fxp(h, 1.0), 345 - 10, 20, MONO, TXT, a, "c")
            for k, (m, rot, cor) in enumerate(MODS):
                e = D["estresse"][h][m]
                y = FROWS[k]
                eh_rf = m.startswith("RF")
                dim = 1 - 0.7 * (foco_rf if not eh_rf else 0) - 0.7 * (foco_g if eh_rf else 0)
                ak = a * dim * ramp(t, 56.6 + 0.4 * k, 0.5)
                xc = fxp(h, e["calma"])
                mov = ease((t - 60.5 - 0.5 * k) / 1.6)
                xe = lerp(xc, fxp(h, e["estresse"]), mov)
                c.new_path(); c.move_to(xc, y); c.line_to(xe, y)
                c.set_source_rgba(*cor, 0.45 * ak); c.set_line_width(6); c.set_line_cap(1); c.stroke()
                if mov > 0.02:
                    circ(c, xe, y, 13); c.set_source_rgba(*cor, ak); c.fill()
                circ(c, xc, y, 11); c.set_source_rgba(*BG, ak); c.fill()
                circ(c, xc, y, 11); c.set_source_rgba(*cor, ak); c.set_line_width(3); c.stroke()
                if h == "1":
                    txt(c, rot, LAB_X, y + 9, 26, MONO, TXT, ak)
                txt(c, f"p = {br(e['p'], 2)}", x1, y + 34, 18, MONO, MUTED, ak * ramp(t, 63.0, 0.5), "r")
    # ================= 4) a folha da árvore (ilustração)
    a = ramp(t, 86.8, 0.6)
    if a > 0:
        txt(c, "uma folha da árvore (ilustração)", LAB_X, 270, 22, MONO, MUTED, a)
        X0, X1, Y = 300, 1620, 520
        c.set_source_rgba(*GRID, a); c.set_line_width(1.5)
        c.new_path(); c.move_to(X0, Y + 60); c.line_to(X1, Y + 60); c.stroke()
        txt(c, "volatilidade baixa", X0, Y + 100, 22, MONO, MUTED, a)
        txt(c, "volatilidade alta", X1, Y + 100, 22, MONO, MUTED, a, "r")
        xs = [lerp(380, 1050, (v + 2.5) / 5) for v in FOLHA]
        for i, x in enumerate(xs):
            ai = a * ramp(t, 87.0 + 0.05 * i, 0.3)
            circ(c, x, Y + (i % 4) * 22 - 33, 9); c.set_source_rgba(*TXT, 0.8 * ai); c.fill()
        txt(c, "25 a 50 dias parecidos já vistos", 715, Y - 70, 26, SANS, TXT, a * ramp(t, 87.5, 0.5), "c")
        am = a * ramp(t, 88.8, 0.5)
        xm = sum(xs) / len(xs)
        c.new_path(); c.move_to(xm, Y - 50); c.line_to(xm, Y + 60)
        c.set_source_rgba(*RFXC, am); c.set_line_width(4); c.stroke()
        txt(c, "previsão = média da folha", xm, Y + 145, 28, MONO, RFXC, am, "c", BOLD)
        ae = a * ramp(t, 89.8, 0.5)
        circ(c, 1520, Y, 16); c.set_source_rgba(*GARC, ae); c.fill()
        txt(c, "dia extremo", 1520, Y - 34, 26, MONO, GARC, ae, "c", BOLD)
        txt(c, "fica diluído na média", 1520, Y + 145, 24, MONO, MUTED, ae, "c")
        selo(c, t, 92.9, "H3 NÃO APOIADA", NAO, 960, 840)
    legenda(c, t, LEG)
    return s
