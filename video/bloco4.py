"""Bloco 4 do vídeo: resultados de H1 e H2 (Figura 2 do artigo), animados.

Os valores vêm de numeros_bloco4.json, gerado por numeros_bloco4.py a partir de
data/resultados/previsoes_h*.csv com as funções de src/avaliacao.py.
O vídeo final usa montar.py (que importa quadro() daqui); a opção "cena" abaixo
foi usada só no teste do bloco.
Os tempos seguem as pausas da narração (Vídeo/Áudio/Bloco 4 v2.m4a, 1:41).

Uso:
  python bloco4.py quadros 4 50 88 100      -> PNGs desses instantes (segundos)
  python bloco4.py cena A                   -> cena_A.mp4 (sem som)
"""
import json, math, random, subprocess, sys, os
from pathlib import Path
import cairocffi as cairo

W, H, FPS = 1920, 1080, 30
BASE_P = [1.0, 1.0]
DUR = 101.037
AQUI = Path(__file__).parent
N = json.load(open(AQUI / "numeros_bloco4.json"))

# ---------------------------------------------------------------- estilo
BG = (0.043, 0.051, 0.063)
TXT = (0.925, 0.914, 0.886)
MUTED = (0.54, 0.56, 0.60)
GRID = (0.16, 0.17, 0.19)
HARC = (0.29, 0.56, 0.89)
COR = {"GARCH": (0.94, 0.48, 0.24), "RF só HAR": (0.75, 0.37, 0.69), "RF HAR + exógenas": (0.18, 0.75, 0.54)}
OK, NAO = (0.18, 0.75, 0.54), (0.90, 0.33, 0.33)
MONO, SANS, DISP = "DejaVu Sans Mono", "Inter", "Inter Display"

LINHAS = [("GARCH", "GARCH"), ("GARCH-t", "GARCH-t"), ("GJR-GARCH", "GJR-GARCH"),
          ("GJR-GARCH-t", "GJR-GARCH-t"), ("RF só HAR", "RF só HAR"), ("RF HAR + exógenas", "RF + exógenas")]


def fam(m):
    return "GARCH" if "GARCH" in m else m


def val(h, perda, m):
    d = N[str(h)][perda][m]
    return d["pct"], (d["p"] is not None and d["p"] < 0.05)


def br(v, casas=1, sinal=True):
    s = f"{abs(v):.{casas}f}".replace(".", ",")
    if not sinal:
        return s
    return ("+" if v >= 0 else "−") + s


# ---------------------------------------------------------------- tempo
def clip(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def ease(x):
    x = clip(x)
    return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def ramp(t, t0, d=0.6):
    return ease((t - t0) / d)


def janela(t, t0, t1, d=0.5):
    """1 dentro de [t0, t1], com entrada e saída suaves."""
    return min(ramp(t, t0, d), 1 - ramp(t, t1 - d, d))


def lerp(a, b, x):
    return a + (b - a) * x


# ---------------------------------------------------------------- texto
def txt(c, s, x, y, tam, fonte=SANS, cor=TXT, alfa=1.0, ancora="l", peso=cairo.FONT_WEIGHT_NORMAL):
    c.select_font_face(fonte, cairo.FONT_SLANT_NORMAL, peso)
    c.set_font_size(tam)
    w = c.text_extents(s)[4]
    if alfa <= 0.001:
        return w
    dx = {"l": 0, "c": -w / 2, "r": -w}[ancora]
    c.move_to(x + dx, y)
    c.set_source_rgba(*cor, alfa)
    c.show_text(s)
    return w


def caixa(c, x, y, w, h, r, cor, alfa):
    c.new_sub_path()
    c.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    c.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    c.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    c.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    c.close_path()
    c.set_source_rgba(*cor, alfa)


# ---------------------------------------------------------------- roteiro de tempo
# Trechos da fala (pelas pausas): abertura 0–17,3 | 1 dia 17,3–57,3 |
# 22 dias 57,3–69,2 | random forest 69,2–95 | erro quadrático 95–fim
# Trechos da fala (pelas pausas da gravação v2): abertura 0–16,9 | 1 dia 16,9–50,0 |
# 22 dias 50,0–64,1 | random forest 64,1–88,5 | erro quadrático 88,5–fim
LEG = [
    (0.8, 9.0, "Cada ponto é um dia do teste"),
    (9.0, 16.9, "À direita do zero, o modelo erra mais que o HAR; à esquerda, erra menos"),
    (16.9, 30.8, "1 dia: as quatro versões do GARCH erram de 5,5% a 7,3% mais que o HAR"),
    (30.8, 40.8, "Regra fixada antes: o HAR tem de vencer todas, com diferença significativa"),
    (40.8, 50.0, "H1 apoiada em 1 dia"),
    (50.0, 64.1, "22 dias: o GARCH erra menos, mas nenhuma diferença é significativa"),
    (64.1, 77.2, "Random forest: erro menor que o do HAR em nenhum caso"),
    (77.2, 88.5, "22 dias, onde a H2 esperava o maior ganho: 8,6% pior. H2 não apoiada"),
    (88.5, DUR, "Erro quadrático: nenhuma diferença significativa (menor p = 0,086)"),
]
# início do crescimento de cada barra: (painel, linha) -> t
CRESCE = {}
for i in range(4):
    CRESCE[(0, i)] = 18.0 + 2.2 * i
    CRESCE[(1, i)] = 51.0 + 1.2 * i
for j in range(2):
    CRESCE[(0, 4 + j)] = 65.0 + 1.6 * j
    CRESCE[(1, 4 + j)] = 71.0 + 1.6 * j
T_MSE = 89.1          # QLIKE -> erro quadrático
FOCOS = [  # destaque com contador grande
    dict(t0=41.0, t1=49.9, painel=0, linha=3, rotulo="GJR-GARCH-t · 1 dia · QLIKE",
         p="p = 0,008", selo="H1 APOIADA EM 1 DIA", cor=OK, h=1, m="GJR-GARCH-t"),
    dict(t0=78.6, t1=88.4, painel=1, linha=5, rotulo="RF + exógenas · 22 dias · QLIKE",
         p="p = 0,027", selo="H2 NÃO APOIADA", cor=NAO, h=22, m="RF HAR + exógenas"),
]

# ---------------------------------------------------------------- geometria
LAB_X = 110
PAINEIS = [(470, 1100), (1240, 1850)]
Y0, DY = 330, 92
ROWS_Y = [Y0 + DY * i for i in range(6)]
BAR_H = 46

random.seed(7)
ND = 4907
COLS = 113
PONTOS = []
for k in range(ND):
    gx, gy = k % COLS, k // COLS
    x = 960 + (gx - (COLS - 1) / 2) * 13.5
    y = 655 + (gy - 43 / 2) * 13
    painel = 0 if gx < COLS / 2 else 1
    alvo_y = random.uniform(ROWS_Y[0] - 40, ROWS_Y[-1] + 40)
    PONTOS.append((x, y, painel, alvo_y, random.random()))


def dominio(t):
    x = ramp(t, T_MSE, 2.0)
    return lerp(-10, -10, x), lerp(10, 30, x)


def xpos(painel, v, t):
    a, b = PAINEIS[painel]
    lo, hi = dominio(t)
    return a + (v - lo) / (hi - lo) * (b - a)


def valor_barra(painel, i, t):
    """(valor atual em %, significativo?, crescimento 0..1)"""
    h = 1 if painel == 0 else 22
    m = LINHAS[i][0]
    q, sq = val(h, "QLIKE", m)
    e, se = val(h, "MSE na variância", m)
    g = ramp(t, CRESCE[(painel, i)], 1.4)
    x = ramp(t, T_MSE, 2.0)
    v = lerp(q, e, x) * g
    sig = sq if x < 0.5 else se
    return v, sig, g


# ---------------------------------------------------------------- desenho
def quadro(t):
    s = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
    c = cairo.Context(s)
    c.set_source_rgb(*BG)
    c.paint()
    fim = 1 - ramp(t, DUR - 0.7, 0.7)          # escurece no último 0,7 s

    # foco: quanto o fundo é apagado
    foco = max(janela(t, f["t0"], f["t1"], 0.6) for f in FOCOS)
    base = (1 - 0.82 * foco) * fim
    BASE_P[:] = [fim, fim]
    for f in FOCOS:
        a = janela(t, f["t0"], f["t1"], 0.6)
        BASE_P[f["painel"]] *= 1 - 0.65 * a          # painel da barra: apagado em parte
        BASE_P[1 - f["painel"]] *= 1 - 0.93 * a      # painel do contador: quase sumido

    # título
    a = ramp(t, 0.1, 0.8) * fim
    txt(c, "BLOCO 4 · RESULTADOS · FIGURA 2 DO ARTIGO", LAB_X, 92, 22, MONO, MUTED, a)
    txt(c, "H1 e H2: quem erra menos que o HAR?", LAB_X, 150, 52, DISP, TXT, a, peso=cairo.FONT_WEIGHT_BOLD)

    # legenda de significância
    a = ramp(t, 12.0) * base
    if a > 0:
        x0 = 1850
        w2 = txt(c, "clara: não significativa", x0, 140, 22, MONO, MUTED, 0, "r")
        txt(c, "clara: não significativa", x0, 140, 22, MONO, MUTED, a, "r")
        caixa(c, x0 - w2 - 40, 122, 26, 22, 3, MUTED, 0.35 * a); c.fill()
        w1 = txt(c, "cheia e *: p < 0,05", x0 - w2 - 80, 140, 22, MONO, MUTED, a, "r")
        caixa(c, x0 - w2 - 80 - w1 - 40, 122, 26, 22, 3, TXT, a); c.fill()

    desenha_pontos(c, t, fim)
    desenha_paineis(c, t, base)
    for f in FOCOS:
        desenha_foco(c, t, f, fim)
    desenha_legenda(c, t, fim)
    return s


def desenha_pontos(c, t, fim):
    if t > 9.5:
        return
    aparece = ramp(t, 0.6, 3.2)            # vão surgindo
    junta = ramp(t, 6.0, 2.4)              # vão para as linhas do zero
    some = 1 - ramp(t, 8.4, 1.0)
    c.set_source_rgba(*TXT, 0.75 * some * fim)
    for (x, y, p, ay, r) in PONTOS:
        if r > aparece:
            continue
        xx = lerp(x, xpos(p, 0, t), junta)
        yy = lerp(y, ay, junta)
        c.new_sub_path()
        c.arc(xx, yy, 3.2, 0, 2 * math.pi)
    c.fill()
    # contador
    a = ramp(t, 0.6, 0.6) * (1 - ramp(t, 5.6, 0.8)) * fim
    n = int(round(ND * ease(clip((t - 0.6) / 3.2))))
    txt(c, f"{n:,}".replace(",", "."), 960, 228, 96, MONO, TXT, a, "c", cairo.FONT_WEIGHT_BOLD)
    txt(c, "dias de teste · 2007 a 2026", 960, 275, 26, MONO, MUTED, a, "c")


def desenha_paineis(c, t, base):
    a_eixo = ramp(t, 7.5, 1.2) * base
    if a_eixo <= 0:
        return
    x_mse = ramp(t, T_MSE, 2.0)
    medida = "QLIKE" if x_mse < 0.5 else "erro quadrático"
    # rótulos das linhas
    for i, (m, rot) in enumerate(LINHAS):
        aparece = ramp(t, 9.5 + 0.15 * i, 0.6) * base
        txt(c, rot, LAB_X, ROWS_Y[i] + 8, 28, MONO, TXT, aparece)
    for p, (xa, xb) in enumerate(PAINEIS):
        base = BASE_P[p] * (1 - 0.0)
        a_eixo = ramp(t, 7.5, 1.2) * base
        # título do painel (troca de medida com fade)
        tit = ("1 dia" if p == 0 else "22 dias")
        if x_mse < 1:
            txt(c, tit, xa, 232, 34, SANS, TXT, a_eixo * (1 - x_mse) if x_mse > 0 else a_eixo, peso=cairo.FONT_WEIGHT_BOLD)
        ww = txt(c, tit, xa, 232, 34, SANS, TXT, 0, peso=cairo.FONT_WEIGHT_BOLD)
        if x_mse > 0:
            txt(c, tit, xa, 232, 34, SANS, TXT, a_eixo * x_mse, peso=cairo.FONT_WEIGHT_BOLD)
        txt(c, " · " + medida, xa + ww, 232, 34, SANS, MUTED, a_eixo)
        # grade e ticks
        lo, hi = dominio(t)
        passo = 5 if hi - lo <= 25 else 10
        v = math.ceil(lo / passo) * passo
        while v <= hi + 1e-9:
            x = xpos(p, v, t)
            c.set_source_rgba(*GRID, a_eixo)
            c.set_line_width(1.5)
            c.move_to(x, ROWS_Y[0] - 50); c.line_to(x, ROWS_Y[-1] + 45); c.stroke()
            rot = "0" if v == 0 else br(v, 0) + "%"
            txt(c, rot, x, ROWS_Y[-1] + 85, 22, MONO, MUTED, a_eixo, "c")
            v += passo
        # setas de leitura
        a_set = janela(t, 9.5, 16.9, 0.7) * base
        if a_set > 0:
            x0 = xpos(p, 0, t)
            txt(c, "← erra menos", x0 - 14, ROWS_Y[-1] + 125, 24, MONO, HARC, a_set, "r")
            txt(c, "erra mais →", x0 + 14, ROWS_Y[-1] + 125, 24, MONO, COR["GARCH"], a_set, "l")
        # barras
        for i, (m, _) in enumerate(LINHAS):
            v, sig, g = valor_barra(p, i, t)
            if g <= 0:
                continue
            x0, x1 = xpos(p, 0, t), xpos(p, v, t)
            y = ROWS_Y[i] - BAR_H / 2
            cor = COR[fam(m)]
            al = (1.0 if sig else 0.32) * base
            caixa(c, min(x0, x1), y, max(abs(x1 - x0), 0.1), BAR_H, min(4, abs(x1 - x0) / 2), cor, al)
            c.fill()
            if not sig:
                caixa(c, min(x0, x1), y, max(abs(x1 - x0), 0.1), BAR_H, min(4, abs(x1 - x0) / 2), cor, 0.8 * base)
                c.set_line_width(1.5); c.stroke()
            rot = br(v) + "%" + ("*" if sig and g > 0.98 else "")
            if v >= 0:
                txt(c, rot, x1 + 12, ROWS_Y[i] + 8, 24, MONO, TXT, base * clip(g * 3), "l")
            else:
                txt(c, rot, x1 - 12, ROWS_Y[i] + 8, 24, MONO, TXT, base * clip(g * 3), "r")
        # linha do zero = HAR
        x0 = xpos(p, 0, t)
        cresce = ramp(t, 7.6, 1.4)
        c.set_source_rgba(*HARC, a_eixo)
        c.set_line_width(4)
        ytop, ybot = ROWS_Y[0] - 45, ROWS_Y[-1] + 45
        c.move_to(x0, ybot); c.line_to(x0, lerp(ybot, ytop, cresce)); c.stroke()
        txt(c, "HAR", x0, ytop - 10, 22, MONO, HARC, a_eixo * ramp(t, 8.6), "c", cairo.FONT_WEIGHT_BOLD)


def desenha_foco(c, t, f, fim):
    a = janela(t, f["t0"], f["t1"], 0.6) * fim
    if a <= 0:
        return
    alvo, _ = val(f["h"], "QLIKE", f["m"])
    # realce da barra em questão (fica acesa sobre o fundo apagado)
    v, sig, g = valor_barra(f["painel"], f["linha"], t)
    x0, x1 = xpos(f["painel"], 0, t), xpos(f["painel"], v, t)
    caixa(c, min(x0, x1), ROWS_Y[f["linha"]] - BAR_H / 2, abs(x1 - x0), BAR_H, 4, COR[fam(f["m"])], a)
    c.fill()
    yb = ROWS_Y[f["linha"]] + 8
    txt(c, br(v) + "%" + ("*" if sig else ""), (x1 + 12) if v >= 0 else (x1 - 12), yb, 24, MONO, TXT, a,
        "l" if v >= 0 else "r")
    # contador grande, sobre o outro painel
    xa, xb = PAINEIS[1 - f["painel"]]
    cx, cy = (xa + xb) / 2, 560
    k = ease(clip((t - f["t0"] - 0.3) / 1.6))
    txt(c, f["rotulo"], cx, cy - 190, 30, MONO, MUTED, a, "c")
    txt(c, br(alvo * k) + "%", cx, cy, 190, MONO, TXT, a, "c", cairo.FONT_WEIGHT_BOLD)
    txt(c, "de erro em relação ao HAR", cx, cy + 62, 30, SANS, MUTED, a, "c")
    ap = a * ramp(t, f["t0"] + 2.0, 0.5)
    txt(c, f["p"], cx, cy + 140, 44, MONO, TXT, ap, "c", cairo.FONT_WEIGHT_BOLD)
    # selo
    asel = a * ramp(t, f["t0"] + 3.6, 0.4)
    if asel > 0:
        esc = 1 + 0.25 * (1 - ramp(t, f["t0"] + 3.6, 0.4))
        c.save()
        c.translate(cx, cy + 235)
        c.scale(esc, esc)
        w = txt(c, f["selo"], 0, 0, 40, MONO, f["cor"], 0, "c", cairo.FONT_WEIGHT_BOLD)
        caixa(c, -w / 2 - 28, -48, w + 56, 70, 8, f["cor"], asel)
        c.set_line_width(4); c.stroke()
        txt(c, f["selo"], 0, 0, 40, MONO, f["cor"], asel, "c", cairo.FONT_WEIGHT_BOLD)
        c.restore()


def desenha_legenda(c, t, fim):
    for (t0, t1, s) in LEG:
        a = janela(t, t0, t1, 0.35) * fim
        if a <= 0:
            continue
        w = txt(c, s, 0, 0, 34, SANS, TXT, 0)
        caixa(c, 960 - w / 2 - 26, 975, w + 52, 62, 10, (0, 0, 0), 0.55 * a)
        c.fill()
        txt(c, s, 960, 1017, 34, SANS, TXT, a, "c")


# ---------------------------------------------------------------- saída
CENAS = {"A": (0.0, 16.9), "B": (16.9, 50.0), "C": (50.0, 64.1), "D": (64.1, 88.5), "E": (88.5, DUR)}


def render_cena(nome):
    t0, t1 = CENAS[nome]
    f0, f1 = round(t0 * FPS), (math.ceil(t1 * FPS) if nome == "E" else round(t1 * FPS))
    tmp, final = AQUI / f"cena_{nome}.tmp.mp4", AQUI / f"cena_{nome}.mp4"
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr0", "-s", f"{W}x{H}", "-r", str(FPS),
           "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", str(tmp)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for n in range(f0, f1):
        s = quadro(n / FPS)
        s.flush()
        proc.stdin.write(bytes(s.get_data()))
    proc.stdin.close()
    if proc.wait() == 0:
        os.replace(tmp, final)
        print("ok", final, f1 - f0, "quadros")


if __name__ == "__main__":
    if sys.argv[1] == "quadros":
        for x in sys.argv[2:]:
            quadro(float(x)).write_to_png(str(AQUI / f"quadro_{x.replace('.', '_')}s.png"))
    elif sys.argv[1] == "cena":
        for nome in sys.argv[2:]:
            render_cena(nome)
