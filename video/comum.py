"""Estilo e funções comuns às cenas do vídeo (mesmo visual do bloco 4)."""
import json, math, os, subprocess
from pathlib import Path
import cairocffi as cairo

W, H, FPS = 1920, 1080, 30
AQUI = Path(__file__).parent
BG = (0.043, 0.051, 0.063)
BG_HEX = "0x0b0d10"
TXT = (0.925, 0.914, 0.886)
MUTED = (0.54, 0.56, 0.60)
GRID = (0.16, 0.17, 0.19)
HARC = (0.29, 0.56, 0.89)
GARC = (0.94, 0.48, 0.24)
RFHC = (0.75, 0.37, 0.69)
RFXC = (0.18, 0.75, 0.54)
AMAR = (0.96, 0.82, 0.45)
OK, NAO = (0.18, 0.75, 0.54), (0.90, 0.33, 0.33)
MONO, SANS, DISP = "DejaVu Sans Mono", "Inter", "Inter Display"
BOLD, NORMAL = cairo.FONT_WEIGHT_BOLD, cairo.FONT_WEIGHT_NORMAL
LAB_X = 110


def dados():
    return json.load(open(AQUI / "dados_video.json"))


def clip(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def ease(x):
    x = clip(x)
    return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def ramp(t, t0, d=0.6):
    return ease((t - t0) / d)


def janela(t, t0, t1, d=0.5):
    return min(ramp(t, t0, d), 1 - ramp(t, t1 - d, d))


def lerp(a, b, x):
    return a + (b - a) * x


def br(v, casas=1, sinal=False, pct=False):
    s = f"{abs(v):,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    if sinal:
        s = ("+" if v >= 0 else "−") + s
    elif v < 0:
        s = "−" + s
    return s + ("%" if pct else "")


def txt(c, s, x, y, tam, fonte=SANS, cor=TXT, alfa=1.0, ancora="l", peso=NORMAL):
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


def linhas_txt(c, s, x, y, tam, larg, fonte=SANS, cor=TXT, alfa=1.0, ancora="l", peso=NORMAL, entre=1.3):
    """Texto quebrado em linhas de até `larg` px. Devolve a altura usada."""
    palavras, linhas, atual = s.split(), [], ""
    for p in palavras:
        teste = (atual + " " + p).strip()
        if txt(c, teste, 0, 0, tam, fonte, cor, 0, peso=peso) > larg and atual:
            linhas.append(atual)
            atual = p
        else:
            atual = teste
    linhas.append(atual)
    for i, l in enumerate(linhas):
        txt(c, l, x, y + i * tam * entre, tam, fonte, cor, alfa, ancora, peso)
    return len(linhas) * tam * entre


def caixa(c, x, y, w, h, r, cor, alfa):
    r = max(0.1, min(r, w / 2, h / 2))
    c.new_sub_path()
    c.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    c.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    c.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    c.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    c.close_path()
    c.set_source_rgba(*cor, alfa)


def cabecalho(c, t, kicker, titulo, alfa=1.0, t_titulo=None):
    a = ramp(t, 0.1, 0.8) * alfa
    txt(c, kicker, LAB_X, 92, 22, MONO, MUTED, a)
    if isinstance(titulo, list):          # [(t0, texto), ...]: o título troca com fade
        for i, (t0, s) in enumerate(titulo):
            t1 = titulo[i + 1][0] if i + 1 < len(titulo) else 1e9
            aa = (ramp(t, t0, 0.5) if i else 1) * (1 - ramp(t, t1 - 0.25, 0.5)) * a
            txt(c, s, LAB_X, 150, 52, DISP, TXT, aa, peso=BOLD)
    else:
        txt(c, titulo, LAB_X, 150, 52, DISP, TXT, a, peso=BOLD)


def legenda(c, t, LEG):
    for (t0, t1, s) in LEG:
        a = janela(t, t0, t1, 0.35)
        if a <= 0:
            continue
        w = txt(c, s, 0, 0, 34, SANS, TXT, 0)
        caixa(c, 960 - w / 2 - 26, 975, w + 52, 62, 10, (0, 0, 0), 0.55 * a)
        c.fill()
        txt(c, s, 960, 1017, 34, SANS, TXT, a, "c")


def selo(c, t, t0, texto, cor, cx, cy, a=1.0):
    asel = a * ramp(t, t0, 0.4)
    if asel <= 0:
        return
    esc = 1 + 0.25 * (1 - ramp(t, t0, 0.4))
    c.save()
    c.translate(cx, cy)
    c.scale(esc, esc)
    w = txt(c, texto, 0, 0, 40, MONO, cor, 0, "c", BOLD)
    caixa(c, -w / 2 - 28, -48, w + 56, 70, 8, cor, asel)
    c.set_line_width(4)
    c.stroke()
    txt(c, texto, 0, 0, 40, MONO, cor, asel, "c", BOLD)
    c.restore()


def polilinha(c, pts, frac, cor, alfa, larg=3.0):
    """Desenha a fração `frac` (0..1) de uma linha com pontos [(x, y), ...]."""
    if frac <= 0 or alfa <= 0 or len(pts) < 2:
        return
    n = (len(pts) - 1) * clip(frac)
    k = int(n)
    c.new_path()
    c.move_to(*pts[0])
    for p in pts[1:k + 1]:
        c.line_to(*p)
    if k < len(pts) - 1:
        f = n - k
        (x0, y0), (x1, y1) = pts[k], pts[k + 1]
        c.line_to(lerp(x0, x1, f), lerp(y0, y1, f))
    c.set_source_rgba(*cor, alfa)
    c.set_line_width(larg)
    c.set_line_join(cairo.LINE_JOIN_ROUND)
    c.stroke()


def tracejado(c, x0, y0, x1, y1, cor, alfa, larg=2.0, padrao=(12, 9)):
    c.new_path()
    c.set_dash(list(padrao))
    c.move_to(x0, y0)
    c.line_to(x1, y1)
    c.set_source_rgba(*cor, alfa)
    c.set_line_width(larg)
    c.stroke()
    c.set_dash([])


def superficie():
    s = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
    c = cairo.Context(s)
    c.set_source_rgb(*BG)
    c.paint()
    return s, c


def render(quadro, n_quadros, saida, fade=0.4):
    """Um arquivo por bloco, com entrada e saída suaves (fade) dentro do arquivo."""
    dur = n_quadros / FPS
    tmp = Path(str(saida).replace(".mp4", ".tmp.mp4"))
    vf = (f"fade=t=in:st=0:d={fade}:color={BG_HEX},"
          f"fade=t=out:st={dur - fade:.3f}:d={fade}:color={BG_HEX},format=yuv420p")
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr0", "-s", f"{W}x{H}", "-r", str(FPS),
           "-i", "-", "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", str(tmp)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for n in range(n_quadros):
        s = quadro(n / FPS)
        s.flush()
        proc.stdin.write(bytes(s.get_data()))
    proc.stdin.close()
    if proc.wait() == 0:
        os.replace(tmp, saida)
        print("ok", saida, n_quadros, "quadros", flush=True)
