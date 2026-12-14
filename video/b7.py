"""Bloco 7 – Limitações, conclusão e reprodutibilidade (áudio: Bloco 7.m4a, 1:16)."""
from comum import *

DUR = 76.247
# fala: limitações 0–23,5 | resposta 23,9–45,8 | próximos passos 46,0–58,8 | GitHub e IA 59,2–fim
LEG = [
    (1.0, 23.4, "Limitações"),
    (46.1, 58.7, "Próximos passos"),
    (59.3, 66.4, "Código e instruções para reproduzir no GitHub"),
    (66.8, 74.2, "IA generativa: só o Claude, declarado no Apêndice A"),
]
LIMS = [(1.2, "O alvo", "Uma medida feita com dados diários tem mais ruído que uma com dados minuto a minuto."),
        (9.8, "Um só tipo de machine learning", "Só o random forest foi testado."),
        (12.8, "Escolhas feitas depois de ver resultados", "Todas estão declaradas no Quadro 1 do artigo.")]


def quadro(t):
    s, c = superficie()
    cabecalho(c, t, "BLOCO 7 · CONCLUSÃO",
              [(0, "Limitações"), (23.9, "Respondendo à pergunta"), (46.0, "Próximos passos"),
               (59.2, "Reprodutibilidade e uso de IA")])
    # ---------------- limitações
    a = 1 - ramp(t, 23.4, 0.6)
    for i, (t0, tit, desc) in enumerate(LIMS):
        ai = a * ramp(t, t0, 0.6)
        if ai <= 0:
            continue
        y = 320 + i * 190
        txt(c, str(i + 1), LAB_X, y, 56, MONO, GARC, ai, peso=BOLD)
        txt(c, tit, LAB_X + 90, y - 6, 40, SANS, TXT, ai, peso=BOLD)
        txt(c, desc, LAB_X + 90, y + 46, 30, SANS, MUTED, ai)
    # ---------------- resposta
    a = ramp(t, 24.0, 0.5) * (1 - ramp(t, 45.7, 0.6))
    if a > 0:
        esc = 1 + 0.15 * (1 - ramp(t, 24.0, 0.5))
        c.save(); c.translate(960, 520); c.scale(esc, esc)
        txt(c, "Não.", 0, 0, 260, DISP, TXT, a, "c", BOLD)
        c.restore()
        linhas_txt(c, "Com dados diários públicos, o random forest não previu a volatilidade do Ibovespa melhor que o HAR, "
                      "e o HAR foi o melhor modelo para 1 dia.", 960, 660, 36, 1400, SANS, TXT, a * ramp(t, 26.5, 0.6), "c")
        linhas_txt(c, "Um resultado negativo também é um resultado: um modelo linear simples, que capta a persistência "
                      "da volatilidade, é difícil de bater.", 960, 820, 30, 1400, SANS, MUTED, a * ramp(t, 37.6, 0.6), "c")
    # ---------------- próximos passos
    a = ramp(t, 46.0, 0.6) * (1 - ramp(t, 58.8, 0.6))
    if a > 0:
        for i, (t0, tit, desc) in enumerate([(46.2, "Modelos que não se limitam aos valores já vistos", "por exemplo, redes neurais"),
                                            (52.0, "Um ativo negociado desde a abertura", "como o fundo de índice BOVA11, "
                                             "para testar melhor a abertura defasada")]):
            ai = a * ramp(t, t0, 0.6)
            y = 380 + i * 230
            c.rectangle(LAB_X, y - 50, 6, 130); c.set_source_rgba(*HARC, ai); c.fill()
            txt(c, tit, LAB_X + 40, y, 44, SANS, TXT, ai, peso=BOLD)
            txt(c, desc, LAB_X + 40, y + 56, 32, SANS, MUTED, ai)
    # ---------------- GitHub e IA
    a = ramp(t, 59.2, 0.6)
    if a > 0:
        caixa(c, 210, 300, 1500, 200, 16, TXT, 0.8 * a); c.set_line_width(2.5); c.stroke()
        txt(c, "código e instruções para reproduzir", 960, 365, 28, MONO, MUTED, a, "c")
        txt(c, "github.com/AlvaroRec/previsao-volatilidade-ibovespa", 960, 440, 40, MONO, TXT, a, "c", BOLD)
        ai = a * ramp(t, 66.8, 0.6)
        txt(c, "IA generativa: só o Claude (Anthropic)", 960, 600, 36, SANS, TXT, ai, "c", BOLD)
        txt(c, "código · verificação das referências · rascunho do texto · declarado no Apêndice A", 960, 650, 26,
            MONO, MUTED, ai, "c")
        txt(c, "Obrigado!", 960, 820, 90, DISP, TXT, a * ramp(t, 74.0, 0.5), "c", BOLD)
    legenda(c, t, LEG)
    return s
