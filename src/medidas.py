"""Por que a variância de Garman-Klass (GK) é menor que a do retorno ao quadrado?

Etapa 3, item 1 do retorno do professor sobre a Etapa 2. A média do retorno de
fechamento a fechamento ao quadrado é cerca de 1,4 a 1,5 vez a média de GK, o que
exige um fator de escala para comparar o GARCH (estimado com retornos) com o alvo
(GK). Este módulo testa hipóteses concretas sobre a causa.

Decomposição: retorno do dia = parte noturna ln(O_t/C_{t-1}) + parte do pregão ln(C_t/O_t).
Sob as premissas do GK (passeio aleatório contínuo, sem salto na abertura), a média
de GK é igual à média de ln(C/O)².

Hipóteses:
    A) "abertura defasada": no Yahoo Finance, a abertura do Ibovespa é quase igual
       ao fechamento anterior (o índice abre com preços do dia anterior). A notícia
       da noite entra no começo do pregão como um movimento rápido e numa direção
       só. O GK, que supõe que a abertura já incorpora a noite, dá pouco peso a esse
       movimento. Previsão testável: a diferença deve ser maior depois de dias sem
       pregão (fins de semana e feriados), quando há mais informação acumulada.
    B) "trajetória pouco detalhada": a máxima e a mínima do índice são as de uma
       trajetória mais suave que a de um passeio aleatório contínuo (preços dos
       componentes atualizados em momentos diferentes, registro discreto). A
       amplitude fica subestimada. Previsão testável: o "corpo" do dia,
       |ln(C/O)| ÷ ln(H/L), é maior que num passeio aleatório contínuo; e um passeio
       observado em poucos pontos por dia, calibrado por esse corpo médio,
       reproduz a razão observada.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

K_GK = 2 * np.log(2) - 1


def componentes(base: pd.DataFrame) -> pd.DataFrame:
    """Variâncias diárias (em decimal) de cada medida, dia a dia."""
    O, H, L, C = base["abertura"], base["maxima"], base["minima"], base["fechamento"]
    r = np.log(C / C.shift())
    noite = np.log(O / C.shift())
    pregao = np.log(C / O)
    amp = np.log(H / L)
    d = pd.DataFrame({
        "retorno²": r ** 2,
        "noite²": noite ** 2,
        "pregão²": pregao ** 2,
        "GK": 0.5 * amp ** 2 - K_GK * pregao ** 2,
        "Parkinson": amp ** 2 / (4 * np.log(2)),
        "corpo/amplitude": pregao.abs() / amp,
    })
    # dias corridos desde o pregão anterior (1 = dia útil seguido; 3 = segunda-feira comum)
    d["dias desde o pregão anterior"] = pd.Series(base.index, index=base.index).diff().dt.days
    return d.dropna()


def decomposicao(d: pd.DataFrame, periodos: dict[str, tuple[str, str]]) -> pd.DataFrame:
    """Média de cada medida dividida pela média de GK, por período."""
    cols = ["retorno²", "noite²", "pregão²", "Parkinson"]
    linhas = {nome: d.loc[ini:fim, cols].mean() / d.loc[ini:fim, "GK"].mean() for nome, (ini, fim) in periodos.items()}
    return pd.DataFrame(linhas).T


def grupos_sem_pregao(d: pd.DataFrame) -> pd.Series:
    """Classifica cada dia pelo número de dias sem pregão antes dele."""
    g = d["dias desde o pregão anterior"]
    return pd.Series(np.select([g == 1, g == 3, g == 2], ["dia útil seguido", "após fim de semana", "após feriado"],
                               "após feriado prolongado"), index=d.index)


def razao_por_grupo(d: pd.DataFrame) -> pd.DataFrame:
    """Hipótese A: razão pregão²/GK conforme a informação acumulada desde o último pregão."""
    grupo = grupos_sem_pregao(d)
    tab = d.groupby(grupo).agg(dias=("GK", "size"), **{"pregão²": ("pregão²", "mean"), "GK": ("GK", "mean"),
                                                         "corpo/amplitude": ("corpo/amplitude", "mean")})
    tab["pregão² / GK"] = tab["pregão²"] / tab["GK"]
    ordem = ["dia útil seguido", "após feriado", "após fim de semana", "após feriado prolongado"]
    return tab.reindex([o for o in ordem if o in tab.index])[["dias", "pregão² / GK", "corpo/amplitude"]]


def teste_sem_pregao(d: pd.DataFrame, defasagens: int = 22):
    """Teste formal da hipótese A, sem constante:
        pregão²_t = a·GK_t + b·GK_t·S_t + erro,
    com S_t = 1 se houve ao menos um dia sem pregão antes de t. `a` é a razão nos
    dias úteis seguidos e `a + b` depois de dias sem pregão. Erros de Newey-West.
    As variâncias são multiplicadas por 10⁴ só para a escala numérica."""
    S = (d["dias desde o pregão anterior"] > 1).astype(float)
    X = pd.DataFrame({"a (dias seguidos)": d["GK"], "b (após dias sem pregão)": d["GK"] * S}) * 1e4
    return sm.OLS(d["pregão²"] * 1e4, X).fit(cov_type="HAC", cov_kwds={"maxlags": defasagens})


def simular_passeio(pontos_por_dia: int, n_dias: int = 20000, semente: int = 0) -> dict:
    """Hipótese B: passeio aleatório com variância diária 1, observado em `pontos_por_dia` instantes.

    Devolve a média de GK (que seria 1 com observação contínua), a razão pregão²/GK e
    a média do corpo/amplitude. Com muitos pontos, GK ≈ 1 e a razão ≈ 1."""
    rng = np.random.default_rng(semente)
    passos = rng.normal(0.0, 1.0 / np.sqrt(pontos_por_dia), size=(n_dias, pontos_por_dia))
    trajeto = np.concatenate([np.zeros((n_dias, 1)), passos.cumsum(axis=1)], axis=1)
    amp = trajeto.max(axis=1) - trajeto.min(axis=1)
    corpo = trajeto[:, -1]
    gk = 0.5 * amp ** 2 - K_GK * corpo ** 2
    return {"pontos por dia": pontos_por_dia, "média de GK": gk.mean(), "pregão² / GK": (corpo ** 2).mean() / gk.mean(),
            "corpo/amplitude": np.mean(np.abs(corpo) / amp)}


def tabela_simulacao(pontos=(2000, 400, 100, 50, 30, 25, 20)) -> pd.DataFrame:
    return pd.DataFrame([simular_passeio(m) for m in pontos]).set_index("pontos por dia")


# ---------------------------------------------------------------------------
# H1 com o retorno ao quadrado como alvo
# ---------------------------------------------------------------------------
def alvo_retorno2(base: pd.DataFrame, datas: pd.DatetimeIndex, h: int) -> pd.Series:
    """Média de r² nos dias t+1..t+h, anualizada em (% a.a.)², na data t (origem)."""
    r2 = (np.log(base["fechamento"] / base["fechamento"].shift())) ** 2
    media = r2.rolling(h).mean().shift(-h)  # na linha t: média de t+1..t+h
    return (252 * 1e4 * media).reindex(datas)


def razao_r2_gk_por_bloco(d: pd.DataFrame, inicios: pd.Series) -> pd.Series:
    """Para cada bloco, média de r² ÷ média de GK nos dias ANTERIORES ao bloco.
    Converte as previsões do HAR (em unidades de GK) para unidades de r²."""
    return pd.Series({b: d.loc[d.index < ini, "retorno²"].mean() / d.loc[d.index < ini, "GK"].mean()
                      for b, ini in inicios.items()})


def perda_qlike_comparacao(real, prev):
    """QLIKE na forma ln(p) + y/p. Difere da forma usual (y/p − ln(y/p) − 1) só por
    termos que não dependem da previsão, então as diferenças entre modelos e o
    teste de Diebold-Mariano são idênticos; vale também quando y = 0 (dias com
    retorno nulo, possíveis quando o alvo é r² de um único dia)."""
    return np.log(prev) + real / prev


def bootstrap_razao(d: pd.DataFrame, n_rep: int = 2000, bloco: int = 22, semente: int = 0) -> dict:
    """Hipótese A pela razão de MÉDIAS (a quantidade que importa para o fator de escala).

    Bootstrap em blocos móveis de `bloco` dias (preserva o agrupamento da volatilidade):
    sorteia blocos de dias consecutivos, recalcula a razão pregão²/GK nos dias após
    dias sem pregão e nos dias úteis seguidos, e guarda a diferença. Devolve a
    diferença observada, o intervalo de 95% e a fração de réplicas com diferença ≤ 0
    (p-valor unilateral). Teste escolhido depois de ver que a regressão
    `teste_sem_pregao`, que pondera os dias pelo GK ao quadrado e é dominada pelos
    dias extremos, não rejeitava (declarado no texto)."""
    S = (d["dias desde o pregão anterior"] > 1).to_numpy()
    io2, gk = d["pregão²"].to_numpy(), d["GK"].to_numpy()
    n = len(d)
    rng = np.random.default_rng(semente)

    def dif(idx):
        s = S[idx]
        return io2[idx][s].mean() / gk[idx][s].mean() - io2[idx][~s].mean() / gk[idx][~s].mean()

    obs = dif(np.arange(n))
    n_blocos = int(np.ceil(n / bloco))
    reps = np.empty(n_rep)
    for k in range(n_rep):
        ini = rng.integers(0, n - bloco + 1, n_blocos)
        idx = (ini[:, None] + np.arange(bloco)).ravel()[:n]
        reps[k] = dif(idx)
    return {"diferença": obs, "IC 95% inf": np.quantile(reps, 0.025), "IC 95% sup": np.quantile(reps, 0.975),
            "p unilateral": float(np.mean(reps <= 0))}


def teste_corpo(d: pd.DataFrame, defasagens: int = 22):
    """Hipótese A pelo corpo/amplitude (limitado entre 0 e 1, sem dias extremos dominando):
    corpo/amplitude_t = c + e·S_t + erro, com erros de Newey-West. A razão diária
    pregão²/GK é uma função crescente do corpo/amplitude s: s² / (0,5 − (2 ln 2 − 1)s²)."""
    S = (d["dias desde o pregão anterior"] > 1).astype(float)
    return sm.OLS(d["corpo/amplitude"], sm.add_constant(S.rename("após dias sem pregão"))).fit(
        cov_type="HAC", cov_kwds={"maxlags": defasagens})


def h1_retorno2(base: pd.DataFrame, P: dict, par_principal: dict, par_garch: pd.DataFrame,
                variantes: list[str], defasagens: int = 22) -> pd.DataFrame:
    """H1 avaliada contra o retorno ao quadrado (a medida "natural" do GARCH).

    - GARCH: previsão sem o fator de escala (divide pelo fator do bloco).
    - HAR: previsão em unidades de GK multiplicada pela razão média r²/GK dos dias
      anteriores ao bloco (a mesma regra sem informação do futuro).
    - Alvo: média de r² em t+1..t+h, anualizada.
    Perdas: MSE na variância (HAR em variância) e QLIKE na forma ln p + y/p (HAR em log).
    d_t = perda(GARCH) − perda(HAR); DM com Newey-West. Estatística positiva: HAR melhor."""
    from avaliacao import media_hac
    d = componentes(base)
    linhas = []
    for h, prev in P.items():
        par = par_principal[h]
        k = razao_r2_gk_por_bloco(d, par["inicio"])
        real = alvo_retorno2(base, prev.index, h)
        ok = real.notna()
        prev, real = prev[ok], real[ok]
        kb = prev["bloco"].map(k)
        fat = {"GARCH": prev["bloco"].map(par["garch_fator"])}
        for v in variantes:
            fat[v] = prev["bloco"].map(par_garch[f"{v} fator"])
        for perda, har, f in [("MSE na variância", "HAR (variância)", lambda y, p: (p - y) ** 2),
                              ("QLIKE", "HAR (log)", perda_qlike_comparacao)]:
            L_har = f(real, prev[har] * kb)
            for g, fg in fat.items():
                L_g = f(real, prev[g] / fg)
                r = media_hac(L_g - L_har, defasagens=defasagens)
                linhas.append({"h": h, "perda": perda, "GARCH": g, "DM (t)": r.tvalues[0], "p-valor": r.pvalues[0],
                               "razão MSE (GARCH/HAR)": (L_g.mean() / L_har.mean()) if perda.startswith("MSE") else np.nan})
    return pd.DataFrame(linhas)


def rf_contra_har_retorno2(base: pd.DataFrame, P: dict, par_principal: dict, defasagens: int = 22) -> pd.DataFrame:
    """RF contra o HAR com o retorno ao quadrado como alvo (verificação complementar,
    acrescentada em 06/12/2026, depois dos resultados principais).

    Mesmo método de `h1_retorno2`: as previsões do HAR e do RF (em unidades de GK) são
    multiplicadas pela razão média r²/GK dos dias anteriores ao bloco. Cada versão do RF
    é comparada com o HAR na mesma escala de estimação (variância para o MSE, log para a QLIKE).
    d_t = perda(RF) − perda(HAR); DM com Newey-West. Estatística positiva: HAR melhor.
    Para comparação, a mesma estatística é calculada com o alvo GK."""
    from avaliacao import media_hac, perda_qlike
    d = componentes(base)
    linhas = []
    for h, prev in P.items():
        k = razao_r2_gk_por_bloco(d, par_principal[h]["inicio"])
        real = alvo_retorno2(base, prev.index, h)
        ok = real.notna()
        prev, real = prev[ok], real[ok]
        kb = prev["bloco"].map(k)
        for perda, esc, f, f_gk in [
                ("MSE na variância", "variância", lambda y, p: (p - y) ** 2, lambda y, p: (p - y) ** 2),
                ("QLIKE", "log", perda_qlike_comparacao, perda_qlike)]:
            har = f"HAR ({esc})"
            L_har = f(real, prev[har] * kb)
            L_har_gk = f_gk(prev["realizado"], prev[har])
            for conj in ("só HAR", "HAR + exógenas"):
                rf = f"RF {conj} ({esc})"
                r = media_hac(f(real, prev[rf] * kb) - L_har, defasagens=defasagens)
                r_gk = media_hac(f_gk(prev["realizado"], prev[rf]) - L_har_gk, defasagens=defasagens)
                linhas.append({"h": h, "perda": perda, "RF": conj,
                               "DM (t), alvo r²": r.tvalues[0], "p-valor, alvo r²": r.pvalues[0],
                               "DM (t), alvo GK": r_gk.tvalues[0], "p-valor, alvo GK": r_gk.pvalues[0]})
    return pd.DataFrame(linhas)
