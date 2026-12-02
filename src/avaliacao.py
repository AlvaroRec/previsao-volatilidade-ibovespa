"""Funções de perda e testes de comparação (Etapa 3).

Todas as previsões e alvos aqui estão na escala da VARIÂNCIA anualizada, em
(% a.a.)², isto é, a volatilidade anualizada em % elevada ao quadrado.

Perdas principais (Patton, 2011): ambas ordenam os modelos corretamente mesmo
quando o alvo é uma estimativa ruidosa da volatilidade verdadeira.
    - MSE na variância: (previsão - alvo)².
    - QLIKE: alvo/previsão - ln(alvo/previsão) - 1. Mede o erro PROPORCIONAL
      e pune mais a previsão baixa demais do que a alta demais.
Perda secundária (continuidade com a Etapa 2):
    - MSE na volatilidade: (√previsão - √alvo)².

Cada perda é comparada com a versão do HAR estimada de forma coerente com ela:
o HAR em variância para o MSE e o HAR em log para a QLIKE.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

DEFASAGENS_HAC = 22  # Newey-West, nos dois horizontes (decisão 3 do plano)


def perda_mse(real, prev):
    """Erro quadrático na variância, dia a dia."""
    return (prev - real) ** 2


def perda_qlike(real, prev):
    """QLIKE dia a dia. Vale zero quando a previsão acerta em cheio."""
    razao = real / prev
    return razao - np.log(razao) - 1


def perda_mse_vol(real, prev):
    """Erro quadrático na volatilidade (raiz da variância), dia a dia."""
    return (np.sqrt(prev) - np.sqrt(real)) ** 2


PERDAS = {"MSE na variância": perda_mse, "QLIKE": perda_qlike, "MSE na volatilidade": perda_mse_vol}

# Modelos comparados em cada perda principal: cada um na versão coerente com ela.
MODELOS = {
    "MSE na variância": ["Ingênuo", "GARCH", "HAR (variância)", "RF só HAR (variância)",
                         "RF HAR + exógenas (variância)"],
    "QLIKE": ["Ingênuo", "GARCH", "HAR (log)", "RF só HAR (log)", "RF HAR + exógenas (log)"],
}
REFERENCIA = {"MSE na variância": "HAR (variância)", "QLIKE": "HAR (log)",
              "MSE na volatilidade": "HAR (variância)"}
TODOS = ["Ingênuo", "GARCH", "HAR (variância)", "HAR (log)", "RF só HAR (variância)", "RF só HAR (log)",
         "RF HAR + exógenas (variância)", "RF HAR + exógenas (log)"]


def perdas_diarias(prev: pd.DataFrame, nome_perda: str, modelos: list[str]) -> pd.DataFrame:
    """Perda de cada modelo em cada dia do teste."""
    f = PERDAS[nome_perda]
    return pd.DataFrame({m: f(prev["realizado"], prev[m]) for m in modelos})


def media_hac(d: pd.Series, extra: pd.Series | None = None, defasagens: int = DEFASAGENS_HAC):
    """Regressão de d numa constante (e, se dado, numa variável extra), com erros
    de Newey-West. Sem `extra`, é o teste de Diebold-Mariano: a média de d é zero?"""
    X = np.ones((len(d), 1)) if extra is None else sm.add_constant(extra.astype(float).to_numpy())
    return sm.OLS(d.to_numpy(), X).fit(cov_type="HAC", cov_kwds={"maxlags": defasagens})


def tabela_perdas(prev: pd.DataFrame, nome_perda: str, modelos: list[str] | None = None,
                  referencia: str | None = None) -> pd.DataFrame:
    """Perda média, razão em relação à referência e teste de Diebold-Mariano.

    d_t = perda(modelo) - perda(referência). Estatística negativa: o modelo erra
    menos que a referência. p-valor bilateral (H0: os dois erram igual, em média).
    """
    modelos = modelos or MODELOS[nome_perda]
    referencia = referencia or REFERENCIA[nome_perda]
    L = perdas_diarias(prev, nome_perda, list(dict.fromkeys(modelos + [referencia])))
    linhas = []
    for m in modelos:
        linha = {"modelo": m, "perda média": L[m].mean(), "razão": L[m].mean() / L[referencia].mean()}
        if m == referencia:
            linha.update({"DM (t)": np.nan, "p-valor": np.nan})
        else:
            r = media_hac(L[m] - L[referencia])
            linha.update({"DM (t)": r.tvalues[0], "p-valor": r.pvalues[0]})
        linhas.append(linha)
    return pd.DataFrame(linhas).set_index("modelo")


ANOS_ESTRESSE = [2008, 2015, 2016, 2020]  # como na H3 da Etapa 1
QUANTIL_ESTRESSE = 0.8


def definicoes_estresse(feats: pd.DataFrame, datas: pd.DatetimeIndex) -> dict[str, pd.Series]:
    """As duas definições de estresse da H3 (decisão 4 do plano da Etapa 3).

    (a) anos-calendário: a hipótese como foi escrita na Etapa 1;
    (b) quantil: dias em que a volatilidade dos últimos 22 dias (har_m, conhecida
        em t) está entre os 20% mais altos do período de teste. Usa só o passado
        de propósito: classificar os dias pelo alvo futuro favoreceria quem prevê alto.
    """
    vol22 = feats.loc[datas, "har_m"]
    corte = vol22.quantile(QUANTIL_ESTRESSE)
    return {
        "anos-calendário": pd.Series(datas.year.isin(ANOS_ESTRESSE), index=datas),
        "quantil (20% mais voláteis)": (vol22 > corte).rename(None),
    }


def tabela_estresse(prev: pd.DataFrame, estresse: pd.Series, nome_perda: str,
                    modelos: list[str] | None = None, referencia: str | None = None) -> pd.DataFrame:
    """H3: a vantagem (ou desvantagem) do modelo sobre a referência muda no estresse?

    Regressão d_t = a + b·S_t + e_t, com S_t = 1 nos dias de estresse e erros de
    Newey-West. `a` é a diferença média de perdas na calma; `a + b`, no estresse.
    b < 0 e significativo: o modelo melhora em relação ao HAR no estresse.
    As razões de perda média são mostradas separadamente para calma e estresse.
    """
    modelos = modelos or [m for m in MODELOS[nome_perda] if m != (referencia or REFERENCIA[nome_perda])]
    referencia = referencia or REFERENCIA[nome_perda]
    L = perdas_diarias(prev, nome_perda, list(dict.fromkeys(modelos + [referencia])))
    S = estresse.reindex(L.index).astype(bool)
    linhas = []
    for m in modelos:
        r = media_hac(L[m] - L[referencia], S)
        linhas.append({
            "modelo": m,
            "razão na calma": L.loc[~S, m].mean() / L.loc[~S, referencia].mean(),
            "razão no estresse": L.loc[S, m].mean() / L.loc[S, referencia].mean(),
            "b (t)": r.tvalues[1], "p-valor de b": r.pvalues[1],
        })
    return pd.DataFrame(linhas).set_index("modelo")
