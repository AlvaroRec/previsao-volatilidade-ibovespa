"""Números e séries das cenas dos blocos 1, 2, 5 e 6, calculados com o código do
projeto (src/features.py, src/medidas.py, src/avaliacao.py) a partir dos dados
salvos. Gera dados_video.json (lido pelos scripts das cenas)."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd

AQUI = Path(__file__).resolve().parent
RAIZ = Path(sys.argv[1]) if len(sys.argv) > 1 else AQUI.parent
sys.path.insert(0, str(RAIZ / "src"))
import avaliacao as A
import features as F
import medidas as MD

base = pd.read_csv(RAIZ / "data/processed/dados_mercado.csv", index_col="data", parse_dates=["data"])
feats = F.construir_features(base)
VAR = ["GARCH-t", "GJR-GARCH", "GJR-GARCH-t"]
P = {}
for h in (1, 22):
    p = pd.read_csv(RAIZ / f"data/resultados/previsoes_h{h}.csv", index_col="data", parse_dates=["data"])
    g = pd.read_csv(RAIZ / f"data/resultados/previsoes_garch_h{h}.csv", index_col="data", parse_dates=["data"])
    P[h] = p.join(g[VAR])

out = {}
# ---- bloco 1 e 2: dados
out["n_pregoes"] = int(len(base))
out["inicio"], out["fim"] = str(base.index.min().date()), str(base.index.max().date())
ret = base["retorno_log"].dropna() * 100
out["retornos"] = [[str(d.date()), round(float(v), 3)] for d, v in ret.items()]

vol22 = feats["har_m"].dropna()                      # vol. dos últimos 22 dias (GK, % a.a.)
datas = P[1].index
corte = float(feats.loc[datas, "har_m"].quantile(A.QUANTIL_ESTRESSE))
out["vol22"] = [[str(d.date()), round(float(v), 2)] for d, v in vol22.items()]
out["inicio_teste"] = str(datas.min().date())
out["corte_estresse"] = round(corte, 1)
out["pico_2008"] = round(float(vol22["2008"].max()), 1)
out["pico_2020"] = round(float(vol22["2020"].max()), 1)
d_med = MD.componentes(base)
# média da volatilidade diária (GK, % a.a.) — como no texto do artigo
out["media_vol"] = round(float(feats["vol_gk"].mean()), 1)
out["media_vol22"] = round(float(vol22.mean()), 1)

# ---- bloco 5: estresse
S = A.definicoes_estresse(feats, datas)["quantil (20% mais voláteis)"]
out["dias_teste"] = int(len(datas))
out["dias_estresse"] = int(S.sum())
out["estresse_flag"] = [bool(x) for x in S.reindex(datas)]
out["vol22_teste"] = [round(float(v), 2) for v in feats.loc[datas, "har_m"]]
out["datas_teste"] = [str(d.date()) for d in datas]
mods = ["GARCH", "GJR-GARCH-t", "RF só HAR (log)", "RF HAR + exógenas (log)"]
out["estresse"] = {}
for h in (1, 22):
    t = A.tabela_estresse(P[h], S.reindex(P[h].index).fillna(False) if h == 22 else S, "QLIKE", mods)
    print(f"h={h}\n", t.round(3).to_string())
    out["estresse"][h] = {m.replace(" (log)", ""): {"calma": round(float(r["razão na calma"]), 3),
                                                   "estresse": round(float(r["razão no estresse"]), 3),
                                                   "p": round(float(r["p-valor de b"]), 3)} for m, r in t.iterrows()}
p22 = P[22]
cris = {}
for nome, ini, fim in [("2008", "2008-06-01", "2009-06-30"), ("2020", "2020-01-01", "2020-09-30")]:
    s = p22.loc[ini:fim]
    cris[nome] = {"datas": [str(d.date()) for d in s.index],
                  **{k: [round(float(v), 2) for v in np.sqrt(s[c])] for k, c in
                     [("realizada", "realizado"), ("HAR", "HAR (log)"), ("GARCH", "GARCH"), ("RF", "RF HAR + exógenas (log)")]}}
    print(nome, "realizada máx", max(cris[nome]["realizada"]), "GARCH máx", max(cris[nome]["GARCH"]),
          "HAR máx", max(cris[nome]["HAR"]), "RF máx", max(cris[nome]["RF"]))
out["crises"] = cris
o = p22.loc["2008-10-01":"2008-10-31"]
print("out/2008: realizada máx", np.sqrt(o["realizado"]).max().round(1), "RF média", np.sqrt(o["RF HAR + exógenas (log)"]).mean().round(1),
      "RF máx", np.sqrt(o["RF HAR + exógenas (log)"]).max().round(1))

# ---- bloco 6: medidas
g = MD.razao_por_grupo(d_med)
print(g.round(3).to_string())
out["razao_grupos"] = [[n, int(r["dias"]), round(float(r["pregão² / GK"]), 2)] for n, r in g.iterrows()]
dec = MD.decomposicao(d_med, {"amostra toda": ("2000", "2026")})
print(dec.round(3).to_string())
json.dump(out, open(AQUI / "dados_video.json", "w"), ensure_ascii=False)
print("n_pregoes", out["n_pregoes"], out["inicio"], out["fim"], "corte", out["corte_estresse"],
      "picos", out["pico_2008"], out["pico_2020"], "média vol diária", out["media_vol"], "média vol22", out["media_vol22"],
      "dias teste", out["dias_teste"], "estresse", out["dias_estresse"])
