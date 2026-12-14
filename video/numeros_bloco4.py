"""Recalcula os números do bloco 4 (Figura 2) a partir das previsões salvas,
com as funções do próprio projeto (src/avaliacao.py)."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
AQUI = Path(__file__).resolve().parent
RAIZ = Path(sys.argv[1]) if len(sys.argv) > 1 else AQUI.parent
sys.path.insert(0, str(RAIZ / "src"))
import avaliacao as A
VAR = ["GARCH-t", "GJR-GARCH", "GJR-GARCH-t"]
out = {}
for h in (1, 22):
    P = pd.read_csv(RAIZ/f"data/resultados/previsoes_h{h}.csv", index_col="data", parse_dates=["data"])
    G = pd.read_csv(RAIZ/f"data/resultados/previsoes_garch_h{h}.csv", index_col="data", parse_dates=["data"])
    P = P.join(G[VAR])
    out[h] = {"n_dias": len(P)}
    for perda in A.MODELOS:
        t = A.tabela_perdas(P, perda)
        ref = A.REFERENCIA[perda]
        out[h][perda] = {m.replace(" (variância)","").replace(" (log)",""):
                         {"pct": round(100*(r["razão"]-1), 2), "p": None if np.isnan(r["p-valor"]) else round(r["p-valor"], 4)}
                         for m, r in t.iterrows() if m != ref}
        print(f"\nh={h} {perda}  (dias={len(P)})"); print(t.round(4).to_string())
        print("H1:", A.leitura_h1(t, ref))
json.dump(out, open(AQUI / "numeros_bloco4.json", "w"), ensure_ascii=False, indent=1)
