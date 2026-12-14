"""Gera os 7 blocos (um arquivo cada), junta e põe a narração (ver video/README.md).
python montar.py render 1 2 3   -> renderiza esses blocos
python montar.py juntar         -> Video_Final_Volatilidade_Ibovespa.mp4"""
import sys, subprocess, importlib
from pathlib import Path
import comum

import os
AQUI = Path(__file__).resolve().parent
# narração: um arquivo por bloco; por padrão em <projeto>/Vídeo/Áudio (fora do git)
AUDIO = Path(os.environ.get("PASTA_AUDIO", AQUI.parent / "Vídeo" / "Áudio"))
ARQ = {1: "Bloco 1.m4a", 2: "Bloco 2.m4a", 3: "Bloco 3.m4a", 4: "Bloco 4 v2.m4a",
       5: "Bloco 5.m4a", 6: "Bloco 6.m4a", 7: "Bloco 7.m4a"}


def duracao(p):
    return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                          "-of", "csv=p=0", str(p)]))


DUR = {b: duracao(AUDIO / a) for b, a in ARQ.items()}
# quadros por bloco alinhados ao tempo acumulado do áudio (sem deriva no total)
ini, QUADROS = 0.0, {}
for b in sorted(DUR):
    f0, f1 = round(ini * comum.FPS), round((ini + DUR[b]) * comum.FPS)
    QUADROS[b] = f1 - f0
    ini += DUR[b]

if len(sys.argv) < 2:
    pass
elif sys.argv[1] == "render":
    for b in map(int, sys.argv[2:]):
        m = importlib.import_module("bloco4" if b == 4 else f"b{b}")
        comum.render(m.quadro, QUADROS[b], comum.AQUI / f"bloco_{b}.mp4")
elif sys.argv[1] == "juntar":
    os.chdir(AQUI)
    Path("lista_final.txt").write_text("".join(f"file 'bloco_{b}.mp4'\n" for b in sorted(ARQ)))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", "lista_final.txt",
                    "-c", "copy", "video_sem_som.mp4"], check=True)
    ins = sum([["-i", str(AUDIO / ARQ[b])] for b in sorted(ARQ)], [])
    filtro = "".join(f"[{i}:a]" for i in range(7)) + "concat=n=7:v=0:a=1[a]"
    subprocess.run(["ffmpeg", "-v", "error", "-y", *ins, "-filter_complex", filtro, "-map", "[a]",
                    "-c:a", "aac", "-b:a", "192k", "narracao.m4a"], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", "video_sem_som.mp4", "-i", "narracao.m4a", "-map", "0:v",
                    "-map", "1:a", "-c:v", "copy", "-c:a", "copy", "-movflags", "+faststart", "-shortest",
                    "Video_Final_Volatilidade_Ibovespa.tmp.mp4"], check=True)
    Path("Video_Final_Volatilidade_Ibovespa.tmp.mp4").rename("Video_Final_Volatilidade_Ibovespa.mp4")
    print("ok", sum(QUADROS.values()), "quadros", sum(DUR.values()), "s de áudio")
