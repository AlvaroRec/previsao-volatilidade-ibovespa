"""python ver.py b1 10 20 30 -> folha com quadros desses instantes"""
import sys, importlib, subprocess
m = importlib.import_module(sys.argv[1])
nomes = []
for x in sys.argv[2:]:
    n = f"q_{sys.argv[1]}_{x.replace('.', '_')}.png"
    m.quadro(float(x)).write_to_png(n); nomes.append(n)
if len(nomes) > 1:
    k = len(nomes)
    cols = 2 if k > 1 else 1
    lay = "|".join(f"{(i % cols)*1920}_{(i // cols)*1080}" for i in range(k))
    ins = sum([["-i", n] for n in nomes], [])
    subprocess.run(["ffmpeg", "-v", "error", "-y", *ins, "-filter_complex",
                    "".join(f"[{i}]" for i in range(k)) + f"xstack=inputs={k}:layout={lay}:fill=black,scale=1920:-1",
                    "-frames:v", "1", f"folha_{sys.argv[1]}.png"])
