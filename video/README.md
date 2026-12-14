# Vídeo de apresentação

Código das animações do vídeo de apresentação do projeto (cerca de 10 minutos, 1920×1080, 30 quadros por segundo). Cada quadro é desenhado em Python com o Cairo, a partir dos dados e das previsões do projeto, e o ffmpeg codifica os quadros em MP4.

O vídeo (MP4), a narração (áudios) e os dados não são versionados. Os números que aparecem na tela são recalculados com as funções de `src/` a partir de `data/`. Os desenhos marcados na tela como "ilustração" (um pregão, dois pregões com a noite, uma folha da árvore) são explicativos e não são dados.

## Blocos

| Bloco | Arquivo | Conteúdo | Base no artigo |
|---|---|---|---|
| 1 | `b1.py` | abertura, pergunta e hipóteses | seção 1 |
| 2 | `b2.py` | dados, medida de Garman-Klass e volatilidade de 2000 a 2026 | seção 2.1–2.2, Figura 1 |
| 3 | `b3.py` | modelos, horizontes, janela expansiva, perdas e Diebold-Mariano | seções 2.3–2.4 |
| 4 | `bloco4.py` | resultados de H1 e H2 | Figura 2 |
| 5 | `b5.py` | definições de estresse, crises de 2008 e 2020, calma × estresse (H3) | Figuras 4 e 5 |
| 6 | `b6.py` | diferença entre Garman-Klass e retorno ao quadrado | Figura 3 |
| 7 | `b7.py` | limitações, conclusão, GitHub e uso de IA | seção 5 e Apêndice A |

Arquivos de apoio:

- `comum.py`: estilo (cores, fontes, legendas) e a função que codifica cada bloco;
- `numeros_bloco4.py` e `numeros_video.py`: recalculam os números e as séries das cenas e salvam `numeros_bloco4.json` e `dados_video.json`;
- `montar.py`: gera os 7 blocos, junta e põe a narração;
- `ver.py`: desenha quadros parados para conferir uma cena (por exemplo, `python ver.py b2 30 60`).

Os tempos de cada cena seguem as pausas da narração gravada pelo autor (um arquivo por bloco). Com outra narração, os tempos no início de cada arquivo (`LEG` e os instantes das cenas) precisam ser ajustados.

## Como gerar o vídeo

Requer, além das dependências do projeto:

- `pip install cairocffi` (no Windows, o Cairo também precisa estar instalado, por exemplo pelo GTK for Windows Runtime);
- o ffmpeg no PATH;
- as fontes Inter, Inter Display e DejaVu Sans Mono.

Antes, rode os passos 1 a 10 do README principal, para que `data/` exista.

```bash
cd video
python numeros_bloco4.py
python numeros_video.py
python montar.py render 1 2 3 4 5 6 7
python montar.py juntar
```

A narração é lida de `Vídeo/Áudio/` na raiz do projeto (`Bloco 1.m4a`, `Bloco 2.m4a`, `Bloco 3.m4a`, `Bloco 4 v2.m4a`, `Bloco 5.m4a`, `Bloco 6.m4a` e `Bloco 7.m4a`). Para usar outra pasta, defina a variável de ambiente `PASTA_AUDIO`. O resultado é `video/Video_Final_Volatilidade_Ibovespa.mp4`.
