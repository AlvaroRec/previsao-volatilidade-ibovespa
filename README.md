# Previsão da volatilidade do Ibovespa

Projeto aplicado da disciplina *Introdução à Modelagem Econômica e Ciência de Dados* (UFJF, 2026), Faculdade de Economia.

**Artigo final:** [relatorio/Artigo_Final_Volatilidade_Ibovespa.pdf](relatorio/Artigo_Final_Volatilidade_Ibovespa.pdf) (também em [.docx](relatorio/Artigo_Final_Volatilidade_Ibovespa.docx)).

**Vídeo de apresentação:** cerca de 10 minutos, com animações geradas por código a partir dos dados; o código está em [video/](video/README.md).

## Pergunta de pesquisa

Modelos de machine learning preveem a volatilidade do Ibovespa fora da amostra melhor do que os modelos GARCH(1,1) e HAR?

## Hipóteses

- **H1:** o HAR supera o GARCH(1,1).
- **H2:** o ML com variáveis exógenas supera os dois modelos de referência, principalmente no horizonte de 22 dias.
- **H3:** o ganho do ML se concentra em períodos de estresse (2008, 2015–2016 e 2020).

## Modelos

- GARCH(1,1) (Bollerslev, 1986), com fator de escala para a medida de Garman-Klass
- HAR (Corsi, 2009)
- Random forest, em duas versões: só com os componentes do HAR, e com o HAR mais variáveis exógenas (retorno, VIX, dólar e variação da Selic)
- Previsão ingênua (variância média dos últimos 22 dias), como régua

Horizontes de previsão: 1 dia útil (centro do trabalho) e 22 dias úteis.

## Avaliação (Etapa 3)

- **Janela expansiva:** o teste vai de 02/01/2007 ao fim da amostra. A cada 22 dias úteis, todos os modelos são reestimados com os dados já conhecidos; a primeira janela é 2000–2006.
- **Perdas:** MSE na variância e QLIKE (Patton, 2011). Cada modelo é estimado de forma coerente com a perda em que é avaliado:
  - em variância, para o MSE;
  - em log da variância, para a QLIKE, com correção de escala ao voltar do log.
- **Teste de Diebold-Mariano** contra o HAR, com variância de Newey-West (22 defasagens).
- **H3:** regressão da diferença de perdas numa indicadora de estresse, com duas definições de estresse:
  - os anos-calendário 2008, 2015–2016 e 2020;
  - os 20% de dias mais voláteis, pela volatilidade dos últimos 22 dias.
- **Robustez:** exclusão de 3 dias com pico suspeito e divisão fixa sem reestimação.
- **Hiperparâmetros do random forest:** validação cruzada temporal, só com os dados de 2000–2006.

## Dados

Todos públicos e gratuitos, em frequência diária, a partir de janeiro de 2000.

| Variável | Fonte |
|---|---|
| Ibovespa (abertura, máxima, mínima, fechamento) | Yahoo Finance (`^BVSP`, via `yfinance`) |
| Dólar/real (PTAX venda) | Banco Central do Brasil, SGS série 1 |
| Meta Selic | Banco Central do Brasil, SGS série 432 |
| VIX | FRED, série `VIXCLS` (Cboe) |

A volatilidade diária é estimada com o estimador de Garman e Klass (1980), que usa abertura, máxima, mínima e fechamento.

**Os dados não são versionados neste repositório.** Os dados do Yahoo Finance não são redistribuídos; o repositório contém apenas os scripts de coleta.

## Como reproduzir

Requer Python 3.10 ou superior.

```bash
# 1. criar e ativar um ambiente virtual
python -m venv .venv
source .venv/bin/activate        # no Windows: .venv\Scripts\activate

# 2. instalar as dependências
pip install -r requirements.txt

# 3. baixar e tratar os dados
python src/coleta_dados.py

# 4. construir as variáveis (volatilidade, alvos e preditores)
python src/features.py

# 5. rodar a análise exploratória (gera as figuras em figuras/)
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb

# 6. estimar os modelos e fazer o diagnóstico (Etapa 2, divisão fixa)
jupyter nbconvert --to notebook --execute --inplace notebooks/02_modelos.ipynb

# 7. (opcional) refazer a escolha dos hiperparâmetros do random forest (~5 min);
#    os valores escolhidos já estão fixados em src/janela_expansiva.py
python src/ajuste_rf.py
python src/ajuste_rf.py --arvores

# 8. previsões com janela expansiva (~30 min; o tempo depende do computador)
python src/janela_expansiva.py

# 9. testes de robustez: sem os 3 dias suspeitos e divisão fixa (~35 min)
python src/janela_expansiva.py --robustez

# 10. perdas, testes, H3, robustez e figuras da Etapa 3
jupyter nbconvert --to notebook --execute --inplace notebooks/03_resultados.ipynb
```

O script de coleta salva:

- os arquivos brutos em `data/raw/`;
- a base final em `data/processed/dados_mercado.csv`;
- um registro da coleta, com a data de acesso e a contagem de dados faltantes, em `data/coleta_log.txt`.

O script de variáveis confere automaticamente a ausência de viés de antecipação e salva `data/processed/features.csv`.

O script da janela expansiva salva as previsões e os parâmetros de cada bloco em `data/resultados/`. Ele também confere automaticamente três coisas:

- nenhuma linha usada na estimação tem alvo dentro do bloco previsto;
- o primeiro bloco reproduz as previsões da divisão fixa da Etapa 2;
- o GARCH de cada bloco foi estimado só com dias anteriores ao bloco.

Os resultados da Etapa 3 foram reproduzidos em dois ambientes, Linux e Windows. As diferenças são pequenas e não alteram nenhum resultado relatado:

- nas previsões dos GARCH com erros t, no máximo 0,04%;
- nos demais modelos, da ordem de 10⁻⁶;
- as razões de perda e os p-valores são idênticos.

## Estrutura

```
src/coleta_dados.py   coleta e controle de qualidade dos dados
src/features.py       volatilidade de Garman-Klass, alvos, componentes HAR e preditores
src/modelos.py        HAR, GARCH(1,1), random forest e avaliação (divisão fixa treino/teste, Etapa 2)
src/ajuste_rf.py      escolha dos hiperparâmetros do random forest (validação cruzada temporal, Etapa 3)
src/janela_expansiva.py  previsões com janela expansiva e testes de robustez (Etapa 3)
src/avaliacao.py      perdas, teste de Diebold-Mariano e teste da H3 (Etapa 3)
src/medidas.py        diagnóstico da diferença entre Garman-Klass e retorno ao quadrado (Etapa 3)
notebooks/01_eda.ipynb  análise exploratória dos dados
notebooks/02_modelos.ipynb  modelos, resultados no teste e diagnóstico (Etapa 2)
notebooks/03_resultados.ipynb  resultados finais, H3, robustez e figuras (Etapa 3)
figuras/              figuras geradas pelos notebooks
relatorio/            artigo final (.docx e .pdf)
video/                código das animações do vídeo de apresentação (ver video/README.md)
data/                 dados baixados e previsões (não versionados)
```

## Principais resultados (teste de 2007 a 2026)

- **H1:** apoiada em 1 dia. Na QLIKE, o HAR tem perda menor que as quatro versões do GARCH; a melhor delas, o GJR-GARCH-t, erra 5,5% mais que o HAR (p = 0,008). Em 22 dias, as diferenças entre HAR e GARCH não são significativas.
- **H2:** não apoiada. Nenhuma versão do random forest supera o HAR em nenhum horizonte nem perda.
  - Em 1 dia, a diferença entre o random forest com exógenas e o HAR na QLIKE não é significativa (+1,7%, p = 0,456).
  - Em 22 dias, ele é 8,6% pior (p = 0,027; p = 0,053 sem os 3 dias suspeitos).
- **H3:** não apoiada. A desvantagem do random forest aumenta no estresse, embora sem significância, o que é coerente com o fato de as árvores preverem médias de valores já observados na estimação.
- **MSE na variância:** não distingue os modelos (nenhuma diferença significativa a 5%; o menor p-valor é 0,086). A QLIKE distingue.
- **Medida de volatilidade:** com o retorno ao quadrado como alvo, a vantagem do HAR sobre o GARCH e sobre o random forest tem a mesma direção.

## Status

- **Etapa 1** (proposta e plano de dados): concluída.
- **Etapa 2** (análise exploratória e modelagem): concluída.
- **Etapa 3** (validação fora da amostra, robustez e rascunho do artigo): concluída.
- **Entrega final** (artigo científico e vídeo): concluída; artigo final em `relatorio/` e código do vídeo em `video/`. As versões anteriores do artigo ficam no histórico do repositório.

## Uso de IA generativa

O projeto usou o Claude (Anthropic) como única ferramenta de IA generativa, no código, nas escolhas metodológicas (aprovadas pelo autor), na verificação das referências, no rascunho do texto e no roteiro e nas animações do vídeo. A declaração completa está no Apêndice A do artigo, e os commits registram a coautoria da ferramenta.

## Referências principais

- Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics*, 31(3), 307–327.
- Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics*, 7(2), 174–196.
- Garman, M. B.; Klass, M. J. (1980). On the estimation of security price volatilities from historical data. *The Journal of Business*, 53(1), 67–78.
- Diebold, F. X.; Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.
- Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*, 160(1), 246–256.
