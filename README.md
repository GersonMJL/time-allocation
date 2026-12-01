# Alocação de horários universitários: heurística gulosa vs. VNS

Código do TCC *Heurística gulosa e Busca em Vizinhança Variável na alocação de horários universitários: um estudo em instâncias sintéticas*.

O problema é modelado como coloração de grafos: cada turma é um vértice, turmas que compartilham professor ou grupo de alunos são adjacentes e cada cor é um horário. O notebook compara o **guloso por grau**, o **DSATUR** (referência) e a **VNS (Busca em Vizinhança Variável)** em duas famílias de instâncias sintéticas (benchmark e família densa).

O experimento principal está em um único arquivo, [`comparacao_alocacao_horarios.ipynb`](comparacao_alocacao_horarios.ipynb). Os resultados das Tabelas 2 a 5 e das Figuras 1 e 3 saem de uma única execução dele, do início ao fim (6 de novembro de 2026). As análises e os experimentos complementares pedidos na revisão (seção [Revisão](#revisão-análises-verificação-e-experimentos-complementares)) estão em scripts separados, que reutilizam o mesmo código e gravam apenas arquivos novos em `resultados/`.

Repositório: <https://github.com/GersonMJL/time-allocation>. Versão citada no TCC: tag [`v1.1`](https://github.com/GersonMJL/time-allocation/tree/v1.1) (a versão aprovada originalmente é a tag [`v1.0`](https://github.com/GersonMJL/time-allocation/tree/v1.0), commit `0766a0f`).

## Estrutura

```
.
├── comparacao_alocacao_horarios.ipynb   # geração das instâncias, algoritmos, experimentos e figuras
├── alocacao.py                          # cópia literal das funções do notebook (gerada por tests/gerar_alocacao.py)
├── apoio.py                             # reconstrução das 31 instâncias e registro do ambiente
├── analises_parecer.py                  # análises com os dados gravados (viabilidade por instância etc.)
├── verificar_resultados.py              # verificação independente das colorações e dos CSVs
├── experimentos_parecer.py              # reinícios aleatórios, ablação da aceitação, desempate do guloso
├── redesenhar_figuras_tempo.py          # redesenha as figuras de tempo a partir dos resumos (.csv)
├── tests/                               # testes (pytest): ω(G), equivalência com o notebook, experimentos
├── requirements.txt                     # versões exatas usadas no TCC
├── requirements-dev.txt                 # networkx e pytest, só para os testes
└── resultados/                          # tabelas (.csv), figuras (.png) e arquivos de ambiente (.json)
```

## Requisitos

- Python **3.12** (os resultados do TCC foram gerados com 3.12.13)
- `numpy 2.5.3`, `pandas 3.0.6`, `matplotlib 3.11.2` (fixados em `requirements.txt`)
- Jupyter, para executar o notebook (o código usa `display()` e não roda como script Python comum)
- `git`, `lscpu` e `free` são usados apenas para registrar o ambiente em `ambiente.json`; na falta deles, os campos ficam vazios e o restante funciona normalmente

## Instalação

```bash
git clone https://github.com/GersonMJL/time-allocation.git
cd time-allocation
git checkout v1.1                   # versão citada no TCC

python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
pip install jupyterlab nbconvert ipykernel
pip install -r requirements-dev.txt   # só para os testes e a comparação com o networkx
```

## Reprodução em um comando

Com o ambiente instalado, o bloco abaixo confere tudo o que está versionado sem sobrescrever os resultados do TCC: roda os testes, verifica de forma independente os 31 grafos e as 961 colorações (60 construtivas e 901 da VNS) e refaz as análises e os experimentos complementares.

```bash
python -m pytest -q tests && \
python verificar_resultados.py && \
python analises_parecer.py && \
python experimentos_parecer.py
```

Para regenerar também os resultados principais, execute o notebook (opção 2 abaixo) **numa cópia do repositório**, porque ele sobrescreve os arquivos de `resultados/` listados na tabela de resultados.

## Execução

### Opção 1: interface do Jupyter

```bash
jupyter lab comparacao_alocacao_horarios.ipynb
```

Selecione o kernel do `.venv` e use **Kernel → Restart Kernel and Run All Cells**. Não execute células fora de ordem: as funções e os parâmetros definidos no início são usados pelas seções seguintes.

### Opção 2: linha de comando (sem interface)

```bash
jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=-1 \
    comparacao_alocacao_horarios.ipynb
```

`timeout=-1` desativa o limite de tempo por célula, necessário porque as células da VNS levam vários minutos. Para preservar o notebook original, troque `--inplace` por `--output execucao.ipynb`.

### Tempo de execução

A execução completa que gerou os resultados do repositório levou cerca de **40 minutos** em um AMD Ryzen 5 5600G (início e fim registrados em `resultados/ambiente.json`). Quase todo esse tempo vai para a VNS:

- seção 7, benchmark: 15 instâncias × 40 rodadas (600 rodadas);
- seção 8, família densa: seleção das instâncias + 15 instâncias × 20 rodadas (300 rodadas, mais caras por serem grafos mais densos).

O código roda em um único núcleo.

## Resultados gerados

Os arquivos são gravados em `resultados/` e sobrescrevem os existentes:

| Arquivo | Conteúdo | Uso no TCC |
|---|---|---|
| `instancias.csv` | Características dos grafos do exemplo e do benchmark, com ω(G) exato | Tabela 2 |
| `exemplo_120.csv` | Exemplo ilustrativo de 120 turmas | Seção 5.2 |
| `construtivos.csv` | Guloso e DSATUR por instância: horários, ω(G), tempo | Tabelas 2 e 3 |
| `rodadas_vns.csv` | Cada rodada da VNS (K e K + 1) | Tabelas 3 a 5 |
| `resumo_benchmark.csv` | Agregados por tamanho e orçamento de cores | Tabelas 3 e 5, Figuras 1 e 2 |
| `figura_benchmark_tempos.png` | Tempo da VNS em relação ao guloso no benchmark (escala linear) | Figura 1 |
| `figura_benchmark_viabilidade.png` | Taxa de viabilidade da VNS no benchmark | Figura 2 |
| `candidatas_densa.csv` | Todas as candidatas examinadas na família densa | Seção 5 |
| `instancias_densa.csv` | Características das instâncias densas selecionadas | Tabela da família densa |
| `construtivos_densa.csv`, `rodadas_vns_densa.csv`, `resumo_densa.csv` | O mesmo que no benchmark, com K e K − 1 | Seção 5 |
| `figura_densa_tempos.png` | Tempo da VNS em relação ao guloso na família densa (escala linear) | Figura 3 |
| `figura_densa_viabilidade.png` | Taxa de viabilidade da VNS na família densa | Figura 4 |
| `ambiente.json` | Commit, versões das bibliotecas e hardware | Seção 4.4 |

### Redesenhar só as figuras de tempo

`redesenhar_figuras_tempo.py` lê `resumo_benchmark.csv` e `resumo_densa.csv` e grava `figura_benchmark_tempos.png` e `figura_densa_tempos.png` com o mesmo código de desenho do notebook, sem Jupyter e sem rodar os algoritmos (leva poucos segundos):

```bash
python redesenhar_figuras_tempo.py                       # lê e grava em resultados/
python redesenhar_figuras_tempo.py --pasta X --saida Y   # lê de X e grava em Y (padrão: a mesma pasta)
```

Se mudar o desenho no notebook (`_painel_tempos`), replique a mudança no script.

`guloso_tempos.csv` e `teste_folga_cores.csv` são de uma versão anterior do experimento e não são mais gerados pelo notebook.

## O que é reproduzível

- **Exatamente reproduzível**: instâncias, ω(G), número de horários e conflitos de cada método, e todas as rodadas da VNS (conflitos, horários, iterações). Toda a aleatoriedade vem de `numpy.random.default_rng` com sementes fixas:
  - benchmark: `42 + n + 1000·i`, com `n ∈ {60, 100, 140}` e `i = 0, …, 4`;
  - família densa: candidata `j` usa `5000 + n + 1000·j`;
  - rodada `r` da VNS usa a semente da instância `+ r`.

  Use as mesmas versões de `requirements.txt`: outra versão do NumPy pode mudar a sequência de números gerados.
- **Dependente da máquina**: tempos absolutos (`tempo_s`, `tempo_ate_viavel_s` etc.). Em outro hardware os valores mudam; as razões entre métodos e as conclusões qualitativas devem se manter.

## Parâmetros

Os parâmetros do experimento ficam na célula da **seção 0 (Configuração)** do notebook: tamanhos das instâncias, número de instâncias por tamanho, rodadas, iterações e `k_max` da VNS, limite de passos da busca local, configurações do `timeit` e da família densa. Para um teste rápido, reduza `RODADAS_VNS`, `RODADAS_VNS_DENSA` e `TAMANHOS`; para reproduzir o TCC, mantenha os valores do repositório.

## Rastreabilidade

A seção 9 grava em `ambiente.json` o hash do commit atual (`git rev-parse HEAD`). Faça o commit de qualquer alteração no notebook **antes** de executá-lo, para que o hash identifique o código que gerou os resultados.

## Revisão: análises, verificação e experimentos complementares

Os scripts abaixo foram acrescentados na revisão do TCC. Eles importam `alocacao.py`, que é cópia literal das funções e dos parâmetros do notebook (o teste `tests/test_modulo_igual_notebook.py` falha se houver qualquer divergência), reconstroem as mesmas 31 instâncias com as mesmas sementes e **nunca sobrescrevem** os arquivos da execução original: gravam somente os arquivos novos listados aqui. Cada script registra o próprio ambiente (com o hash do commit) em um JSON separado; o `ambiente.json` da execução original permanece intacto.

| Script | O que faz | Arquivos novos em `resultados/` |
|---|---|---|
| `python -m pytest -q tests` | ω(G) em grafos de valor conhecido (completo, C5, C6, Turán, vazio), nas 31 instâncias e em grafos aleatórios, sempre contra o networkx; equivalência com o notebook | — |
| `analises_parecer.py` (segundos) | Viabilidade por instância (mediana, amplitude e bootstrap por instância), nova Tabela 3 e novas Figuras 2 e 4; origem dos sucessos da VNS; aceitação das candidatas da família densa | `viabilidade_por_instancia.csv`, `viabilidade_por_instancia_resumo.csv`, `tabela3_benchmark_por_instancia.csv`, `figura_benchmark_viabilidade_por_instancia.png`, `figura_densa_viabilidade_por_instancia.png`, `origem_sucessos_vns.csv`, `aceitacao_candidatas_densa.csv`, `candidatas_densa_rejeitadas.csv`, `figura_vns_vs_reinicios.png` |
| `verificar_resultados.py` (cerca de 8 min com 6 processos) | Regenera os 31 grafos, reconstrói as arestas por outro caminho, repete a seleção da família densa e recalcula as 961 colorações, recontando conflitos e horários com código próprio | `verificacao_instancias.csv`, `verificacao_construtivos.csv`, `verificacao_rodadas_vns.csv`, `coloracoes_verificadas.csv.gz`, `ambiente_verificacao.json` |
| `experimentos_parecer.py` (cerca de 23 min com 6 processos, 2 h de CPU) | Reinícios aleatórios com a mesma busca local e orçamento igual em avaliações de movimento; ablação da aceitação (F contra C); 30 permutações dos identificadores por grafo no guloso | `experimentos_rodadas.csv`, `experimentos_resumo.csv`, `experimentos_pares.csv`, `sensibilidade_guloso_permutacoes.csv`, `sensibilidade_guloso_resumo.csv`, `sensibilidade_guloso_por_tamanho.csv`, `ambiente_experimentos.json`; a figura `figura_vns_vs_reinicios.png` é desenhada depois por `analises_parecer.py` |

A execução da revisão citada no TCC (30 de novembro de 2026) partiu do commit `c876d6a`. Os arquivos `ambiente_verificacao.json` e `ambiente_experimentos.json` registram `8af5d32`, hash que esse mesmo commit tinha antes de sua mensagem ser editada; o conteúdo é idêntico, como mostra a árvore (tree) registrada, `474606e4436f46dca159dc5b91ed51d49e87c627`, igual a `git rev-parse c876d6a^{tree}`; as saídas de tela estão em `resultados/log_*.txt`. A ordem usada foi `analises_parecer.py`, `verificar_resultados.py`, `experimentos_parecer.py` e, de novo, `analises_parecer.py` (para a figura dos reinícios).

Opções úteis: `--processos N` (padrão: metade das CPUs lógicas) e `--rapido` (só as rodadas r = 0 e 1; grava arquivos com sufixo `_rapido`/`_rapida`). `experimentos_parecer.py --itens 8` roda só a sensibilidade do guloso.

**Orçamento dos reinícios aleatórios.** Cada execução de reinícios recebe o mesmo número de avaliações de movimento (chamadas a `delta_conflitos`) que a rodada correspondente da VNS gastou; uma chamada da busca local com M movimentos faz min(M + 1, 120) passos de n·(q − 1) avaliações. Como a semente é a mesma, o primeiro reinício coincide com a solução inicial da VNS.

**Sementes novas.** O bootstrap por instância é exato em cada tamanho (todas as 5⁵ = 3.125 reamostragens) e, no agregado dos três tamanhos, usa Monte Carlo com 20.000 reamostragens e semente 20261130. A permutação p (p = 0, …, 29) do guloso usa `default_rng(semente da instância + p)`.
