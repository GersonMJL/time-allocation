"""Núcleo dos algoritmos do TCC, copiado literalmente do notebook `comparacao_alocacao_horarios.ipynb`.

Este módulo existe para que os scripts de verificação e de experimentos complementares (revisão do parecer)
usem exatamente o mesmo código do notebook sem executá-lo. As funções e os parâmetros abaixo são cópias
textuais das células do notebook; `tests/test_modulo_igual_notebook.py` falha se alguma divergir.
Não edite este arquivo à mão: altere o notebook e rode `python tests/gerar_alocacao.py`.
"""
import time

import numpy as np
import pandas as pd

SEMENTE_BASE = 42
TAMANHOS = (60, 100, 140)          # turmas no benchmark
INSTANCIAS_POR_TAMANHO = 5         # instância i usa a semente 42 + n + 1000·i (i = 0 é a da versão anterior)
RODADAS_VNS = 20                   # rodadas da VNS por instância e por orçamento de cores (K e K + 1)
ITERACOES_BENCHMARK = 45
KMAX_BENCHMARK = 4
ITERACOES_EXEMPLO = ITERACOES_BENCHMARK   # o exemplo de 120 turmas usa os mesmos parâmetros do benchmark
KMAX_EXEMPLO = KMAX_BENCHMARK
MAX_PASSOS_BUSCA_LOCAL = 120
DENSA_FRACAO_PROFESSORES = 0.30
DENSA_FRACAO_GRUPOS = 0.25
DENSA_MAX_GRUPOS_POR_TURMA = 5
DENSA_SEMENTE_BASE = 5000          # candidata j usa a semente 5000 + n + 1000·j
DENSA_INSTANCIAS_POR_TAMANHO = 5
DENSA_MAX_CANDIDATAS = 100         # candidatas examinadas por tamanho, no máximo
RODADAS_VNS_DENSA = 10             # rodadas por instância e por orçamento (K e K − 1)


def gerar_instancia(n_turmas=120, n_professores=36, n_grupos=56, seed=42, max_grupos=3):
    """Com max_grupos = 3 (padrão), gera exatamente as mesmas instâncias da versão anterior."""
    gerador = np.random.default_rng(seed)
    turmas = pd.DataFrame({
        'turma': [f'T{indice:03d}' for indice in range(n_turmas)],
        'professor': gerador.integers(0, n_professores, size=n_turmas),
    })
    turmas['grupos'] = [
        tuple(sorted(gerador.choice(n_grupos, size=gerador.integers(1, max_grupos + 1), replace=False)))
        for _ in range(n_turmas)
    ]

    professores = turmas['professor'].to_numpy()
    grupos = [set(g) for g in turmas['grupos']]
    adjacencias = [set() for _ in range(n_turmas)]
    for i in range(n_turmas):
        for j in range(i + 1, n_turmas):
            if professores[i] == professores[j] or grupos[i] & grupos[j]:
                adjacencias[i].add(j)
                adjacencias[j].add(i)
    return turmas, adjacencias


def parametros_benchmark(n_turmas, instancia=0):
    """Professores e grupos usados no benchmark (seção 4.1). A instância 0 é a da versão anterior."""
    return dict(n_turmas=n_turmas,
                n_professores=max(6, round(n_turmas * 0.30)),
                n_grupos=max(10, round(n_turmas * 0.47)),
                seed=SEMENTE_BASE + n_turmas + 1000 * instancia)


def parametros_densa(n_turmas, candidata):
    """Família densa: menos grupos e até 5 grupos por turma."""
    return dict(n_turmas=n_turmas,
                n_professores=max(6, round(n_turmas * DENSA_FRACAO_PROFESSORES)),
                n_grupos=max(10, round(n_turmas * DENSA_FRACAO_GRUPOS)),
                max_grupos=DENSA_MAX_GRUPOS_POR_TURMA,
                seed=DENSA_SEMENTE_BASE + n_turmas + 1000 * candidata)


def tamanho_maior_clique(adjacencias):
    """ω(G) exato por Bron–Kerbosch com pivô e poda pelo melhor clique já encontrado."""
    melhor = 0

    def expandir(tamanho, candidatos, excluidos):
        nonlocal melhor
        if not candidatos and not excluidos:
            melhor = max(melhor, tamanho)
            return
        if tamanho + len(candidatos) <= melhor:
            return
        pivo = max(candidatos | excluidos, key=lambda u: len(candidatos & adjacencias[u]))
        for v in list(candidatos - adjacencias[pivo]):
            expandir(tamanho + 1, candidatos & adjacencias[v], excluidos & adjacencias[v])
            candidatos = candidatos - {v}
            excluidos = excluidos | {v}

    expandir(0, set(range(len(adjacencias))), set())
    return melhor


def caracterizar(turmas, adjacencias, rotulo):
    """Medidas da Tabela 2. ω(G) é o limite inferior de horários; o maior grupo e o maior
    professor formam cliques, logo nunca o superam."""
    n = len(adjacencias)
    arestas = sum(map(len, adjacencias)) // 2
    graus = [len(a) for a in adjacencias]
    maior_grupo = pd.Series([g for gs in turmas['grupos'] for g in gs]).value_counts().max()
    maior_professor = turmas['professor'].value_counts().max()
    omega = tamanho_maior_clique(adjacencias)
    return {'instancia': rotulo, 'turmas': n, 'arestas': arestas,
            'grau_medio': round(2 * arestas / n, 1), 'grau_maximo': max(graus),
            'densidade': round(2 * arestas / (n * (n - 1)), 3),
            'maior_grupo': int(maior_grupo), 'maior_professor': int(maior_professor),
            'omega': omega, 'limite_inferior': omega}


def coloracao_gulosa(adjacencias):
    n = len(adjacencias)
    ordem = sorted(range(n), key=lambda v: len(adjacencias[v]), reverse=True)
    cores = np.full(n, -1, dtype=int)

    for vertice in ordem:
        cores_vizinhas = {cores[vizinho] for vizinho in adjacencias[vertice] if cores[vizinho] >= 0}
        cor = 0
        while cor in cores_vizinhas:
            cor += 1
        cores[vertice] = cor
    return cores


def contar_conflitos(cores, adjacencias):
    """C(c): arestas cujos extremos têm a mesma cor (cada aresta contada uma vez)."""
    return int(sum(
        cores[u] == cores[v]
        for u in range(len(adjacencias))
        for v in adjacencias[u] if v > u
    ))


def horarios_usados(cores):
    """K(c): quantidade de cores distintas na solução."""
    return int(len(np.unique(cores)))


def coloracao_dsatur(adjacencias):
    """DSATUR (Brélaz, 1979): escolhe o vértice com mais cores distintas entre os vizinhos já
    coloridos; desempata pelo maior grau e, depois, pelo menor índice."""
    n = len(adjacencias)
    cores = np.full(n, -1, dtype=int)
    saturacao = [set() for _ in range(n)]
    graus = [len(a) for a in adjacencias]
    nao_coloridos = set(range(n))
    while nao_coloridos:
        vertice = max(nao_coloridos, key=lambda v: (len(saturacao[v]), graus[v], -v))
        cor = 0
        while cor in saturacao[vertice]:
            cor += 1
        cores[vertice] = cor
        nao_coloridos.remove(vertice)
        for vizinho in adjacencias[vertice]:
            saturacao[vizinho].add(cor)
    return cores


def custo_solucao(individuo, adjacencias):
    conflitos = contar_conflitos(individuo, adjacencias)
    horarios = len(np.unique(individuo))
    return conflitos * (len(individuo) + 1) + horarios


def delta_conflitos(cores, turma, nova_cor, adjacencias):
    cor_atual = cores[turma]
    antes = sum(cores[vizinho] == cor_atual for vizinho in adjacencias[turma])
    depois = sum(cores[vizinho] == nova_cor for vizinho in adjacencias[turma])
    return depois - antes


def busca_local(solucao, adjacencias, n_horarios, gerador, max_passos=MAX_PASSOS_BUSCA_LOCAL, registro=None):
    atual = solucao.copy()
    movimentos = 0
    for _ in range(max_passos):
        melhor_movimento, melhor_delta = None, 0
        for turma in gerador.permutation(len(atual)):
            cor_original = atual[turma]
            for cor in range(n_horarios):
                if cor == cor_original:
                    continue
                delta = delta_conflitos(atual, turma, cor, adjacencias)
                if delta < melhor_delta:
                    melhor_movimento, melhor_delta = (turma, cor), delta
        if melhor_movimento is None:
            break
        atual[melhor_movimento[0]] = melhor_movimento[1]
        movimentos += 1
    if registro is not None:
        registro.append({'movimentos': movimentos, 'conflitos': contar_conflitos(atual, adjacencias)})
    return atual


def executar_vns(adjacencias, n_horarios, seed=SEMENTE_BASE, iteracoes=100, k_max=5,
                 registro=None, marcos=None, aceites=None):
    """VNS básica. `registro` conta movimentos da busca local; `marcos` guarda
    (iteração, segundos desde o início, melhor custo) após cada iteração; `aceites` guarda
    conflitos e horários antes e depois de cada candidato aceito.
    Nenhum dos três altera o uso do gerador aleatório nem as soluções."""
    inicio = time.perf_counter()
    gerador = np.random.default_rng(seed)
    melhor = gerador.integers(0, n_horarios, size=len(adjacencias))
    melhor = busca_local(melhor, adjacencias, n_horarios, gerador, registro=registro)
    historico = [custo_solucao(melhor, adjacencias)]
    if marcos is not None:
        marcos.append((0, time.perf_counter() - inicio, historico[-1]))
    k = 1

    for iteracao in range(1, iteracoes + 1):
        candidato = melhor.copy()
        turmas_perturbadas = gerador.choice(len(candidato), size=min(k, len(candidato)), replace=False)
        candidato[turmas_perturbadas] = gerador.integers(0, n_horarios, size=len(turmas_perturbadas))
        candidato = busca_local(candidato, adjacencias, n_horarios, gerador, registro=registro)
        if custo_solucao(candidato, adjacencias) < custo_solucao(melhor, adjacencias):
            if aceites is not None:
                aceites.append({'iteracao': iteracao,
                                'conflitos_antes': contar_conflitos(melhor, adjacencias),
                                'horarios_antes': horarios_usados(melhor),
                                'conflitos_depois': contar_conflitos(candidato, adjacencias),
                                'horarios_depois': horarios_usados(candidato)})
            melhor, k = candidato, 1
        else:
            k = 1 if k == k_max else k + 1
        historico.append(custo_solucao(melhor, adjacencias))
        if marcos is not None:
            marcos.append((iteracao, time.perf_counter() - inicio, historico[-1]))
    return melhor, historico


def rodar_vns(adjacencias, n_horarios, seed, iteracoes, k_max):
    registro, marcos, aceites = [], [], []
    inicio = time.perf_counter()
    solucao, historico = executar_vns(adjacencias, n_horarios, seed=seed, iteracoes=iteracoes,
                                      k_max=k_max, registro=registro, marcos=marcos, aceites=aceites)
    tempo = time.perf_counter() - inicio
    movimentos = [r['movimentos'] for r in registro]

    # Custo F = (n + 1)·C + K: a solução é viável (C = 0) quando F <= n.
    n = len(adjacencias)
    viaveis = [(it, t) for it, t, custo in marcos if custo <= n]
    custo_final = marcos[-1][2]
    it_melhor, t_melhor = next((it, t) for it, t, custo in marcos if custo == custo_final)
    return {'semente': seed, 'tempo_s': tempo,
            'conflitos': contar_conflitos(solucao, adjacencias), 'horarios': horarios_usados(solucao),
            'iteracao_primeira_viavel': viaveis[0][0] if viaveis else np.nan,
            'tempo_ate_viavel_s': viaveis[0][1] if viaveis else np.nan,
            'iteracao_melhor_final': it_melhor, 'tempo_ate_melhor_s': t_melhor,
            'ls_inicial_movimentos': movimentos[0], 'ls_inicial_conflitos': registro[0]['conflitos'],
            'ls_max_movimentos': max(movimentos),
            'ls_chamadas_no_teto': sum(m >= MAX_PASSOS_BUSCA_LOCAL for m in movimentos),
            'ls_chamadas': len(movimentos),
            # Item 5 do parecer: aceites em que F caiu só porque K(c) caiu, com os mesmos conflitos
            'aceites': len(aceites),
            'aceites_mesmo_c_menos_k': sum(a['conflitos_depois'] == a['conflitos_antes']
                                           and a['horarios_depois'] < a['horarios_antes'] for a in aceites)}, historico
