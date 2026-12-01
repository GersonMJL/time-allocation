"""Experimentos complementares da revisão (itens 16, 21, 22, 26 e 40 do parecer).

Mesmas 30 instâncias (benchmark e família densa), mesmos orçamentos de cores (K e K + 1; K e K − 1), mesmas
rodadas e mesmas sementes do notebook: a rodada r da instância usa a semente da instância + r.

Item 6 (22, 40) - Reinícios aleatórios. A mesma busca local do notebook (`busca_local`), aplicada a soluções
    aleatórias independentes, sem perturbação nem aceitação. ORÇAMENTO EQUIVALENTE EM AVALIAÇÕES DE MOVIMENTO:
    cada execução de reinícios recebe o mesmo número de avaliações de movimento (chamadas a `delta_conflitos`)
    que a rodada correspondente da VNS gastou. Uma chamada da busca local com M movimentos faz
    min(M + 1, 120) passos, e cada passo avalia n·(q − 1) movimentos. Os reinícios param na primeira solução
    viável ou quando o orçamento se esgota; o sucesso estrito exige terminar a busca local viável dentro do
    orçamento. Como o gerador é o mesmo, o primeiro reinício coincide com a solução inicial da VNS (mesmo
    sorteio e mesma busca local inicial), e as duas estratégias só divergem depois dela.
Item 7 (16, 26) - Ablação da aceitação. A VNS do notebook (aceita se F(c') < F(c*), F = (n + 1)·C + K) contra
    a mesma VNS que aceita se C(c') < C(c*). Mesmo número de iterações, mesmos k_max, busca local e sementes:
    o orçamento é idêntico em iterações e chamadas da busca local; avaliações e tempo também são registrados.
Item 8 (21) - Sensibilidade do guloso ao desempate. Para cada um dos 31 grafos, 30 permutações dos
    identificadores das turmas (grafo inalterado, só renumerado); a permutação p usa
    numpy.random.default_rng(semente da instância + p), p = 0, ..., 29. Registra o K de cada permutação.

Antes de rodar, faça o commit do código: ambiente_experimentos.json registra o hash (git rev-parse HEAD).

Uso:
    python experimentos_parecer.py                      # tudo (paralelo; cerca de 2 h de CPU)
    python experimentos_parecer.py --itens 8            # só a sensibilidade do guloso (segundos)
    python experimentos_parecer.py --rapido             # só as rodadas r = 0 e 1 (teste)
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import alocacao as A
import apoio
from apoio import PASTA

# ---------------------------------------------------------------------------------------------
# Contagem de avaliações (só observa o registro da busca local; não altera o gerador)
# ---------------------------------------------------------------------------------------------


def avaliacoes_da_chamada(movimentos, n, q):
    """Avaliações de movimento feitas por uma chamada de busca_local que aplicou `movimentos` movimentos."""
    return min(movimentos + 1, A.MAX_PASSOS_BUSCA_LOCAL) * n * (q - 1)


# ---------------------------------------------------------------------------------------------
# VNS com função de aceitação parametrizada (item 7)
# ---------------------------------------------------------------------------------------------

def custo_F(individuo, adjacencias):
    return A.custo_solucao(individuo, adjacencias)


def custo_C(individuo, adjacencias):
    return A.contar_conflitos(individuo, adjacencias)


def executar_vns_custo(adjacencias, n_horarios, seed, iteracoes, k_max, custo, registro=None, marcos=None,
                       aceites=None):
    """Cópia de `executar_vns` do notebook em que a função de custo é um parâmetro. Com custo = custo_F,
    reproduz exatamente `executar_vns` (verificado em tests/test_experimentos.py)."""
    inicio = time.perf_counter()
    gerador = np.random.default_rng(seed)
    melhor = gerador.integers(0, n_horarios, size=len(adjacencias))
    melhor = A.busca_local(melhor, adjacencias, n_horarios, gerador, registro=registro)
    historico = [custo(melhor, adjacencias)]
    if marcos is not None:
        marcos.append((0, time.perf_counter() - inicio, historico[-1], A.contar_conflitos(melhor, adjacencias)))
    k = 1

    for iteracao in range(1, iteracoes + 1):
        candidato = melhor.copy()
        turmas_perturbadas = gerador.choice(len(candidato), size=min(k, len(candidato)), replace=False)
        candidato[turmas_perturbadas] = gerador.integers(0, n_horarios, size=len(turmas_perturbadas))
        candidato = A.busca_local(candidato, adjacencias, n_horarios, gerador, registro=registro)
        if custo(candidato, adjacencias) < custo(melhor, adjacencias):
            if aceites is not None:
                aceites.append({'iteracao': iteracao,
                                'conflitos_antes': A.contar_conflitos(melhor, adjacencias),
                                'horarios_antes': A.horarios_usados(melhor),
                                'conflitos_depois': A.contar_conflitos(candidato, adjacencias),
                                'horarios_depois': A.horarios_usados(candidato)})
            melhor, k = candidato, 1
        else:
            k = 1 if k == k_max else k + 1
        historico.append(custo(melhor, adjacencias))
        if marcos is not None:
            marcos.append((iteracao, time.perf_counter() - inicio, historico[-1],
                           A.contar_conflitos(melhor, adjacencias)))
    return melhor, historico


def rodar_vns_instrumentada(grafo, q, semente, custo):
    n = len(grafo)
    registro, marcos, aceites = [], [], []
    inicio = time.perf_counter()
    solucao, _ = executar_vns_custo(grafo, q, semente, A.ITERACOES_BENCHMARK, A.KMAX_BENCHMARK, custo,
                                    registro=registro, marcos=marcos, aceites=aceites)
    tempo = time.perf_counter() - inicio
    avaliacoes = np.cumsum([avaliacoes_da_chamada(r['movimentos'], n, q) for r in registro])
    viaveis = [(it, t) for it, t, _, conflitos in marcos if conflitos == 0]
    it_viavel = viaveis[0][0] if viaveis else None
    return {'conflitos': A.contar_conflitos(solucao, grafo), 'horarios': A.horarios_usados(solucao),
            'viavel': A.contar_conflitos(solucao, grafo) == 0,
            'iteracao_primeira_viavel': it_viavel if it_viavel is not None else np.nan,
            'tempo_s': tempo, 'tempo_ate_viavel_s': viaveis[0][1] if viaveis else np.nan,
            'avaliacoes': int(avaliacoes[-1]),
            # a iteração t corresponde à chamada t da busca local (0 = busca local inicial)
            'avaliacoes_ate_viavel': int(avaliacoes[it_viavel]) if it_viavel is not None else np.nan,
            'ls_inicial_conflitos': registro[0]['conflitos'], 'ls_inicial_movimentos': registro[0]['movimentos'],
            'aceites': len(aceites),
            'aceites_mesmo_c_menos_k': sum(a['conflitos_depois'] == a['conflitos_antes']
                                           and a['horarios_depois'] < a['horarios_antes'] for a in aceites)}


# ---------------------------------------------------------------------------------------------
# Reinícios aleatórios com a mesma busca local (item 6)
# ---------------------------------------------------------------------------------------------

def reinicios_aleatorios(grafo, q, semente, orcamento_avaliacoes):
    """Reinicia de soluções aleatórias independentes e aplica `busca_local` até a primeira solução viável ou até
    esgotar o orçamento de avaliações. O primeiro reinício é idêntico à solução inicial da VNS de mesma semente."""
    n = len(grafo)
    gerador = np.random.default_rng(semente)
    inicio = time.perf_counter()
    usadas, reinicios, melhor_conflitos = 0, 0, None
    viavel_em, tempo_viavel, primeira = None, np.nan, None
    while usadas < orcamento_avaliacoes:
        registro = []
        solucao = gerador.integers(0, q, size=n)
        solucao = A.busca_local(solucao, grafo, q, gerador, registro=registro)
        usadas += avaliacoes_da_chamada(registro[0]['movimentos'], n, q)
        reinicios += 1
        conflitos = A.contar_conflitos(solucao, grafo)
        if primeira is None:
            primeira = (registro[0]['conflitos'], registro[0]['movimentos'])
        melhor_conflitos = conflitos if melhor_conflitos is None else min(melhor_conflitos, conflitos)
        if conflitos == 0:
            viavel_em, tempo_viavel = usadas, time.perf_counter() - inicio
            break
    return {'viavel_folgado': viavel_em is not None,
            'viavel': viavel_em is not None and viavel_em <= orcamento_avaliacoes,
            'reinicios': reinicios, 'avaliacoes_usadas': int(usadas),
            'avaliacoes_ate_viavel': viavel_em if viavel_em is not None else np.nan,
            'melhor_conflitos': int(melhor_conflitos), 'tempo_s': time.perf_counter() - inicio,
            'tempo_ate_viavel_s': tempo_viavel,
            'primeira_ls_conflitos': primeira[0], 'primeira_ls_movimentos': primeira[1]}


# ---------------------------------------------------------------------------------------------
# Tarefas paralelas (itens 6 e 7)
# ---------------------------------------------------------------------------------------------

INSTANCIAS = {}


def carregar_instancias():
    for inst in apoio.todas_instancias():
        INSTANCIAS[(inst['familia'], inst['turmas_n'], inst['indice'])] = inst


def _tarefa(args):
    familia, n, i, orcamento, q, semente, rodada, itens = args
    grafo = INSTANCIAS[(familia, n, i)]['grafo']
    base = {'familia': familia, 'turmas': n, 'instancia': i, 'orcamento': orcamento, 'cores_disponiveis': q,
            'rodada': rodada, 'semente': semente}
    vns_f = rodar_vns_instrumentada(grafo, q, semente, custo_F)
    linhas = [{**base, 'metodo': 'VNS (F)', **vns_f}]
    if 7 in itens:
        linhas.append({**base, 'metodo': 'VNS (C)', **rodar_vns_instrumentada(grafo, q, semente, custo_C)})
    if 6 in itens:
        r = reinicios_aleatorios(grafo, q, semente, vns_f['avaliacoes'])
        linhas.append({**base, 'metodo': 'Reinícios', 'orcamento_avaliacoes': vns_f['avaliacoes'],
                       'conflitos': r['melhor_conflitos'], **r})
    return linhas


def montar_tarefas(itens, rapido):
    rodadas = pd.concat([pd.read_csv(PASTA / 'rodadas_vns.csv').assign(familia='Benchmark'),
                         pd.read_csv(PASTA / 'rodadas_vns_densa.csv').assign(familia='Família densa')],
                        ignore_index=True)
    if rapido:
        rodadas = rodadas[rodadas['rodada'] < 2]
    # as mais caras primeiro (família densa, 140 turmas) para equilibrar os processos
    rodadas = rodadas.sort_values(['familia', 'turmas'], ascending=[False, False])
    tarefas = [(r.familia, r.turmas, r.instancia, r.orcamento, r.cores_disponiveis, r.semente, r.rodada, itens)
               for r in rodadas.itertuples()]
    return tarefas, rodadas


# ---------------------------------------------------------------------------------------------
# Item 8: sensibilidade do guloso ao desempate
# ---------------------------------------------------------------------------------------------

PERMUTACOES = 30


def renumerar(grafo, permutacao):
    """Grafo isomorfo: a turma v passa a ter o identificador permutacao[v]."""
    novo = [None] * len(grafo)
    for v, vizinhos in enumerate(grafo):
        novo[permutacao[v]] = {int(permutacao[u]) for u in vizinhos}
    return novo


def sensibilidade_guloso():
    linhas = []
    for (familia, n, i), inst in INSTANCIAS.items():
        grafo, semente = inst['grafo'], inst['semente']
        omega = A.tamanho_maior_clique(grafo)
        k_original = A.horarios_usados(A.coloracao_gulosa(grafo))
        k_dsatur = A.horarios_usados(A.coloracao_dsatur(grafo))
        graus = np.array([len(a) for a in grafo])
        _, contagem = np.unique(graus, return_counts=True)
        empatados = int(contagem[contagem > 1].sum())
        for p in range(PERMUTACOES):
            permutacao = np.random.default_rng(semente + p).permutation(n)
            renumerado = renumerar(grafo, permutacao)
            assert sorted(map(len, renumerado)) == sorted(graus.tolist())
            cores = A.coloracao_gulosa(renumerado)
            assert A.contar_conflitos(cores, renumerado) == 0
            linhas.append({'familia': familia, 'turmas': n, 'instancia': i, 'semente': semente, 'omega': omega,
                           'k_original': k_original, 'k_dsatur': k_dsatur,
                           'vertices_com_grau_empatado': empatados, 'graus_distintos': len(contagem),
                           'permutacao': p, 'semente_permutacao': semente + p, 'k_permutado': A.horarios_usados(cores)})
    return pd.DataFrame(linhas)


def resumir_sensibilidade(perm):
    linhas = []
    for (familia, n, i), g in perm.groupby(['familia', 'turmas', 'instancia'], sort=False):
        k = g['k_permutado']
        primeira = g.iloc[0]
        linhas.append({'familia': familia, 'turmas': n, 'instancia': i, 'semente': primeira['semente'],
                       'omega': primeira['omega'], 'k_original': primeira['k_original'],
                       'k_dsatur': primeira['k_dsatur'],
                       'vertices_com_grau_empatado': primeira['vertices_com_grau_empatado'],
                       'k_min': k.min(), 'k_mediana': k.median(), 'k_max': k.max(),
                       'distribuicao_k': ' '.join(f'{v}:{c}' for v, c in sorted(k.value_counts().items())),
                       'perm_igual_original': int((k == primeira['k_original']).sum()),
                       'perm_abaixo_original': int((k < primeira['k_original']).sum()),
                       'perm_acima_original': int((k > primeira['k_original']).sum()),
                       'perm_igual_omega': int((k == primeira['omega']).sum())})
    return pd.DataFrame(linhas)


def resumir_por_tamanho_sensibilidade(resumo):
    linhas = []
    for (familia, n), g in resumo.groupby(['familia', 'turmas'], sort=False):
        linhas.append({'familia': familia, 'turmas': n, 'grafos': len(g), 'permutacoes': PERMUTACOES * len(g),
                       'grafos_com_k_variavel': int((g['k_min'] != g['k_max']).sum()),
                       'perm_igual_original': int(g['perm_igual_original'].sum()),
                       'perm_abaixo_original': int(g['perm_abaixo_original'].sum()),
                       'perm_acima_original': int(g['perm_acima_original'].sum()),
                       'perm_igual_omega': int(g['perm_igual_omega'].sum()),
                       'grafos_original_acima_omega_que_atingem_omega_em_alguma_perm':
                           int(((g['k_original'] > g['omega']) & (g['k_min'] == g['omega'])).sum()),
                       'grafos_original_igual_omega_que_pioram_em_alguma_perm':
                           int(((g['k_original'] == g['omega']) & (g['k_max'] > g['omega'])).sum())})
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------------------------------------
# Resumos dos itens 6 e 7
# ---------------------------------------------------------------------------------------------

def resumir_metodos(rodadas):
    linhas = []
    for (familia, n, orc, metodo), g in rodadas.groupby(['familia', 'turmas', 'orcamento', 'metodo'], sort=False):
        por_inst = g.groupby('instancia')['viavel'].mean()
        linhas.append({'familia': familia, 'turmas': n, 'orcamento': orc, 'metodo': metodo, 'execucoes': len(g),
                       'viaveis': int(g['viavel'].sum()), 'taxa_viavel': g['viavel'].mean(),
                       'taxa_mediana_instancias': por_inst.median(), 'taxa_min_instancias': por_inst.min(),
                       'taxa_max_instancias': por_inst.max(),
                       'viaveis_sem_limite_estrito': int(g['viavel_folgado'].sum()) if 'viavel_folgado' in g and
                       g['viavel_folgado'].notna().any() else np.nan,
                       'conflitos_mediana': g['conflitos'].median(),
                       'avaliacoes_mediana': g['avaliacoes_usadas' if metodo == 'Reinícios' else 'avaliacoes'].median(),
                       'avaliacoes_ate_viavel_mediana': g['avaliacoes_ate_viavel'].median(),
                       'reinicios_mediana': g['reinicios'].median() if metodo == 'Reinícios' else np.nan,
                       'tempo_mediana_s': g['tempo_s'].median(),
                       'tempo_ate_viavel_mediana_s': g['tempo_ate_viavel_s'].median()})
    return pd.DataFrame(linhas)


def comparar_pares(rodadas, metodo_a, metodo_b):
    """Comparação pareada por (instância, orçamento, rodada): mesma semente nas duas estratégias."""
    chaves = ['familia', 'turmas', 'instancia', 'orcamento', 'rodada']
    a = rodadas[rodadas['metodo'] == metodo_a].set_index(chaves)
    b = rodadas[rodadas['metodo'] == metodo_b].set_index(chaves)
    juntos = a[['viavel', 'conflitos', 'horarios']].join(b[['viavel', 'conflitos', 'horarios']], lsuffix='_a',
                                                          rsuffix='_b', how='inner').reset_index()
    linhas = []
    for (familia, n, orc), g in juntos.groupby(['familia', 'turmas', 'orcamento'], sort=False):
        linhas.append({'familia': familia, 'turmas': n, 'orcamento': orc, 'metodo_a': metodo_a,
                       'metodo_b': metodo_b, 'pares': len(g),
                       'ambos_viaveis': int((g['viavel_a'] & g['viavel_b']).sum()),
                       'so_a_viavel': int((g['viavel_a'] & ~g['viavel_b']).sum()),
                       'so_b_viavel': int((~g['viavel_a'] & g['viavel_b']).sum()),
                       'nenhum_viavel': int((~g['viavel_a'] & ~g['viavel_b']).sum()),
                       # só faz sentido entre as duas VNS (os reinícios não registram horários)
                       'resultado_identico': int(((g['conflitos_a'] == g['conflitos_b'])
                                                  & (g['horarios_a'] == g['horarios_b'])).sum())
                       if g['horarios_b'].notna().all() else np.nan})
    return pd.DataFrame(linhas)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--itens', default='6,7,8', help='itens a executar, separados por vírgula (6, 7, 8)')
    parser.add_argument('--rapido', action='store_true', help='só as rodadas r = 0 e 1 (teste)')
    parser.add_argument('--processos', type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument('--limite', type=int, default=None, help='só as N primeiras rodadas (teste de fumaça)')
    args = parser.parse_args()
    itens = {int(x) for x in args.itens.split(',')}
    sufixo = '_rapido' if args.rapido else ''
    inicio = apoio.agora()
    carregar_instancias()
    extra = {'script': 'experimentos_parecer.py', 'itens': sorted(itens), 'rapido': args.rapido,
             'processos': args.processos,
             'orcamento_reinicios': 'avaliações de movimento (chamadas a delta_conflitos) da rodada correspondente '
                                    'da VNS; sucesso estrito exige terminar dentro do orçamento',
             'permutacoes_guloso': f'{PERMUTACOES} por grafo, default_rng(semente da instância + p)'}

    if 8 in itens:
        perm = sensibilidade_guloso()
        perm.to_csv(PASTA / f'sensibilidade_guloso_permutacoes{sufixo}.csv', index=False)
        resumo = resumir_sensibilidade(perm)
        resumo.to_csv(PASTA / f'sensibilidade_guloso_resumo{sufixo}.csv', index=False)
        por_tamanho = resumir_por_tamanho_sensibilidade(resumo)
        por_tamanho.to_csv(PASTA / f'sensibilidade_guloso_por_tamanho{sufixo}.csv', index=False)
        print(por_tamanho.to_string(index=False))

    if itens & {6, 7}:
        tarefas, registrado = montar_tarefas(itens, args.rapido)
        if args.limite:
            tarefas = sorted(tarefas, key=lambda t: (t[1], t[0]))[:args.limite]
            sufixo = sufixo or '_rapido'
        print(f'Itens {sorted(itens & {6, 7})}: {len(tarefas)} rodadas com {args.processos} processos...', flush=True)
        with Pool(args.processos) as pool:
            rodadas = pd.DataFrame([l for ls in pool.imap_unordered(_tarefa, tarefas) for l in ls])
        chaves = ['familia', 'turmas', 'instancia', 'orcamento', 'rodada']
        rodadas = rodadas.sort_values(chaves + ['metodo']).reset_index(drop=True)
        rodadas.to_csv(PASTA / f'experimentos_rodadas{sufixo}.csv', index=False)

        # a VNS (F) recalculada tem de reproduzir os conflitos e horários gravados pelo notebook
        f = rodadas[rodadas['metodo'] == 'VNS (F)'].merge(registrado[chaves + ['conflitos', 'horarios']],
                                                          on=chaves, suffixes=('', '_notebook'))
        reproduz = bool(((f['conflitos'] == f['conflitos_notebook']) & (f['horarios'] == f['horarios_notebook'])).all())
        extra['vns_f_reproduz_notebook'] = f'{reproduz} ({len(f)} rodadas)'
        if 6 in itens:
            r = rodadas.loc[rodadas['metodo'] == 'Reinícios', chaves + ['primeira_ls_conflitos']].merge(
                f[chaves + ['ls_inicial_conflitos']], on=chaves)
            extra['primeiro_reinicio_igual_ls_inicial_da_vns'] = bool(
                (r['primeira_ls_conflitos'] == r['ls_inicial_conflitos']).all())
        print('VNS (F) reproduz o notebook:', reproduz, flush=True)

        resumo = resumir_metodos(rodadas)
        resumo.to_csv(PASTA / f'experimentos_resumo{sufixo}.csv', index=False)
        pares = []
        if 6 in itens:
            pares.append(comparar_pares(rodadas, 'VNS (F)', 'Reinícios'))
        if 7 in itens:
            pares.append(comparar_pares(rodadas, 'VNS (F)', 'VNS (C)'))
        pares = pd.concat(pares, ignore_index=True)
        pares.to_csv(PASTA / f'experimentos_pares{sufixo}.csv', index=False)
        pd.set_option('display.width', 250, 'display.max_columns', 30)
        print(resumo.round(3).to_string(index=False))
        print(pares.to_string(index=False))

    apoio.registrar_ambiente(f'ambiente_experimentos{sufixo}.json', inicio, extra)
    return 0


if __name__ == '__main__':
    sys.exit(main())
