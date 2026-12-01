"""Verificação independente dos resultados do TCC (itens 32 e 36 do parecer).

1. Regenera os 31 grafos (exemplo, benchmark e família densa) e reconstrói as arestas de forma independente:
   a partir dos professores e grupos de cada turma, agrupando turmas por recurso (e não pelo laço par a par de
   `gerar_instancia`). Compara as arestas e as medidas com instancias.csv e instancias_densa.csv e repete a
   seleção da família densa, comparando com candidatas_densa.csv.
2. Recalcula as colorações do guloso e do DSATUR e todas as 900 rodadas da VNS (mais a rodada do exemplo) e
   verifica, com um contador próprio e vetorizado sobre a lista de arestas (diferente de `contar_conflitos`):
   - que as cores estão no intervalo permitido {0, ..., q − 1};
   - os conflitos e os horários usados de cada solução, comparando com construtivos*.csv, rodadas_vns*.csv
     e exemplo_120.csv;
   - que as colorações declaradas viáveis (conflitos = 0) são próprias.
3. Grava os relatórios em arquivos novos de resultados/ (verificacao_*.csv, coloracoes_verificadas.csv.gz e
   ambiente_verificacao.json). Termina com código 1 se qualquer verificação falhar.

Uso:
    python verificar_resultados.py               # tudo (cerca de 40 min de CPU; paralelo por padrão)
    python verificar_resultados.py --rapido      # só as rodadas r = 0 e 1 de cada instância e orçamento
    python verificar_resultados.py --processos 4
"""
import argparse
import itertools
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

import alocacao as A
import apoio
from apoio import PASTA

# ---------------------------------------------------------------------------------------------
# Código independente: arestas por agrupamento e contagem vetorizada
# ---------------------------------------------------------------------------------------------


def arestas_independentes(turmas):
    """Arestas (u < v) obtidas agrupando as turmas por professor e por grupo de alunos.
    Cada recurso compartilhado gera um clique; a união desses cliques é o grafo de conflitos."""
    por_recurso = {}
    for indice, (professor, grupos) in enumerate(zip(turmas['professor'], turmas['grupos'])):
        por_recurso.setdefault(('professor', int(professor)), []).append(indice)
        for grupo in grupos:
            por_recurso.setdefault(('grupo', int(grupo)), []).append(indice)
    arestas = {(u, v) for membros in por_recurso.values() for u, v in itertools.combinations(sorted(membros), 2)}
    return np.array(sorted(arestas), dtype=np.int64).reshape(-1, 2)


def recontar(cores, arestas):
    """(conflitos, horários) sem usar contar_conflitos nem horarios_usados."""
    cores = np.asarray(cores)
    conflitos = int(np.count_nonzero(cores[arestas[:, 0]] == cores[arestas[:, 1]]))
    return conflitos, len(set(cores.tolist()))


def coloracao_propria(cores, arestas):
    """Verificação explícita, aresta a aresta, sem numpy."""
    return all(cores[u] != cores[v] for u, v in arestas.tolist())


# ---------------------------------------------------------------------------------------------
# Instâncias
# ---------------------------------------------------------------------------------------------

INSTANCIAS = {}   # (familia, n, indice) -> dados, preenchido antes de criar o Pool (herdado pelos processos)


def carregar_instancias():
    for inst in apoio.todas_instancias():
        inst['arestas'] = arestas_independentes(inst['turmas'])
        INSTANCIAS[(inst['familia'], inst['turmas_n'], inst['indice'])] = inst


def verificar_instancias():
    registrado = pd.concat([pd.read_csv(PASTA / 'instancias.csv'), pd.read_csv(PASTA / 'instancias_densa.csv')])
    registrado = registrado.set_index(['instancia', 'turmas', 'indice'])
    linhas = []
    for (familia, n, i), inst in INSTANCIAS.items():
        grafo, arestas = inst['grafo'], inst['arestas']
        do_gerador = {(u, v) for u in range(len(grafo)) for v in grafo[u] if u < v}
        graus = np.bincount(arestas.ravel(), minlength=n)
        csv = registrado.loc[(familia, n, i)]
        m = len(arestas)
        linha = {'familia': familia, 'turmas': n, 'indice': i, 'semente': inst['semente'], 'arestas': m,
                 'arestas_iguais_ao_gerador': do_gerador == set(map(tuple, arestas.tolist())),
                 'semente_igual_csv': int(csv['semente']) == inst['semente'],
                 'arestas_igual_csv': int(csv['arestas']) == m,
                 'grau_maximo_igual_csv': int(csv['grau_maximo']) == int(graus.max()),
                 'densidade_igual_csv': round(2 * m / (n * (n - 1)), 3) == float(csv['densidade']),
                 'omega_igual_csv': A.tamanho_maior_clique(grafo) == int(csv['omega'])}
        linha['ok'] = all(v for k, v in linha.items() if k.endswith('_csv') or k.endswith('_gerador'))
        linhas.append(linha)
    _, candidatas = apoio.construir_densa()
    original = pd.read_csv(PASTA / 'candidatas_densa.csv')
    selecao_ok = candidatas.reset_index(drop=True).equals(original.reset_index(drop=True))
    return pd.DataFrame(linhas), selecao_ok


# ---------------------------------------------------------------------------------------------
# Construtivos
# ---------------------------------------------------------------------------------------------

def verificar_construtivos():
    registrado = pd.concat([pd.read_csv(PASTA / 'construtivos.csv').assign(familia='Benchmark'),
                            pd.read_csv(PASTA / 'construtivos_densa.csv').assign(familia='Família densa')])
    registrado = registrado.set_index(['familia', 'turmas', 'instancia', 'algoritmo'])
    linhas, coloracoes = [], []
    for (familia, n, i), inst in INSTANCIAS.items():
        if familia == 'Exemplo ilustrativo':
            continue
        for nome, funcao in (('Guloso', A.coloracao_gulosa), ('DSATUR', A.coloracao_dsatur)):
            cores = funcao(inst['grafo'])
            conflitos, horarios = recontar(cores, inst['arestas'])
            csv = registrado.loc[(familia, n, i, nome)]
            linha = {'familia': familia, 'turmas': n, 'instancia': i, 'semente': inst['semente'], 'algoritmo': nome,
                     'conflitos_csv': int(csv['conflitos']), 'conflitos_recontados': conflitos,
                     'horarios_csv': int(csv['horarios']), 'horarios_recontados': horarios,
                     'cores_consecutivas': sorted(set(cores.tolist())) == list(range(horarios)),
                     'propria': coloracao_propria(cores, inst['arestas'])}
            linha['ok'] = (linha['conflitos_csv'] == conflitos == 0 and linha['horarios_csv'] == horarios
                           and linha['propria'] and linha['cores_consecutivas'])
            linhas.append(linha)
            coloracoes.append({'familia': familia, 'turmas': n, 'instancia': i, 'metodo': nome, 'orcamento': '',
                               'rodada': '', 'cores': ' '.join(map(str, cores.tolist()))})
    return pd.DataFrame(linhas), coloracoes


# ---------------------------------------------------------------------------------------------
# VNS
# ---------------------------------------------------------------------------------------------

COLUNAS_DETERMINISTICAS = ['conflitos', 'horarios', 'iteracao_primeira_viavel', 'iteracao_melhor_final',
                           'ls_inicial_movimentos', 'ls_inicial_conflitos', 'ls_max_movimentos',
                           'ls_chamadas_no_teto', 'ls_chamadas', 'aceites', 'aceites_mesmo_c_menos_k']


def _rodar(tarefa):
    familia, n, i, orcamento, q, semente, rodada = tarefa
    inst = INSTANCIAS[(familia, n, i)]
    registro, marcos, aceites = [], [], []
    iteracoes = A.ITERACOES_EXEMPLO if familia == 'Exemplo ilustrativo' else A.ITERACOES_BENCHMARK
    k_max = A.KMAX_EXEMPLO if familia == 'Exemplo ilustrativo' else A.KMAX_BENCHMARK
    cores, _ = A.executar_vns(inst['grafo'], q, seed=semente, iteracoes=iteracoes, k_max=k_max,
                              registro=registro, marcos=marcos, aceites=aceites)
    conflitos, horarios = recontar(cores, inst['arestas'])
    viaveis = [it for it, _, custo in marcos if custo <= n]
    movimentos = [r['movimentos'] for r in registro]
    custo_final = marcos[-1][2]
    return {'familia': familia, 'turmas': n, 'instancia': i, 'orcamento': orcamento, 'cores_disponiveis': q,
            'rodada': rodada, 'semente': semente,
            'cores_no_intervalo': bool(((cores >= 0) & (cores < q)).all()),
            'propria': coloracao_propria(cores, inst['arestas']),
            'conflitos_recontados': conflitos, 'horarios_recontados': horarios,
            'iteracao_primeira_viavel_rec': viaveis[0] if viaveis else np.nan,
            'iteracao_melhor_final_rec': next(it for it, _, c in marcos if c == custo_final),
            'ls_inicial_movimentos_rec': movimentos[0], 'ls_inicial_conflitos_rec': registro[0]['conflitos'],
            'ls_max_movimentos_rec': max(movimentos),
            'ls_chamadas_no_teto_rec': sum(m >= A.MAX_PASSOS_BUSCA_LOCAL for m in movimentos),
            'ls_chamadas_rec': len(movimentos), 'aceites_rec': len(aceites),
            'aceites_mesmo_c_menos_k_rec': sum(a['conflitos_depois'] == a['conflitos_antes']
                                               and a['horarios_depois'] < a['horarios_antes'] for a in aceites),
            'cores': ' '.join(map(str, cores.tolist()))}


def tarefas_vns(rapido):
    rodadas = pd.concat([pd.read_csv(PASTA / 'rodadas_vns.csv').assign(familia='Benchmark'),
                         pd.read_csv(PASTA / 'rodadas_vns_densa.csv').assign(familia='Família densa')],
                        ignore_index=True)
    if rapido:
        rodadas = rodadas[rodadas['rodada'] < 2]
    tarefas = [(r.familia, r.turmas, r.instancia, r.orcamento, r.cores_disponiveis, r.semente, r.rodada)
               for r in rodadas.itertuples()]
    exemplo = pd.read_csv(PASTA / 'exemplo_120.csv').set_index('algoritmo')
    q_exemplo = int(exemplo.loc['Guloso', 'horarios'])
    tarefas.append(('Exemplo ilustrativo', 120, 0, 'K', q_exemplo, A.SEMENTE_BASE, 0))
    exemplo_csv = exemplo.loc[['VNS']].reset_index().assign(familia='Exemplo ilustrativo', turmas=120, instancia=0,
                                                           orcamento='K', rodada=0)
    return tarefas, pd.concat([rodadas, exemplo_csv], ignore_index=True)


def comparar_vns(recalculado, registrado):
    chaves = ['familia', 'turmas', 'instancia', 'orcamento', 'rodada']
    tabela = recalculado.merge(registrado[chaves + COLUNAS_DETERMINISTICAS], on=chaves, how='left',
                               validate='one_to_one')
    tabela = tabela.rename(columns={c: f'{c}_csv' for c in COLUNAS_DETERMINISTICAS})
    tabela['conflitos_ok'] = tabela['conflitos_recontados'] == tabela['conflitos_csv']
    tabela['horarios_ok'] = tabela['horarios_recontados'] == tabela['horarios_csv']
    tabela['viavel_propria_ok'] = (tabela['conflitos_recontados'] == 0) == tabela['propria']
    outras = [c for c in COLUNAS_DETERMINISTICAS if c not in ('conflitos', 'horarios')]
    iguais = [(tabela[f'{c}_rec'] == tabela[f'{c}_csv']) | (tabela[f'{c}_rec'].isna() & tabela[f'{c}_csv'].isna())
              for c in outras if f'{c}_csv' in tabela and tabela[f'{c}_csv'].notna().any()]
    tabela['demais_colunas_ok'] = np.logical_and.reduce(iguais) if iguais else True
    tabela['ok'] = tabela[['cores_no_intervalo', 'conflitos_ok', 'horarios_ok', 'viavel_propria_ok',
                           'demais_colunas_ok']].all(axis=1)
    return tabela


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--rapido', action='store_true', help='verifica só as rodadas r = 0 e 1')
    parser.add_argument('--processos', type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = parser.parse_args()
    inicio = apoio.agora()

    carregar_instancias()
    instancias, selecao_ok = verificar_instancias()
    print(f'Instâncias: {len(instancias)} regeneradas; {int(instancias["ok"].sum())} conferem com os CSVs; '
          f'seleção da família densa igual a candidatas_densa.csv: {selecao_ok}')

    construtivos, coloracoes = verificar_construtivos()
    print(f'Construtivos: {int(construtivos["ok"].sum())} de {len(construtivos)} colorações próprias e iguais aos CSVs')

    tarefas, registrado = tarefas_vns(args.rapido)
    print(f'VNS: recalculando {len(tarefas)} rodadas com {args.processos} processos...', flush=True)
    with Pool(args.processos) as pool:
        recalculado = pd.DataFrame(pool.map(_rodar, tarefas, chunksize=4))
    vns = comparar_vns(recalculado.drop(columns='cores'), registrado)
    print(f'VNS: {int(vns["ok"].sum())} de {len(vns)} rodadas conferem; '
          f'{int((vns["conflitos_recontados"] == 0).sum())} viáveis, todas próprias: '
          f'{bool(vns.loc[vns["conflitos_recontados"] == 0, "propria"].all())}')

    sufixo = '_rapida' if args.rapido else ''
    instancias.to_csv(PASTA / f'verificacao_instancias{sufixo}.csv', index=False)
    construtivos.to_csv(PASTA / f'verificacao_construtivos{sufixo}.csv', index=False)
    vns.to_csv(PASTA / f'verificacao_rodadas_vns{sufixo}.csv', index=False)
    cores_vns = recalculado[['familia', 'turmas', 'instancia', 'orcamento', 'rodada', 'cores']].assign(metodo='VNS')
    pd.concat([pd.DataFrame(coloracoes), cores_vns], ignore_index=True).to_csv(
        PASTA / f'coloracoes_verificadas{sufixo}.csv.gz', index=False)

    tudo_ok = bool(instancias['ok'].all() and selecao_ok and construtivos['ok'].all() and vns['ok'].all())
    apoio.registrar_ambiente(f'ambiente_verificacao{sufixo}.json', inicio, {
        'script': 'verificar_resultados.py', 'rapido': args.rapido, 'processos': args.processos,
        'instancias_ok': f'{int(instancias["ok"].sum())}/{len(instancias)}',
        'selecao_densa_ok': selecao_ok,
        'construtivos_ok': f'{int(construtivos["ok"].sum())}/{len(construtivos)}',
        'rodadas_vns_ok': f'{int(vns["ok"].sum())}/{len(vns)}', 'tudo_ok': tudo_ok})
    print('RESULTADO:', 'todas as verificações passaram' if tudo_ok else 'HÁ DIVERGÊNCIAS (ver verificacao_*.csv)')
    return 0 if tudo_ok else 1


if __name__ == '__main__':
    sys.exit(main())
