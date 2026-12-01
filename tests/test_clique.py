"""Testes de tamanho_maior_clique (item 18 do parecer).

1. Grafos com ω conhecido: completo, ciclos C5 e C6, grafos de Turán, grafo vazio (sem arestas) e grafo nulo.
2. Comparação com o networkx nas 31 instâncias do TCC (exemplo, benchmark e família densa).
3. Comparação com o networkx em grafos aleatórios G(n, p) com sementes fixas.
"""
import itertools

import networkx as nx
import numpy as np
import pandas as pd
import pytest

import alocacao as A
import apoio


def adjacencias_de(grafo_nx, n=None):
    n = grafo_nx.number_of_nodes() if n is None else n
    adj = [set() for _ in range(n)]
    for u, v in grafo_nx.edges():
        adj[u].add(v)
        adj[v].add(u)
    return adj


def omega_networkx(adj):
    g = nx.Graph()
    g.add_nodes_from(range(len(adj)))
    g.add_edges_from((u, v) for u in range(len(adj)) for v in adj[u] if u < v)
    if g.number_of_nodes() == 0:
        return 0
    por_enumeracao = max(len(c) for c in nx.find_cliques(g))
    _, por_peso = nx.max_weight_clique(g, weight=None)
    assert por_enumeracao == por_peso
    return por_enumeracao


# --- 1. Grafos de ω conhecido -------------------------------------------------------------

@pytest.mark.parametrize('n', [1, 2, 3, 5, 10, 25])
def test_completo(n):
    assert A.tamanho_maior_clique(adjacencias_de(nx.complete_graph(n))) == n


@pytest.mark.parametrize('n, esperado', [(3, 3), (4, 2), (5, 2), (6, 2), (7, 2), (11, 2)])
def test_ciclos(n, esperado):
    # C3 é o triângulo; para n >= 4, Cn não tem triângulo: ω = 2 (C5 e C6 pedidos no parecer)
    assert A.tamanho_maior_clique(adjacencias_de(nx.cycle_graph(n))) == esperado


@pytest.mark.parametrize('n, r', [(6, 2), (6, 3), (10, 3), (12, 4), (15, 5), (20, 7), (30, 6)])
def test_turan(n, r):
    # Grafo de Turán T(n, r): r partes quase iguais, completo entre partes e sem arestas dentro delas; ω = r
    assert A.tamanho_maior_clique(adjacencias_de(nx.turan_graph(n, r))) == r


@pytest.mark.parametrize('n', [1, 2, 7, 40])
def test_vazio(n):
    # n vértices e nenhuma aresta: o maior clique é um vértice isolado
    assert A.tamanho_maior_clique([set() for _ in range(n)]) == 1


def test_grafo_nulo():
    assert A.tamanho_maior_clique([]) == 0


def test_clique_escondido_entre_cliques_de_grupos():
    # Clique de 4 formado por arestas de "professores" e "grupos" diferentes, maior que os cliques de 3
    g = nx.Graph()
    g.add_edges_from(itertools.combinations(range(4), 2))        # K4 em {0,1,2,3}
    g.add_edges_from(itertools.combinations(range(4, 7), 2))     # K3 em {4,5,6}
    g.add_edges_from([(3, 4), (6, 7), (7, 8)])
    assert A.tamanho_maior_clique(adjacencias_de(g)) == 4


# --- 2. As 31 instâncias do TCC ----------------------------------------------------------------

INSTANCIAS = apoio.todas_instancias()


def test_sao_31_instancias():
    assert len(INSTANCIAS) == 31


@pytest.mark.parametrize('inst', INSTANCIAS, ids=lambda d: f"{d['familia']}-{d['turmas_n']}-{d['semente']}")
def test_instancias_do_tcc_contra_networkx(inst):
    assert A.tamanho_maior_clique(inst['grafo']) == omega_networkx(inst['grafo'])


def test_instancias_do_tcc_contra_csv():
    registrado = pd.concat([pd.read_csv(apoio.PASTA / 'instancias.csv'),
                            pd.read_csv(apoio.PASTA / 'instancias_densa.csv')])
    omega_csv = {(r.instancia, r.semente): r.omega for r in registrado.itertuples()}
    for inst in INSTANCIAS:
        assert omega_networkx(inst['grafo']) == omega_csv[(inst['familia'], inst['semente'])]


# --- 3. Grafos aleatórios ---------------------------------------------------------------------

@pytest.mark.parametrize('n, p', [(15, 0.2), (15, 0.5), (15, 0.8), (30, 0.3), (30, 0.6), (50, 0.5), (60, 0.9)])
@pytest.mark.parametrize('semente', range(5))
def test_aleatorios_contra_networkx(n, p, semente):
    adj = adjacencias_de(nx.gnp_random_graph(n, p, seed=semente), n)
    assert A.tamanho_maior_clique(adj) == omega_networkx(adj)
