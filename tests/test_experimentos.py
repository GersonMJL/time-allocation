"""Garante que os experimentos complementares usam exatamente o algoritmo do notebook."""
import numpy as np
import pytest

import alocacao as A
import experimentos_parecer as E


@pytest.fixture(scope='module')
def grafos():
    _, g60 = A.gerar_instancia(**A.parametros_benchmark(60, 1))
    _, d60 = A.gerar_instancia(**A.parametros_densa(60, 1))   # semente 6060, primeira instância densa de 60
    return {'benchmark': g60, 'densa': d60}


@pytest.mark.parametrize('qual, delta', [('benchmark', 0), ('benchmark', 1), ('densa', 0), ('densa', -1)])
@pytest.mark.parametrize('semente_extra', [0, 3])
def test_vns_com_custo_F_igual_ao_notebook(grafos, qual, delta, semente_extra):
    grafo = grafos[qual]
    q = A.horarios_usados(A.coloracao_gulosa(grafo)) + delta
    semente = 1102 + semente_extra
    original, hist_original = A.executar_vns(grafo, q, seed=semente, iteracoes=A.ITERACOES_BENCHMARK,
                                             k_max=A.KMAX_BENCHMARK)
    copia, hist_copia = E.executar_vns_custo(grafo, q, semente, A.ITERACOES_BENCHMARK, A.KMAX_BENCHMARK, E.custo_F)
    assert np.array_equal(original, copia)
    assert hist_original == hist_copia


def test_contagem_de_avaliacoes(grafos, monkeypatch):
    grafo = grafos['benchmark']
    q = A.horarios_usados(A.coloracao_gulosa(grafo))
    chamadas = {'n': 0}
    original = A.delta_conflitos

    def contando(*args):
        chamadas['n'] += 1
        return original(*args)

    monkeypatch.setattr(A, 'delta_conflitos', contando)
    registro = []
    A.executar_vns(grafo, q, seed=7, iteracoes=10, k_max=4, registro=registro)
    previsto = sum(E.avaliacoes_da_chamada(r['movimentos'], len(grafo), q) for r in registro)
    assert chamadas['n'] == previsto


def test_primeiro_reinicio_igual_busca_local_inicial_da_vns(grafos):
    grafo = grafos['benchmark']
    q = A.horarios_usados(A.coloracao_gulosa(grafo))
    for semente in range(1102, 1106):
        registro = []
        A.executar_vns(grafo, q, seed=semente, iteracoes=1, k_max=4, registro=registro)
        r = E.reinicios_aleatorios(grafo, q, semente, orcamento_avaliacoes=1)   # orçamento de um único reinício
        assert r['reinicios'] == 1
        assert r['primeira_ls_conflitos'] == registro[0]['conflitos']
        assert r['primeira_ls_movimentos'] == registro[0]['movimentos']


def test_renumerar_preserva_o_grafo(grafos):
    grafo = grafos['densa']
    perm = np.random.default_rng(0).permutation(len(grafo))
    novo = E.renumerar(grafo, perm)
    arestas = {frozenset((perm[u], perm[v])) for u in range(len(grafo)) for v in grafo[u]}
    arestas_novo = {frozenset((u, v)) for u in range(len(novo)) for v in novo[u]}
    assert arestas == arestas_novo
    assert A.tamanho_maior_clique(novo) == A.tamanho_maior_clique(grafo)
