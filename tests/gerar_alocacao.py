"""Gera `alocacao.py` copiando literalmente funções e parâmetros das células do notebook.

Uso: python tests/gerar_alocacao.py   (reescreve alocacao.py na raiz do repositório)
"""
import ast
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
NOTEBOOK = RAIZ / 'comparacao_alocacao_horarios.ipynb'
MODULO = RAIZ / 'alocacao.py'

FUNCOES = ['gerar_instancia', 'parametros_benchmark', 'parametros_densa', 'tamanho_maior_clique', 'caracterizar',
           'coloracao_gulosa', 'contar_conflitos', 'horarios_usados', 'coloracao_dsatur',
           'custo_solucao', 'delta_conflitos', 'busca_local', 'executar_vns', 'rodar_vns']
PARAMETROS = ['SEMENTE_BASE', 'TAMANHOS', 'INSTANCIAS_POR_TAMANHO', 'RODADAS_VNS', 'ITERACOES_BENCHMARK',
              'KMAX_BENCHMARK', 'ITERACOES_EXEMPLO', 'KMAX_EXEMPLO', 'MAX_PASSOS_BUSCA_LOCAL',
              'DENSA_FRACAO_PROFESSORES', 'DENSA_FRACAO_GRUPOS', 'DENSA_MAX_GRUPOS_POR_TURMA',
              'DENSA_SEMENTE_BASE', 'DENSA_INSTANCIAS_POR_TAMANHO', 'DENSA_MAX_CANDIDATAS', 'RODADAS_VNS_DENSA']

CABECALHO = '''"""Núcleo dos algoritmos do TCC, copiado literalmente do notebook `comparacao_alocacao_horarios.ipynb`.

Este módulo existe para que os scripts de verificação e de experimentos complementares (revisão do parecer)
usem exatamente o mesmo código do notebook sem executá-lo. As funções e os parâmetros abaixo são cópias
textuais das células do notebook; `tests/test_modulo_igual_notebook.py` falha se alguma divergir.
Não edite este arquivo à mão: altere o notebook e rode `python tests/gerar_alocacao.py`.
"""
import time

import numpy as np
import pandas as pd

'''


def conteudo_esperado():
    nb = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    funcoes, parametros = {}, []
    for celula in nb['cells']:
        if celula['cell_type'] != 'code':
            continue
        fonte = ''.join(celula['source'])
        try:
            arvore = ast.parse(fonte)
        except SyntaxError:
            continue
        for no in arvore.body:
            if isinstance(no, ast.FunctionDef) and no.name in FUNCOES:
                funcoes[no.name] = ast.get_source_segment(fonte, no)
            elif isinstance(no, ast.Assign):
                alvos = [t.id for t in no.targets if isinstance(t, ast.Name)]
                if any(a in PARAMETROS for a in alvos):
                    parametros.append(fonte.splitlines()[no.lineno - 1])
    faltando = set(FUNCOES) - set(funcoes)
    if faltando:
        raise RuntimeError(f'funções ausentes no notebook: {sorted(faltando)}')
    return (CABECALHO + '\n'.join(parametros) + '\n\n\n'
            + '\n\n\n'.join(funcoes[n] for n in FUNCOES) + '\n')


if __name__ == '__main__':
    MODULO.write_text(conteudo_esperado(), encoding='utf-8')
    print(f'{MODULO.name} regenerado a partir de {NOTEBOOK.name}')
