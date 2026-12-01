"""Funções de apoio aos scripts da revisão (verificação, análises e experimentos complementares).

Reconstrói as 31 instâncias exatamente como o notebook (mesmas funções de `alocacao.py`, mesmas sementes e a
mesma regra de seleção da família densa) e registra o ambiente de execução com o hash do commit.
"""
import json
import os
import platform
import subprocess
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

import alocacao as A

RAIZ = Path(__file__).resolve().parent
PASTA = RAIZ / 'resultados'


def construir_benchmark():
    """{(n, i): {'turmas', 'grafo', 'semente'}}, como na célula da seção 5 do notebook."""
    benchmark = {}
    for n in A.TAMANHOS:
        for i in range(A.INSTANCIAS_POR_TAMANHO):
            parametros = A.parametros_benchmark(n, i)
            turmas, grafo = A.gerar_instancia(**parametros)
            benchmark[(n, i)] = {'turmas': turmas, 'grafo': grafo, 'semente': parametros['seed']}
    return benchmark


def construir_densa():
    """Repete a seleção da seção 8 do notebook: candidatas em sequência, aceitas se guloso > ω(G)."""
    densa, candidatas = {}, []
    for n in A.TAMANHOS:
        selecionadas = 0
        for j in range(A.DENSA_MAX_CANDIDATAS):
            parametros = A.parametros_densa(n, j)
            turmas, grafo = A.gerar_instancia(**parametros)
            omega = A.tamanho_maior_clique(grafo)
            k_guloso = A.horarios_usados(A.coloracao_gulosa(grafo))
            selecionada = k_guloso > omega
            candidatas.append({'turmas': n, 'candidata': j, 'semente': parametros['seed'], 'omega': omega,
                               'k_guloso': k_guloso,
                               'k_dsatur': A.horarios_usados(A.coloracao_dsatur(grafo)),
                               'selecionada': selecionada})
            if selecionada:
                densa[(n, selecionadas)] = {'turmas': turmas, 'grafo': grafo, 'semente': parametros['seed']}
                selecionadas += 1
                if selecionadas == A.DENSA_INSTANCIAS_POR_TAMANHO:
                    break
    return densa, pd.DataFrame(candidatas)


def construir_exemplo():
    turmas, grafo = A.gerar_instancia(seed=A.SEMENTE_BASE)
    return {'turmas': turmas, 'grafo': grafo, 'semente': A.SEMENTE_BASE}


def todas_instancias():
    """Lista com as 31 instâncias: exemplo, 15 do benchmark e 15 da família densa."""
    lista = [dict(familia='Exemplo ilustrativo', turmas_n=120, indice=0, **construir_exemplo())]
    lista += [dict(familia='Benchmark', turmas_n=n, indice=i, **d) for (n, i), d in construir_benchmark().items()]
    densa, _ = construir_densa()
    lista += [dict(familia='Família densa', turmas_n=n, indice=i, **d) for (n, i), d in densa.items()]
    return lista


def _comando(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10, cwd=RAIZ).stdout.strip()
    except Exception:
        return ''


def registrar_ambiente(arquivo, inicio, extra=None):
    """Grava um JSON de ambiente em resultados/ (nunca o ambiente.json da execução original)."""
    destino = PASTA / arquivo
    if destino.name == 'ambiente.json':
        raise ValueError('ambiente.json pertence à execução original do notebook e não deve ser sobrescrito')
    ambiente = {
        'inicio_execucao': inicio,
        'fim_execucao': datetime.now().isoformat(timespec='seconds'),
        'commit': _comando('git rev-parse HEAD'),
        'arvore_limpa': _comando('git status --porcelain --untracked-files=no') == '',
        'sistema': platform.platform(),
        'python': platform.python_version(),
        'numpy': np.__version__, 'pandas': pd.__version__, 'matplotlib': matplotlib.__version__,
        'processador': _comando("lscpu | sed -n 's/^Model name: *//p'") or platform.processor(),
        'cpus_logicas': os.cpu_count(),
        'memoria': _comando("free -h | awk '/^Mem:/{print $2}'"),
        'distribuicao': _comando("sed -n 's/^PRETTY_NAME=//p' /etc/os-release").strip('"'),
        **(extra or {}),
    }
    destino.write_text(json.dumps(ambiente, ensure_ascii=False, indent=2), encoding='utf-8')
    return ambiente


def agora():
    return datetime.now().isoformat(timespec='seconds')
