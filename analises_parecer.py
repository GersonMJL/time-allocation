"""Análises da revisão feitas só com os dados já gravados (sem rodar os algoritmos de novo).

Itens do parecer:
  31  viabilidade com a instância como unidade: taxa por grafo, mediana e amplitude por tamanho e orçamento e
      bootstrap por instância (exato: todas as 5^5 = 3.125 reamostragens das 5 instâncias de cada tamanho);
      novas Figuras 2 e 4 e nova Tabela 3.
  40  origem dos sucessos da VNS: busca local inicial (ls_inicial_conflitos = 0) ou depois das perturbações.
  20  taxa de aceitação das candidatas da família densa por tamanho, com a lista das sementes rejeitadas.

  22  figura-resumo da comparação entre a VNS e os reinícios aleatórios (só se experimentos_rodadas.csv,
      gerado por experimentos_parecer.py, já existir).

Lê resultados/{rodadas_vns,rodadas_vns_densa,construtivos,construtivos_densa,candidatas_densa,resumo_benchmark,
resumo_densa}.csv e grava apenas arquivos novos em resultados/ (nenhum arquivo da execução original é
sobrescrito).

Uso: python analises_parecer.py
"""
import itertools

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from apoio import PASTA

CORES_ORCAMENTO = {'K': '#2f6fdb', 'K+1': '#e07b39', 'K-1': '#c0392b'}   # as mesmas das figuras do TCC
MARCADORES = {'K': 'o', 'K+1': 's', 'K-1': 'D'}
NOMES_ORCAMENTO = {'K': 'K', 'K+1': 'K + 1', 'K-1': 'K − 1'}
FAMILIAS = {'Benchmark': ('rodadas_vns.csv', 'construtivos.csv', 'resumo_benchmark.csv', ('K', 'K+1')),
            'Família densa': ('rodadas_vns_densa.csv', 'construtivos_densa.csv', 'resumo_densa.csv', ('K', 'K-1'))}

ARQUIVOS_NOVOS = []


def gravar_csv(df, nome):
    destino = PASTA / nome
    df.to_csv(destino, index=False)
    ARQUIVOS_NOVOS.append(nome)
    return df


def fmt(valor, casas=0):
    """Número no padrão brasileiro (1.049; 0,306)."""
    if pd.isna(valor):
        return '–'
    texto = f'{valor:,.{casas}f}'
    return texto.replace(',', '§').replace('.', ',').replace('§', '.')


def bootstrap_exato(taxas):
    """Média das taxas por instância em todas as len(taxas)^len(taxas) reamostragens com reposição.
    Retorna (IC 2,5%, IC 97,5%). Exato: não depende de semente."""
    taxas = np.asarray(taxas, dtype=float)
    medias = np.array([taxas[list(idx)].mean() for idx in itertools.product(range(len(taxas)), repeat=len(taxas))])
    return tuple(np.quantile(medias, [0.025, 0.975]))


def bootstrap_estratificado(grupos, b=20000, semente=20261130):
    """IC da média global com reamostragem de instâncias dentro de cada tamanho (estratos de 5).
    Aqui o número de reamostragens exatas seria 3.125^3, então usa-se Monte Carlo com semente fixa."""
    gerador = np.random.default_rng(semente)
    pesos = np.array([len(g) for g in grupos], dtype=float)
    medias = np.zeros(b)
    for taxas, peso in zip(grupos, pesos):
        taxas = np.asarray(taxas, dtype=float)
        amostra = taxas[gerador.integers(0, len(taxas), size=(b, len(taxas)))].mean(axis=1)
        medias += amostra * peso / pesos.sum()
    return tuple(np.quantile(medias, [0.025, 0.975]))


# ---------------------------------------------------------------------------------------------
# Item 31: viabilidade por instância
# ---------------------------------------------------------------------------------------------

def viabilidade_por_instancia(familia, rodadas):
    tabela = (rodadas.groupby(['turmas', 'instancia', 'semente_instancia', 'omega', 'k_guloso', 'orcamento'],
                              sort=False)
              .agg(rodadas=('viavel', 'size'), viaveis=('viavel', 'sum')).reset_index())
    tabela.insert(0, 'familia', familia)
    tabela['taxa_viavel'] = tabela['viaveis'] / tabela['rodadas']
    return tabela


def resumo_por_instancia(por_instancia):
    linhas = []
    for (familia, n, orc), g in por_instancia.groupby(['familia', 'turmas', 'orcamento'], sort=False):
        taxas = g['taxa_viavel'].to_numpy()
        ic_inf, ic_sup = bootstrap_exato(taxas)
        linhas.append({'familia': familia, 'turmas': n, 'orcamento': orc, 'instancias': len(g),
                       'rodadas_por_instancia': int(g['rodadas'].iloc[0]),
                       'viaveis_total': int(g['viaveis'].sum()), 'rodadas_total': int(g['rodadas'].sum()),
                       'taxa_media_instancias': taxas.mean(),
                       'bootstrap_ic95_inf': ic_inf, 'bootstrap_ic95_sup': ic_sup,
                       'taxa_mediana_instancias': np.median(taxas),
                       'taxa_min_instancias': taxas.min(), 'taxa_max_instancias': taxas.max(),
                       'instancias_com_zero': int((taxas == 0).sum()),
                       'instancias_com_todas': int((taxas == 1).sum()),
                       'taxas_por_instancia': ' '.join(f'{t:.2f}' for t in taxas)})
    return pd.DataFrame(linhas)


def resumo_global(por_instancia):
    """Uma linha por família e orçamento, juntando os três tamanhos (bootstrap estratificado por tamanho)."""
    linhas = []
    for (familia, orc), g in por_instancia.groupby(['familia', 'orcamento'], sort=False):
        grupos = [s['taxa_viavel'].to_numpy() for _, s in g.groupby('turmas')]
        ic_inf, ic_sup = bootstrap_estratificado(grupos)
        linhas.append({'familia': familia, 'turmas': 'todos', 'orcamento': orc, 'instancias': len(g),
                       'viaveis_total': int(g['viaveis'].sum()), 'rodadas_total': int(g['rodadas'].sum()),
                       'taxa_media_instancias': g['taxa_viavel'].mean(),
                       'bootstrap_ic95_inf': ic_inf, 'bootstrap_ic95_sup': ic_sup,
                       'taxa_mediana_instancias': g['taxa_viavel'].median(),
                       'taxa_min_instancias': g['taxa_viavel'].min(), 'taxa_max_instancias': g['taxa_viavel'].max(),
                       'instancias_com_zero': int((g['taxa_viavel'] == 0).sum()),
                       'instancias_com_todas': int((g['taxa_viavel'] == 1).sum())})
    return pd.DataFrame(linhas)


def figura_viabilidade(por_instancia, familia, orcamentos, arquivo, titulo):
    """Cada ponto é uma instância (taxa de execuções viáveis em suas rodadas); traço preto: mediana das
    5 instâncias; haste fina: menor e maior taxa (amplitude)."""
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    dados = por_instancia[por_instancia['familia'] == familia]
    tamanhos = sorted(dados['turmas'].unique())
    deslocamento = {orc: (j - (len(orcamentos) - 1) / 2) * 0.36 for j, orc in enumerate(orcamentos)}
    jitter = np.array([-0.10, -0.05, 0.0, 0.05, 0.10])
    for orc in orcamentos:
        for xi, n in enumerate(tamanhos):
            g = dados[(dados['turmas'] == n) & (dados['orcamento'] == orc)].sort_values('instancia')
            taxas = 100 * g['taxa_viavel'].to_numpy()
            x0 = xi + deslocamento[orc]
            # pontos coincidentes ficam lado a lado (jitter determinístico pela ordem da instância)
            ordem = np.argsort(taxas, kind='stable')
            xs = np.empty(len(taxas))
            xs[ordem] = x0 + jitter[:len(taxas)]
            ax.vlines(x0, taxas.min(), taxas.max(), color='#888888', linewidth=1, zorder=1)
            ax.hlines(np.median(taxas), x0 - 0.13, x0 + 0.13, color='#222222', linewidth=2, zorder=3)
            ax.scatter(xs, taxas, s=34, marker=MARCADORES[orc], color=CORES_ORCAMENTO[orc],
                       edgecolor='white', linewidth=0.8, zorder=4,
                       label=f'VNS com {NOMES_ORCAMENTO[orc]} horários' if xi == 0 else None)
            ax.text(x0, -11, f'{fmt(np.median(taxas))}%', ha='center', va='center', fontsize=7.5, color='#333333')
    ax.hlines([], 0, 0, color='#222222', linewidth=2, label='Mediana das 5 instâncias')
    ax.vlines([], 0, 0, color='#888888', linewidth=1, label='Menor e maior instância')
    ax.set(title=titulo, xlabel='Número de turmas', ylabel='Execuções viáveis por instância (%)',
           xticks=range(len(tamanhos)), xticklabels=tamanhos, ylim=(-17, 105), xlim=(-0.6, len(tamanhos) - 0.4))
    ax.set_yticks(range(0, 101, 20))
    ax.grid(axis='x', visible=False)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False, fontsize=8)
    fig.tight_layout()
    rodadas = int(dados['rodadas'].iloc[0])
    fig.text(0.5, -0.04, f'Cada ponto é uma instância ({rodadas} execuções por orçamento). '
             'Percentuais sob os pontos: mediana das 5 instâncias.', ha='center', fontsize=7.5, color='#555555')
    fig.savefig(PASTA / arquivo, dpi=200, bbox_inches='tight')
    plt.close(fig)
    ARQUIVOS_NOVOS.append(arquivo)


def tabela3(construtivos, resumo, resumo_inst):
    """Nova Tabela 3: a viabilidade da VNS passa a ser descrita por instância."""
    linhas = []
    for n in sorted(construtivos['turmas'].unique()):
        c = construtivos[construtivos['turmas'] == n]
        for alg in ('Guloso', 'DSATUR'):
            a = c[c['algoritmo'] == alg]
            linhas.append({'Turmas': n, 'Método': alg,
                           'Horários = ω(G)': f"{int((a['horarios'] == a['omega']).sum())} de {len(a)}",
                           'Viáveis por instância (%): mediana (mín.–máx.)': '–',
                           'Viáveis (%): média das instâncias (IC bootstrap 95%)': '–',
                           'Tempo total (ms)': fmt(a['tempo_s'].median() * 1e3, 3),
                           'Tempo até a primeira solução viável (ms)': '–'})
        for orc in ('K', 'K+1'):
            r = resumo[(resumo['turmas'] == n) & (resumo['orcamento'] == orc)].iloc[0]
            s = resumo_inst[(resumo_inst['turmas'] == n) & (resumo_inst['orcamento'] == orc)].iloc[0]
            linhas.append({'Turmas': n, 'Método': f'VNS ({NOMES_ORCAMENTO[orc]})', 'Horários = ω(G)': '–',
                           'Viáveis por instância (%): mediana (mín.–máx.)':
                               f"{fmt(100 * s['taxa_mediana_instancias'])} ({fmt(100 * s['taxa_min_instancias'])}–"
                               f"{fmt(100 * s['taxa_max_instancias'])})",
                           'Viáveis (%): média das instâncias (IC bootstrap 95%)':
                               f"{fmt(100 * s['taxa_media_instancias'])} ({fmt(100 * s['bootstrap_ic95_inf'])}–"
                               f"{fmt(100 * s['bootstrap_ic95_sup'])})",
                           'Tempo total (ms)': f"{fmt(r['vns_tempo_mediana_s'] * 1e3)} ({fmt(r['vns_tempo_q1_s'] * 1e3)}–"
                                               f"{fmt(r['vns_tempo_q3_s'] * 1e3)})",
                           'Tempo até a primeira solução viável (ms)':
                               f"{fmt(r['vns_ate_viavel_mediana_s'] * 1e3)} ({fmt(r['vns_ate_viavel_q1_s'] * 1e3)}–"
                               f"{fmt(r['vns_ate_viavel_q3_s'] * 1e3)})"})
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------------------------------------
# Item 40: origem dos sucessos
# ---------------------------------------------------------------------------------------------

def origem_sucessos(rodadas, familia):
    v = rodadas[rodadas['viavel']]
    inicial = v['ls_inicial_conflitos'] == 0
    # coerência: a busca local inicial sem conflitos é a iteração 0 da primeira solução viável
    assert (inicial == (v['iteracao_primeira_viavel'] == 0)).all()
    assert (rodadas.loc[rodadas['ls_inicial_conflitos'] == 0, 'viavel']).all()
    linhas = []
    for (n, orc), g in rodadas.groupby(['turmas', 'orcamento'], sort=False):
        gv = g[g['viavel']]
        na_inicial = int((gv['ls_inicial_conflitos'] == 0).sum())
        depois = gv.loc[gv['ls_inicial_conflitos'] > 0, 'iteracao_primeira_viavel']
        linhas.append({'familia': familia, 'turmas': n, 'orcamento': orc, 'execucoes': len(g),
                       'viaveis': len(gv), 'viaveis_na_busca_local_inicial': na_inicial,
                       'viaveis_depois_das_perturbacoes': len(depois),
                       'fracao_dos_sucessos_na_inicial': na_inicial / len(gv) if len(gv) else np.nan,
                       'iteracao_primeira_viavel_mediana_apos_perturbacao': depois.median() if len(depois) else np.nan,
                       'iteracao_primeira_viavel_max_apos_perturbacao': depois.max() if len(depois) else np.nan,
                       'conflitos_mediana_apos_ls_inicial_nas_que_viabilizaram_depois':
                           gv.loc[gv['ls_inicial_conflitos'] > 0, 'ls_inicial_conflitos'].median()
                           if len(depois) else np.nan,
                       'inviaveis_com_conflitos_mediana_apos_ls_inicial':
                           g.loc[~g['viavel'], 'ls_inicial_conflitos'].median() if (~g['viavel']).any() else np.nan})
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------------------------------------
# Item 20: seleção da família densa
# ---------------------------------------------------------------------------------------------

def aceitacao_candidatas(candidatas):
    linhas = []
    for n, g in candidatas.groupby('turmas'):
        rej = g[~g['selecionada']]
        linhas.append({'turmas': n, 'candidatas_examinadas': len(g), 'aceitas': int(g['selecionada'].sum()),
                       'rejeitadas': len(rej), 'taxa_aceitacao': g['selecionada'].mean(),
                       'rejeitadas_com_guloso_igual_omega': int((rej['k_guloso'] == rej['omega']).sum()),
                       'rejeitadas_com_dsatur_igual_omega': int((rej['k_dsatur'] == rej['omega']).sum()),
                       'aceitas_com_dsatur_menor_que_guloso':
                           int((g.loc[g['selecionada'], 'k_dsatur'] < g.loc[g['selecionada'], 'k_guloso']).sum()),
                       'sementes_rejeitadas': ' '.join(map(str, rej['semente']))})
    total = candidatas
    linhas.append({'turmas': 'todos', 'candidatas_examinadas': len(total), 'aceitas': int(total['selecionada'].sum()),
                   'rejeitadas': int((~total['selecionada']).sum()), 'taxa_aceitacao': total['selecionada'].mean(),
                   'rejeitadas_com_guloso_igual_omega':
                       int(((total['k_guloso'] == total['omega']) & ~total['selecionada']).sum()),
                   'rejeitadas_com_dsatur_igual_omega':
                       int(((total['k_dsatur'] == total['omega']) & ~total['selecionada']).sum()),
                   'aceitas_com_dsatur_menor_que_guloso':
                       int(((total['k_dsatur'] < total['k_guloso']) & total['selecionada']).sum()),
                   'sementes_rejeitadas': ''})
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------------------------------------
# Item 22/40 (figura): VNS contra reinícios aleatórios, a partir de experimentos_rodadas.csv
# ---------------------------------------------------------------------------------------------

def figura_reinicios(arquivo='figura_vns_vs_reinicios.png'):
    """Halteres: proporção de execuções viáveis da VNS e dos reinícios aleatórios com o mesmo orçamento de
    avaliações, por família, tamanho e número de horários. Só é desenhada se experimentos_rodadas.csv existir."""
    origem = PASTA / 'experimentos_rodadas.csv'
    if not origem.exists():
        return
    rodadas = pd.read_csv(origem)
    rodadas = rodadas[rodadas['metodo'].isin(['VNS (F)', 'Reinícios'])]
    taxa = rodadas.groupby(['familia', 'turmas', 'orcamento', 'metodo'], sort=False)['viavel'].mean().unstack()
    ordem = [(f, n, o) for f, orcs in (('Benchmark', ('K', 'K+1')), ('Família densa', ('K', 'K-1')))
             for o in orcs for n in (60, 100, 140)]
    taxa = taxa.loc[ordem]
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    y = np.arange(len(taxa))[::-1]
    vns, rein = 100 * taxa['VNS (F)'].to_numpy(), 100 * taxa['Reinícios'].to_numpy()
    ax.hlines(y, np.minimum(vns, rein), np.maximum(vns, rein), color='#bbbbbb', linewidth=2, zorder=1)
    ax.scatter(rein, y, s=46, marker='s', color='#666666', edgecolor='white', linewidth=0.8, zorder=3,
               label='Reinícios aleatórios (mesmo orçamento de avaliações)')
    ax.scatter(vns, y, s=46, marker='o', color='#2f6fdb', edgecolor='white', linewidth=0.8, zorder=4,
               label='VNS')
    for yi, v, r in zip(y, vns, rein):
        ax.text(max(v, r) + 2, yi, f'{fmt(v)}% × {fmt(r)}%', va='center', fontsize=7.5, color='#333333')
    rotulos = [f"{'Benchmark' if f == 'Benchmark' else 'Densa'} · {n} turmas · {NOMES_ORCAMENTO[o]}"
               for f, n, o in taxa.index]
    ax.set_yticks(y, rotulos, fontsize=8)
    ax.axhline(5.5, color='#888888', linewidth=0.8)
    ax.set(xlim=(-3, 125), xlabel='Execuções viáveis (%)',
           title='VNS e reinícios aleatórios com o mesmo orçamento')
    ax.set_xticks(range(0, 101, 20))
    ax.grid(axis='y', visible=False)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=1, frameon=False, fontsize=8)
    fig.tight_layout()
    fig.text(0.5, -0.03, 'Rótulos: VNS × reinícios. Benchmark: 100 execuções por linha; família densa: 50.',
             ha='center', fontsize=7.5, color='#555555')
    fig.savefig(PASTA / arquivo, dpi=200, bbox_inches='tight')
    plt.close(fig)
    ARQUIVOS_NOVOS.append(arquivo)


def main():
    por_inst, sucessos = [], []
    dados = {}
    for familia, (arq_rod, arq_con, arq_res, orcamentos) in FAMILIAS.items():
        rodadas = pd.read_csv(PASTA / arq_rod)
        construtivos = pd.read_csv(PASTA / arq_con)
        resumo = pd.read_csv(PASTA / arq_res)
        sementes = construtivos.groupby(['turmas', 'instancia'])['semente'].first().rename('semente_instancia')
        rodadas = rodadas.join(sementes, on=['turmas', 'instancia'])
        assert (rodadas['semente'] == rodadas['semente_instancia'] + rodadas['rodada']).all()
        por_inst.append(viabilidade_por_instancia(familia, rodadas))
        sucessos.append(origem_sucessos(rodadas, familia))
        dados[familia] = (construtivos, resumo)

    por_inst = gravar_csv(pd.concat(por_inst, ignore_index=True), 'viabilidade_por_instancia.csv')
    resumo_inst = resumo_por_instancia(por_inst)
    resumo_completo = pd.concat([resumo_inst, resumo_global(por_inst)], ignore_index=True)
    gravar_csv(resumo_completo, 'viabilidade_por_instancia_resumo.csv')

    # coerência com os resumos originais: a média das taxas por instância é a taxa agrupada (rodadas iguais)
    for familia, (_, resumo) in dados.items():
        r = resumo_inst[resumo_inst['familia'] == familia].merge(resumo, on=['turmas', 'orcamento'])
        assert np.allclose(r['taxa_media_instancias'], r['vns_taxa_viavel'])

    construtivos_b, resumo_b = dados['Benchmark']
    gravar_csv(tabela3(construtivos_b, resumo_b, resumo_inst[resumo_inst['familia'] == 'Benchmark']),
               'tabela3_benchmark_por_instancia.csv')

    figura_viabilidade(por_inst, 'Benchmark', ('K', 'K+1'), 'figura_benchmark_viabilidade_por_instancia.png',
                       'Execuções viáveis da VNS por instância no benchmark')
    figura_viabilidade(por_inst, 'Família densa', ('K', 'K-1'), 'figura_densa_viabilidade_por_instancia.png',
                       'Execuções viáveis da VNS por instância na família densa')

    gravar_csv(pd.concat(sucessos, ignore_index=True), 'origem_sucessos_vns.csv')

    candidatas = pd.read_csv(PASTA / 'candidatas_densa.csv')
    gravar_csv(aceitacao_candidatas(candidatas), 'aceitacao_candidatas_densa.csv')
    rejeitadas = candidatas[~candidatas['selecionada']].copy()
    rejeitadas['motivo'] = np.where(rejeitadas['k_guloso'] == rejeitadas['omega'],
                                    'guloso = ω(G) (já ótimo)', 'outro')
    gravar_csv(rejeitadas, 'candidatas_densa_rejeitadas.csv')

    figura_reinicios()

    pd.set_option('display.width', 250, 'display.max_columns', 30)
    print(resumo_completo.drop(columns=['taxas_por_instancia']).round(3).to_string(index=False))
    print(pd.concat(sucessos).round(2).to_string(index=False))
    print(aceitacao_candidatas(candidatas).round(3).to_string(index=False))
    print('\nArquivos novos em resultados/:', *ARQUIVOS_NOVOS, sep='\n  ')


if __name__ == '__main__':
    main()
