"""alocacao.py deve ser cópia literal das funções e parâmetros do notebook."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gerar_alocacao import MODULO, conteudo_esperado  # noqa: E402


def test_alocacao_py_e_copia_literal_do_notebook():
    assert MODULO.read_text(encoding='utf-8') == conteudo_esperado(), \
        'alocacao.py divergiu do notebook; rode: python tests/gerar_alocacao.py'
