"""src/scratch/ é o objeto da comparação: não pode importar o scikit-learn."""

import ast
import subprocess
import sys
from pathlib import Path

SCRATCH = Path(__file__).resolve().parents[1] / "src" / "scratch"


def test_nenhum_import_de_sklearn_no_codigo():
    for arq in SCRATCH.glob("*.py"):
        for no in ast.walk(ast.parse(arq.read_text(encoding="utf-8"))):
            nomes = []
            if isinstance(no, ast.Import):
                nomes = [a.name for a in no.names]
            elif isinstance(no, ast.ImportFrom) and no.module:
                nomes = [no.module]
            assert not any(n.split(".")[0] == "sklearn" for n in nomes), f"{arq.name} importa {nomes}"


def test_importar_scratch_nao_carrega_sklearn():
    codigo = "import sys, scratch; print('sklearn' in sys.modules)"
    saida = subprocess.run([sys.executable, "-c", codigo], capture_output=True, text=True, check=True,
                           cwd=SCRATCH.parent).stdout.strip()
    assert saida == "False"
