"""Medição de tempo e registro do ambiente.

`time.perf_counter()`, aquecimento descartado, R repetições, mediana. Uma única thread em todas as
bibliotecas numéricas: compara implementações, não paralelismo. Os scripts chamam `fixar_threads`
ANTES de importar o NumPy (as variáveis de ambiente só valem se lidas na carga da BLAS); o
`threadpoolctl` reforça o limite depois.
"""

import os
import platform
import subprocess
import sys
import time
from contextlib import contextmanager
from importlib import metadata

VARIAVEIS_THREADS = ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                     "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"]


def fixar_threads(n: int = 1) -> None:
    for v in VARIAVEIS_THREADS:
        os.environ[v] = str(n)


@contextmanager
def limitar_threads(n: int = 1):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=n):
        yield


def medir(fn, repeticoes: int, aquecimento: int = 1) -> dict:
    """Roda `fn()` `aquecimento` vezes sem medir e depois `repeticoes` vezes medindo.
    Devolve os tempos, a mediana e o resultado da última execução."""
    for _ in range(aquecimento):
        fn()
    tempos = []
    resultado = None
    for _ in range(repeticoes):
        t0 = time.perf_counter()
        resultado = fn()
        tempos.append(time.perf_counter() - t0)
    tempos_ord = sorted(tempos)
    meio = len(tempos_ord) // 2
    mediana = tempos_ord[meio] if len(tempos_ord) % 2 else (tempos_ord[meio - 1] + tempos_ord[meio]) / 2
    return {"tempos": tempos, "mediana": mediana, "resultado": resultado}


def cronometrar(fn):
    """Uma execução: (resultado, segundos)."""
    t0 = time.perf_counter()
    r = fn()
    return r, time.perf_counter() - t0


def _cpu() -> str:
    try:
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True, check=True).stdout.strip()
        if sys.platform.startswith("linux"):
            with open("/proc/cpuinfo") as f:
                for linha in f:
                    if linha.startswith("model name"):
                        return linha.split(":", 1)[1].strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return platform.processor() or platform.machine()


def ambiente() -> dict:
    """Processador, memória, versões e BLAS, gravados junto com os resultados."""
    from threadpoolctl import threadpool_info

    def versao(pacote):
        try:
            return metadata.version(pacote)
        except metadata.PackageNotFoundError:
            return None

    try:
        memoria = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        memoria = None

    return {
        "plataforma": platform.platform(),
        "cpu": _cpu(),
        "nucleos_logicos": os.cpu_count(),
        "memoria_bytes": memoria,
        "python": sys.version.split()[0],
        "versoes": {p: versao(p) for p in ["numpy", "scipy", "scikit-learn", "pandas",
                                           "sentence-transformers", "torch"]},
        "blas": [{k: i.get(k) for k in ("internal_api", "version", "num_threads", "filepath")}
                 for i in threadpool_info()],
        "threads_env": {v: os.environ.get(v) for v in VARIAVEIS_THREADS},
    }
