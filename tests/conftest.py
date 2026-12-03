import copy

import numpy as np
import pandas as pd
import pytest

from retencao.simulador.config import Config
from retencao.simulador.motor import Simulador


@pytest.fixture(scope="session")
def cfg():
    base = Config.carregar("config/simulacao.yaml")
    bruto = copy.deepcopy(base.bruto)
    bruto["periodo"] = {"inicio": "2022-01", "fim": "2023-12", "experimento_inicio": "2023-06"}
    bruto["escala"].update({"clientes_iniciais": 1500, "novos_clientes_mes": 30, "assessores_iniciais": 8})
    return Config(bruto)


@pytest.fixture(scope="session")
def mercado_sintetico(cfg):
    rng = np.random.default_rng(0)
    meses = cfg.meses
    selic = np.linspace(0.09, 0.1375, len(meses))
    ibov = rng.normal(0.005, 0.06, len(meses))
    return pd.DataFrame({
        "cdi_mes": (1 + selic) ** (1 / 12) - 1,
        "ipca_mes": rng.normal(0.004, 0.002, len(meses)),
        "selic_meta_aa": selic,
        "ibov_fechamento": 100_000 * np.cumprod(1 + ibov),
        "ibov_retorno": ibov,
    }, index=meses)


@pytest.fixture(scope="session")
def tabelas(cfg, mercado_sintetico):
    return Simulador(cfg, mercado_sintetico).executar().tabelas()
