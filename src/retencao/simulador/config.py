from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml


@dataclass
class Config:
    bruto: dict

    @classmethod
    def carregar(cls, caminho: str | Path) -> "Config":
        with open(caminho, encoding="utf-8") as f:
            return cls(yaml.safe_load(f))

    def __getitem__(self, chave):
        return self.bruto[chave]

    @property
    def meses(self) -> pd.PeriodIndex:
        p = self.bruto["periodo"]
        return pd.period_range(p["inicio"], p["fim"], freq="M")

    @property
    def indice_experimento(self) -> int:
        inicio = pd.Period(self.bruto["periodo"]["experimento_inicio"], freq="M")
        return int((inicio - self.meses[0]).n)


def carregar_mercado(caminho: str | Path, meses: pd.PeriodIndex) -> pd.DataFrame:
    mercado = pd.read_csv(caminho, parse_dates=["mes"])
    mercado["mes"] = mercado["mes"].dt.to_period("M")
    mercado = mercado.set_index("mes").reindex(meses)
    if mercado.isna().any().any():
        faltando = mercado.index[mercado.isna().any(axis=1)].astype(str).tolist()
        raise ValueError(f"Dados de mercado ausentes para: {faltando[:6]}")
    return mercado
