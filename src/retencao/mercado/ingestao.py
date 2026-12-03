import argparse
from pathlib import Path

import pandas as pd
import requests

SGS_URL = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.{codigo}/dados"

SERIES_SGS = {
    "cdi_mes": 4391,
    "ipca_mes": 433,
    "selic_meta": 432,
}


def buscar_sgs(codigo: int, inicio: str, fim: str) -> pd.Series:
    params = {
        "formato": "json",
        "dataInicial": pd.Timestamp(inicio).strftime("%d/%m/%Y"),
        "dataFinal": pd.Timestamp(fim).strftime("%d/%m/%Y"),
    }
    resposta = requests.get(SGS_URL.format(codigo=codigo), params=params, timeout=60)
    resposta.raise_for_status()
    df = pd.DataFrame(resposta.json())
    df["data"] = pd.to_datetime(df["data"], format="%d/%m/%Y")
    df["valor"] = pd.to_numeric(df["valor"])
    return df.set_index("data")["valor"]


def buscar_ibovespa(inicio: str, fim: str) -> pd.Series:
    import yfinance as yf

    fim_exclusivo = (pd.Timestamp(fim) + pd.offsets.MonthBegin(1)).strftime("%Y-%m-%d")
    dados = yf.download("^BVSP", start=inicio, end=fim_exclusivo, interval="1d",
                        auto_adjust=False, progress=False)
    fechamento = dados["Close"]
    if isinstance(fechamento, pd.DataFrame):
        fechamento = fechamento.iloc[:, 0]
    return fechamento.dropna()


def montar_mercado_mensal(inicio: str, fim: str) -> pd.DataFrame:
    inicio_ts = pd.Timestamp(inicio)
    fim_ts = pd.Timestamp(fim) + pd.offsets.MonthEnd(0)
    inicio_ibov = (inicio_ts - pd.DateOffset(months=1)).strftime("%Y-%m-%d")

    cdi = buscar_sgs(SERIES_SGS["cdi_mes"], inicio_ts, fim_ts)
    ipca = buscar_sgs(SERIES_SGS["ipca_mes"], inicio_ts, fim_ts)
    selic = buscar_sgs(SERIES_SGS["selic_meta"], inicio_ts, fim_ts)
    ibov = buscar_ibovespa(inicio_ibov, fim_ts.strftime("%Y-%m"))

    mensal = pd.DataFrame({
        "cdi_mes": cdi.groupby(cdi.index.to_period("M")).last() / 100,
        "ipca_mes": ipca.groupby(ipca.index.to_period("M")).last() / 100,
        "selic_meta_aa": selic.groupby(selic.index.to_period("M")).last() / 100,
    })
    ibov_mensal = ibov.groupby(ibov.index.to_period("M")).last()
    mensal["ibov_fechamento"] = ibov_mensal
    mensal["ibov_retorno"] = ibov_mensal.pct_change().reindex(mensal.index)

    periodos = pd.period_range(inicio_ts, fim_ts, freq="M")
    mensal = mensal.reindex(periodos)
    faltantes = mensal.columns[mensal.isna().any()].tolist()
    if faltantes:
        raise ValueError(f"Séries incompletas no período: {faltantes}")

    mensal.index.name = "mes"
    mensal = mensal.reset_index()
    mensal["mes"] = mensal["mes"].dt.to_timestamp()
    return mensal


def main(argv=None):
    parser = argparse.ArgumentParser(description="Baixa CDI, IPCA, Selic e Ibovespa mensais")
    parser.add_argument("--inicio", default="2020-01")
    parser.add_argument("--fim", default="2026-11")
    parser.add_argument("--saida", default="data/mercado/mercado_mensal.csv")
    args = parser.parse_args(argv)

    mensal = montar_mercado_mensal(args.inicio, args.fim)
    saida = Path(args.saida)
    saida.parent.mkdir(parents=True, exist_ok=True)
    mensal.to_csv(saida, index=False)
    print(f"{len(mensal)} meses salvos em {saida}")


if __name__ == "__main__":
    main()
