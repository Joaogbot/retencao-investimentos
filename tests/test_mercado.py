import pandas as pd

from retencao.mercado import ingestao


class RespostaFalsa:
    def __init__(self, dados):
        self.dados = dados

    def raise_for_status(self):
        pass

    def json(self):
        return self.dados


def test_buscar_sgs_converte_datas_e_valores(monkeypatch):
    dados = [{"data": "01/01/2024", "valor": "0.97"}, {"data": "01/02/2024", "valor": "0.80"}]
    monkeypatch.setattr(ingestao.requests, "get", lambda *a, **k: RespostaFalsa(dados))
    serie = ingestao.buscar_sgs(4391, "2024-01-01", "2024-02-29")
    assert serie.index[0] == pd.Timestamp("2024-01-01")
    assert serie.tolist() == [0.97, 0.80]


def test_montar_mercado_mensal(monkeypatch):
    def sgs(codigo, inicio, fim):
        datas = pd.date_range("2024-01-01", "2024-03-31", freq="D")
        valor = {4391: 1.0, 433: 0.4, 432: 11.25}[codigo]
        return pd.Series(valor, index=datas)

    ibov = pd.Series([100.0, 110.0, 99.0, 108.9],
                     index=pd.to_datetime(["2023-12-28", "2024-01-31", "2024-02-29", "2024-03-28"]))
    monkeypatch.setattr(ingestao, "buscar_sgs", sgs)
    monkeypatch.setattr(ingestao, "buscar_ibovespa", lambda inicio, fim: ibov)

    mensal = ingestao.montar_mercado_mensal("2024-01", "2024-03")
    assert len(mensal) == 3
    assert mensal["cdi_mes"].iloc[0] == 0.01
    assert round(mensal["selic_meta_aa"].iloc[0], 4) == 0.1125
    assert [round(x, 4) for x in mensal["ibov_retorno"]] == [0.1, -0.1, 0.1]
