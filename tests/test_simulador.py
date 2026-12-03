import numpy as np
import pandas as pd

from retencao.simulador.motor import Simulador, rank_no_grupo


def test_rank_no_grupo():
    grupo = np.array([1, 0, 1, 0, 1])
    score = np.array([0.5, 0.9, 0.7, 0.1, 0.2])
    assert rank_no_grupo(grupo, score).tolist() == [1, 0, 0, 1, 2]


def test_reprodutivel(cfg, mercado_sintetico, tabelas):
    outra = Simulador(cfg, mercado_sintetico).executar().tabelas()
    pd.testing.assert_frame_equal(tabelas["movimentacoes"], outra["movimentacoes"])


def test_chaves_unicas(tabelas):
    assert tabelas["clientes"]["cliente_id"].is_unique
    assert tabelas["movimentacoes"]["movimentacao_id"].is_unique
    assert tabelas["acoes_retencao"]["acao_id"].is_unique
    assert not tabelas["posicoes_mensais"].duplicated(["cliente_id", "mes", "classe"]).any()


def test_saldos_e_valores_nao_negativos(tabelas):
    assert (tabelas["posicoes_mensais"]["saldo"] >= 0).all()
    assert (tabelas["movimentacoes"]["valor"] >= 0).all()
    assert (tabelas["receitas_mensais"]["receita"] >= 0).all()


def test_sem_posicao_depois_do_encerramento(tabelas):
    enc = tabelas["encerramentos"].assign(mes_enc=lambda d: pd.to_datetime(d["data_encerramento"]).dt.to_period("M"))
    pos = tabelas["posicoes_mensais"].merge(enc[["cliente_id", "mes_enc"]], on="cliente_id")
    pos["mes"] = pd.to_datetime(pos["mes"]).dt.to_period("M")
    assert (pos["mes"] < pos["mes_enc"]).all()


def test_cliente_encerra_uma_vez(tabelas):
    assert tabelas["encerramentos"]["cliente_id"].is_unique


def test_todo_cliente_tem_vinculo(tabelas):
    assert set(tabelas["clientes"]["cliente_id"]) == set(tabelas["vinculos"]["cliente_id"])


def test_vinculos_sem_sobreposicao(tabelas):
    v = tabelas["vinculos"].sort_values(["cliente_id", "data_inicio"])
    proximo_inicio = v.groupby("cliente_id")["data_inicio"].shift(-1)
    sobrepoe = v["data_fim"].notna() & proximo_inicio.notna() & (proximo_inicio < v["data_fim"])
    assert not sobrepoe.any()


def test_experimento_balanceado(tabelas):
    contagem = tabelas["experimento"]["braco"].value_counts()
    assert set(contagem.index) == {"controle", "ligacao", "revisao_carteira", "isencao_taxa"}
    assert contagem.max() / contagem.min() < 1.35


def test_experimento_sem_acao_de_rotina(tabelas):
    exp = tabelas["experimento"]
    inicio = pd.to_datetime(exp["data_sorteio"].iloc[0]).to_period("M")
    rotina = tabelas["acoes_retencao"].query("origem == 'rotina'").copy()
    rotina["mes"] = pd.to_datetime(rotina["data"]).dt.to_period("M")
    janela = rotina[(rotina["mes"] >= inicio) & (rotina["mes"] <= inicio + 6)]
    assert not janela["cliente_id"].isin(exp["cliente_id"]).any()


def test_gabarito_separado(tabelas):
    publicas = [n for n in tabelas if not n.startswith("g_")]
    for nome in publicas:
        assert not {"satisfacao", "mu", "qualidade", "tipo_real"} & set(tabelas[nome].columns)
