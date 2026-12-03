from collections import defaultdict

import numpy as np
import pandas as pd

from . import entidades as ent

ATIVO, SAINDO, ENCERRADO = 0, 1, 2
TIPOS_SAIDA = np.array(["nenhuma", "concorrente", "parcial", "liquidez", "sucessao", "acompanhou_assessor"])
CONC, PARC, LIQ, SUC, ASSES = 1, 2, 3, 4, 5
ACOES = np.array(["controle", "ligacao", "revisao_carteira", "isencao_taxa"])
LIGACAO, REVISAO, ISENCAO = 1, 2, 3
CATEGORIAS_RECLAMACAO = np.array(["operacional", "rentabilidade", "atendimento", "taxas"])
CANAIS_CONTATO = np.array(["reuniao", "ligacao", "whatsapp", "email"])


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def rank_no_grupo(grupo, score):
    ordem = np.lexsort((-score, grupo))
    g = grupo[ordem]
    inicio = np.r_[True, g[1:] != g[:-1]]
    posicao = np.arange(len(g))
    base = np.maximum.accumulate(np.where(inicio, posicao, 0))
    rank = np.empty(len(g), dtype=int)
    rank[ordem] = posicao - base
    return rank


class Simulador:
    def __init__(self, cfg, mercado: pd.DataFrame):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg["semente"])
        self.meses = cfg.meses
        self.T = len(self.meses)
        self.t_exp = cfg.indice_experimento
        self.mercado = mercado.reset_index(drop=True)
        self.log = defaultdict(list)

        esc = cfg["escala"]
        self.N = esc["clientes_iniciais"] + esc["novos_clientes_mes"] * self.T * 2
        self.A = esc["assessores_iniciais"] + self.T + 5
        self._alocar_estado()

    def _alocar_estado(self):
        N, A = self.N, self.A
        self.n = 0
        self.c = {
            "idade0": np.zeros(N), "mes_criacao": np.zeros(N, int), "abertura": np.zeros(N, "datetime64[D]"),
            "perfil": np.zeros(N, int), "canal": np.zeros(N, int), "regiao": np.zeros(N, int),
            "saldos": np.zeros((N, 4)), "alvo": np.zeros((N, 4)), "mu": np.zeros(N),
            "sens_preco": np.zeros(N), "sens_contato": np.zeros(N), "passivo": np.zeros(N, bool),
            "alpha_mm": np.zeros(N), "alpha_rv": np.zeros(N),
            "assessor": np.full(N, -1), "vinc_inicio": np.zeros(N, "datetime64[D]"),
            "S": np.zeros(N), "ema": np.zeros(N), "msc": np.zeros(N), "mdr": np.full(N, 99.0),
            "ult_recl": np.full(N, -1), "saidas_rec": np.zeros(N), "logins_ant": np.zeros(N),
            "oferta": np.zeros(N, int), "alerta": np.zeros(N, int), "isencao": np.zeros(N, int),
            "bloqueio_exp": np.full(N, -1), "estado": np.full(N, -1), "tipo": np.zeros(N, int),
            "transf_rest": np.zeros(N, int), "transf_valor": np.zeros(N), "mes_decisao": np.full(N, -1),
        }
        self.a = {
            "qualidade": np.zeros(A), "capacidade": np.zeros(A, int), "regiao": np.zeros(A, int),
            "entrada": np.zeros(A, "datetime64[D]"), "saida": np.full(A, np.datetime64("NaT", "D"), "datetime64[D]"),
            "ativo": np.zeros(A, bool),
        }
        self.na = 0
        self.acao_seq = 0

    def _datas(self, t, k):
        inicio = np.datetime64(self.meses[t].start_time.date(), "D")
        return inicio + self.rng.integers(0, 28, size=k).astype("timedelta64[D]")

    def _registrar(self, tabela, **colunas):
        tamanho = len(next(iter(colunas.values())))
        if tamanho:
            self.log[tabela].append({k: np.asarray(v) for k, v in colunas.items()})

    def _contratar(self, k, entrada):
        dados = ent.gerar_assessores(self.rng, k, self.cfg["assessores"], 0)
        idx = np.arange(self.na, self.na + k)
        for chave in ("qualidade", "capacidade", "regiao"):
            self.a[chave][idx] = dados[chave]
        self.a["entrada"][idx] = entrada
        self.a["ativo"][idx] = True
        self.na += k
        return idx

    def _carga(self):
        estado = self.c["estado"][: self.n]
        assessor = self.c["assessor"][: self.n]
        ativos = (estado >= 0) & (estado != ENCERRADO) & (assessor >= 0)
        return np.bincount(assessor[ativos], minlength=self.A)

    def _escolher_assessor(self, regioes, excluir=None):
        disponiveis = np.where(self.a["ativo"][: self.na])[0]
        if excluir is not None:
            disponiveis = disponiveis[~np.isin(disponiveis, excluir)]
        carga = self._carga()[disponiveis].astype(float)
        escolhidos = np.empty(len(regioes), int)
        for i, r in enumerate(regioes):
            mesma = self.a["regiao"][disponiveis] == r
            peso = 1.0 / (1.0 + carga / 250.0) * np.where(mesma, 4.0, 1.0)
            j = self.rng.choice(len(disponiveis), p=peso / peso.sum())
            escolhidos[i] = disponiveis[j]
            carga[j] += 1
        return escolhidos

    def _criar_clientes(self, k, t, iniciais=False):
        cfg_cli = self.cfg["clientes"]
        idx = np.arange(self.n, self.n + k)
        if iniciais:
            meses_antes = self.rng.integers(1, 121, size=k)
            abertura = np.array([np.datetime64((self.meses[0] - int(m)).start_time.date(), "D") for m in meses_antes])
            abertura = abertura + self.rng.integers(0, 28, size=k).astype("timedelta64[D]")
        else:
            abertura = self._datas(t, k)
        dados = ent.gerar_clientes(self.rng, k, cfg_cli, t)
        if iniciais:
            dados["idade"] = np.clip(dados["idade"] + meses_antes / 12, cfg_cli["idade_min"], cfg_cli["idade_max"] + 5)

        c = self.c
        c["idade0"][idx] = dados["idade"]
        c["mes_criacao"][idx] = t
        c["abertura"][idx] = abertura
        for chave in ("perfil", "canal", "regiao", "mu", "sens_preco", "sens_contato", "passivo"):
            c[chave][idx] = dados[chave]
        c["saldos"][idx] = dados["saldos"]
        c["alvo"][idx] = dados["alocacao_alvo"]
        c["alpha_mm"][idx] = self.rng.normal(0, 0.0015, size=k)
        c["alpha_rv"][idx] = self.rng.normal(0, 0.0025, size=k)
        c["S"][idx] = dados["mu"] + self.rng.normal(0, 0.3, size=k)
        c["msc"][idx] = self.rng.integers(0, 4, size=k) if iniciais else 0
        c["estado"][idx] = ATIVO
        self.n += k

        assessores = self._escolher_assessor(dados["regiao"])
        c["assessor"][idx] = assessores
        c["vinc_inicio"][idx] = np.maximum(abertura, self.a["entrada"][assessores])

        if not iniciais:
            self._registrar("movimentacoes", cliente_id=idx, data=abertura,
                            tipo=np.full(k, "aporte_inicial"), valor=dados["saldos"].sum(axis=1))
        return idx

    def _fechar_vinculos(self, idx, data, motivo):
        c = self.c
        self._registrar("vinculos", cliente_id=idx, assessor_id=c["assessor"][idx],
                        data_inicio=c["vinc_inicio"][idx], data_fim=np.broadcast_to(data, len(idx)),
                        motivo_fim=np.full(len(idx), motivo))

    def _movimentar_assessores(self, t):
        cfg = self.cfg["assessores"]
        c = self.c
        ativos = np.where(self.a["ativo"][: self.na])[0]
        saem = ativos[self.rng.random(len(ativos)) < cfg["prob_saida_mes"] * (0.6 + 0.8 * self.a["qualidade"][ativos])]
        for a_id in saem:
            data = self._datas(t, 1)[0]
            self.a["ativo"][a_id] = False
            self.a["saida"][a_id] = data
            carteira = np.where((c["assessor"][: self.n] == a_id) & (c["estado"][: self.n] == ATIVO))[0]
            tempo = (data - c["vinc_inicio"][carteira]).astype(int) / 30.0
            p = cfg["prob_cliente_acompanhar"] * (0.5 + np.minimum(tempo, 60) / 60) * (0.5 + self.a["qualidade"][a_id])
            acompanham = carteira[self.rng.random(len(carteira)) < np.clip(p, 0, 0.95)]
            self._iniciar_saida(acompanham, t, ASSES)

            ficam = np.setdiff1d(np.where((c["assessor"][: self.n] == a_id) & (c["estado"][: self.n] >= 0)
                                          & (c["estado"][: self.n] != ENCERRADO))[0], acompanham)
            if self.a["ativo"][: self.na].sum() == 0:
                self._contratar(1, data)
            todos = np.concatenate([acompanham, ficam])
            self._fechar_vinculos(todos, data, "saida_assessor")
            novos = self._escolher_assessor(c["regiao"][todos])
            c["assessor"][todos] = novos
            c["vinc_inicio"][todos] = data
            c["S"][ficam] -= self.cfg["satisfacao"]["choque_troca_assessor"] * self.rng.uniform(0.5, 1.5, len(ficam))
            c["msc"][ficam] += 2

        alvo = self.cfg["escala"]["assessores_iniciais"]
        faltam = alvo - self.a["ativo"][: self.na].sum()
        if faltam > 0:
            k = int((self.rng.random(faltam) < cfg["prob_contratacao_mes"]).sum())
            if k:
                self._contratar(k, self._datas(t, 1)[0])

    def _retornos(self, t, idx):
        m = self.mercado.iloc[t]
        anterior = self.mercado.iloc[t - 1]["selic_meta_aa"] if t > 0 else m["selic_meta_aa"]
        d_selic = m["selic_meta_aa"] - anterior
        rng, k, c = self.rng, len(idx), self.c

        r_pos = m["cdi_mes"] + rng.normal(0, 0.0003, k)
        r_inf = m["ipca_mes"] + 0.0045 - 4.5 * d_selic + rng.normal(0, 0.004) + rng.normal(0, 0.001, k)
        r_mm = (m["cdi_mes"] + 0.3 * (m["ibov_retorno"] - m["cdi_mes"]) + rng.normal(0, 0.006)
                + c["alpha_mm"][idx] + rng.normal(0, 0.004, k))
        r_rv = m["ibov_retorno"] + c["alpha_rv"][idx] + rng.normal(0, 0.03, k)
        retornos = np.clip(np.stack([r_pos, r_inf, r_mm, r_rv], axis=1), -0.6, 0.6)

        saldos = c["saldos"][idx]
        total_antes = saldos.sum(axis=1)
        c["saldos"][idx] = saldos * (1 + retornos)
        r_carteira = np.where(total_antes > 0, (c["saldos"][idx].sum(axis=1) - total_antes) / np.maximum(total_antes, 1), 0)
        excesso = r_carteira - m["cdi_mes"]
        c["ema"][idx] = 0.75 * c["ema"][idx] + 0.25 * excesso

    def _fluxos(self, t, idx):
        c, rng, m = self.c, self.rng, self.mercado.iloc[t]
        pat = c["saldos"][idx].sum(axis=1)
        S = c["S"][idx]

        p_aporte = sigmoid(-1.7 + 0.6 * S - 0.4 * c["passivo"][idx])
        aporta = rng.random(len(idx)) < p_aporte
        valor = np.clip(pat * rng.lognormal(np.log(0.018), 0.8, len(idx)), 300, None) * aporta
        c["saldos"][idx] += valor[:, None] * c["alvo"][idx]

        p_resgate = sigmoid(-3.1 - 0.35 * S + 60 * max(0.0, m["ipca_mes"] - 0.004))
        resgata = rng.random(len(idx)) < p_resgate
        frac = rng.beta(1.5, 10, len(idx)) * resgata
        c["saldos"][idx] *= (1 - frac)[:, None]

        c["saidas_rec"][idx] = 0.6 * c["saidas_rec"][idx] + 0.4 * frac
        datas = self._datas(t, len(idx))
        self._registrar("movimentacoes", cliente_id=idx[aporta], data=datas[aporta],
                        tipo=np.full(aporta.sum(), "aporte"), valor=valor[aporta])
        self._registrar("movimentacoes", cliente_id=idx[resgata], data=datas[resgata],
                        tipo=np.full(resgata.sum(), "resgate"), valor=(frac * pat)[resgata])

    def _iniciar_saida(self, idx, t, tipo):
        if not len(idx):
            return
        c, rng = self.c, self.rng
        k = len(idx)
        c["estado"][idx] = SAINDO
        c["tipo"][idx] = tipo
        c["mes_decisao"][idx] = t
        pat = c["saldos"][idx].sum(axis=1)
        faixas = {CONC: (1, 4), PARC: (1, 2), LIQ: (1, 2), SUC: (2, 4), ASSES: (1, 2)}
        lo, hi = faixas[tipo]
        c["transf_rest"][idx] = rng.integers(lo, hi + 1, size=k)
        fracao = rng.uniform(0.3, 0.7, size=k) if tipo == PARC else np.ones(k)
        c["transf_valor"][idx] = pat * fracao / c["transf_rest"][idx]
        self._registrar("g_saidas", cliente_id=idx, mes_decisao=np.full(k, t), tipo_real=TIPOS_SAIDA[np.full(k, tipo)])

    def _transferir(self, t, idx):
        if not len(idx):
            return
        c = self.c
        pat = c["saldos"][idx].sum(axis=1)
        ultimo = c["transf_rest"][idx] <= 1
        tipo = c["tipo"][idx]
        valor = np.where(ultimo & (tipo != PARC), pat, np.minimum(c["transf_valor"][idx], pat))
        proporcao = np.where(pat > 0, valor / np.maximum(pat, 1e-9), 0)
        c["saldos"][idx] *= (1 - proporcao)[:, None]
        c["saidas_rec"][idx] = 0.6 * c["saidas_rec"][idx] + 0.4 * proporcao
        rotulo = np.where(tipo == LIQ, "resgate", np.where(tipo == SUC, "transferencia_inventario", "transferencia_saida"))
        self._registrar("movimentacoes", cliente_id=idx, data=self._datas(t, len(idx)), tipo=rotulo, valor=valor)

        c["transf_rest"][idx] -= 1
        terminou = idx[c["transf_rest"][idx] <= 0]
        parcial = terminou[c["tipo"][terminou] == PARC]
        c["estado"][parcial] = ATIVO
        c["tipo"][parcial] = 0
        encerra = terminou[c["tipo"][terminou] != PARC]
        self._encerrar(t, encerra)

    def _encerrar(self, t, idx):
        if not len(idx):
            return
        c, rng, k = self.c, self.rng, len(idx)
        datas = self._datas(t, k)
        c["estado"][idx] = ENCERRADO
        c["saldos"][idx] = 0
        tipo = c["tipo"][idx]

        motivo = np.full(k, None, dtype=object)
        concorr = tipo == CONC
        candidatos = np.stack([
            np.where(c["ema"][idx] < -0.004, 3.0, 0.4),
            np.where(c["sens_preco"][idx] > 1.2, 2.5, 0.5),
            np.where(c["msc"][idx] > 4, 2.5, 0.4),
            np.full(k, 1.0),
        ], axis=1)
        candidatos /= candidatos.sum(axis=1, keepdims=True)
        escolha = (rng.random(k)[:, None] > candidatos.cumsum(axis=1)).sum(axis=1)
        nomes = np.array(["rentabilidade", "taxas", "atendimento", "migracao_outra_instituicao"])
        motivo[concorr] = nomes[escolha[concorr]]
        motivo[tipo == ASSES] = "acompanhou_assessor"
        motivo[tipo == LIQ] = "necessidade_de_recursos"
        motivo[tipo == SUC] = "falecimento_titular"

        trocado = rng.random(k) < 0.12
        motivo[trocado] = rng.choice(np.r_[nomes, ["necessidade_de_recursos"]], size=trocado.sum())
        omitido = rng.random(k) < np.select([tipo == SUC, tipo == CONC], [0.05, 0.45], 0.3)
        motivo[omitido] = None

        self._registrar("encerramentos", cliente_id=idx, data_encerramento=datas, motivo_declarado=motivo)
        self._fechar_vinculos(idx, datas, "encerramento")

    def _ofertas_e_reclamacoes(self, t, idx):
        c, rng, m = self.c, self.rng, self.mercado.iloc[t]
        pat = c["saldos"][idx].sum(axis=1)
        mult = np.select([pat > 3e6, pat > 3e5], [1.8, 1.3], 0.7)
        p_oferta = 0.012 * mult * (1 + 3 * max(0.0, m["selic_meta_aa"] - 0.09))
        nova = (rng.random(len(idx)) < p_oferta) & (c["oferta"][idx] == 0)
        c["oferta"][idx] = np.where(nova, 3, np.maximum(c["oferta"][idx] - 1, 0))
        c["alerta"][idx] = np.maximum(c["alerta"][idx] - 1, 0)
        c["isencao"][idx] = np.maximum(c["isencao"][idx] - 1, 0)

        S, msc = c["S"][idx], c["msc"][idx]
        taxa = 0.004 + 0.025 * sigmoid(-1.5 * S) + 0.01 * (msc > 6)
        reclama = rng.random(len(idx)) < taxa
        pesos = np.stack([
            np.ones(len(idx)),
            np.where(c["ema"][idx] < -0.003, 3.0, 0.3),
            np.where(msc > 4, 2.0, 0.4),
            np.where(c["sens_preco"][idx] > 1.2, 1.5, 0.3),
        ], axis=1)
        pesos /= pesos.sum(axis=1, keepdims=True)
        categoria = (rng.random(len(idx))[:, None] > pesos.cumsum(axis=1)).sum(axis=1)

        quem = idx[reclama]
        c["mdr"][idx] += 1
        c["mdr"][quem] = 0
        c["ult_recl"][quem] = categoria[reclama]
        datas = self._datas(t, len(quem))
        self._registrar("reclamacoes", cliente_id=quem, data=datas, categoria=CATEGORIAS_RECLAMACAO[categoria[reclama]],
                        canal=rng.choice(["app", "telefone", "email", "ouvidoria"], size=len(quem), p=[0.45, 0.3, 0.2, 0.05]))
        self._registrar("interacoes", cliente_id=quem, assessor_id=c["assessor"][quem], data=datas,
                        canal=rng.choice(CANAIS_CONTATO[1:], size=len(quem)), iniciativa=np.full(len(quem), "cliente"))
        return reclama

    def _contatos(self, t, idx):
        c, rng = self.c, self.rng
        pat = c["saldos"][idx].sum(axis=1)
        assessor = c["assessor"][idx]
        prioridade = (0.6 * np.log10(np.maximum(pat, 1000)) + 1.5 * (c["mdr"][idx] == 0)
                      + 0.15 * np.minimum(c["msc"][idx], 12) + 1.0 * (c["estado"][idx] == SAINDO)
                      + rng.gumbel(0, 0.6, len(idx)))
        rank = rank_no_grupo(assessor, prioridade)
        capacidade = self.a["capacidade"][assessor] * (0.6 + 0.6 * self.a["qualidade"][assessor])
        contato = rank < capacidade

        quem = idx[contato]
        self._registrar("interacoes", cliente_id=quem, assessor_id=assessor[contato], data=self._datas(t, len(quem)),
                        canal=rng.choice(CANAIS_CONTATO, size=len(quem), p=[0.25, 0.35, 0.3, 0.1]),
                        iniciativa=np.full(len(quem), "assessor"))
        efeito = self.cfg["satisfacao"]["peso_contato"] * c["sens_contato"][idx] * (0.4 + self.a["qualidade"][assessor])
        c["msc"][idx] = np.where(contato, 0, c["msc"][idx] + 1)
        return efeito * contato

    def _aplicar_acoes(self, t, idx, acao, origem):
        if not len(idx):
            return np.zeros(0)
        c, rng = self.c, self.rng
        k = len(idx)
        S, msc, ema = c["S"][idx], c["msc"][idx], c["ema"][idx]
        sens_rent = ent.SENSIBILIDADE_RENTABILIDADE[c["perfil"][idx]]
        delta = np.zeros(k)

        lig = acao == LIGACAO
        dorminhoco = lig & c["passivo"][idx] & (S > 0.3)
        delta[lig] = 0.22 * c["sens_contato"][idx][lig] * (1 + 0.12 * np.minimum(msc[lig], 12))
        delta[dorminhoco] = -0.45
        c["alerta"][idx[dorminhoco]] = 3
        c["msc"][idx[lig]] = 0

        rev = acao == REVISAO
        delta[rev] = np.minimum(0.12 + 60 * np.maximum(0, -ema[rev]) * sens_rent[rev], 1.0)
        alvo_rev = idx[rev]
        pat_rev = c["saldos"][alvo_rev].sum(axis=1)
        c["saldos"][alvo_rev] = pat_rev[:, None] * c["alvo"][alvo_rev]
        c["ema"][alvo_rev] *= 0.5
        c["alpha_mm"][alvo_rev] = np.maximum(c["alpha_mm"][alvo_rev], 0)
        c["msc"][alvo_rev] = 0

        ise = acao == ISENCAO
        com_oferta = c["oferta"][idx] > 0
        delta[ise] = 0.1 * c["sens_preco"][idx][ise] + np.where(com_oferta[ise], 0.9 * c["sens_preco"][idx][ise], 0)
        anula = ise & com_oferta & (rng.random(k) < 0.6)
        c["oferta"][idx[anula]] = 0
        c["isencao"][idx[ise]] = self.cfg["retencao"]["duracao_isencao_meses"]

        saindo = (c["estado"][idx] == SAINDO) & np.isin(c["tipo"][idx], [CONC, PARC])
        p_rev = np.select([lig, rev, ise], [0.08, 0.15, 0.12 + 0.12 * np.minimum(c["sens_preco"][idx], 2)], 0)
        reverte = saindo & (rng.random(k) < p_rev) & ~dorminhoco
        revertidos = idx[reverte]
        c["estado"][revertidos] = ATIVO
        c["tipo"][revertidos] = 0
        c["transf_rest"][revertidos] = 0
        delta[reverte] += 0.4

        custos = self.cfg["retencao"]["custo"]
        custo = np.select([lig, rev, ise], [custos["ligacao"], custos["revisao_carteira"], custos["isencao_taxa"]], 0)
        ids = np.arange(self.acao_seq, self.acao_seq + k)
        self.acao_seq += k
        datas = self._datas(t, k)
        self._registrar("acoes_retencao", acao_id=ids, cliente_id=idx, assessor_id=c["assessor"][idx], data=datas,
                        acao=ACOES[acao], origem=np.full(k, origem), custo=custo)
        self._registrar("g_efeitos", acao_id=ids, cliente_id=idx, efeito_satisfacao=delta, revertida=reverte,
                        dorminhoco=dorminhoco)
        return delta

    def _acoes_retencao(self, t, idx):
        c, rng = self.c, self.rng
        delta = np.zeros(len(idx))
        pat = c["saldos"][idx].sum(axis=1)
        visivel_saida = (c["estado"][idx] == SAINDO) & np.isin(c["tipo"][idx], [CONC, PARC])
        risco = (20 * c["saidas_rec"][idx] + 1.2 * (c["mdr"][idx] <= 1) + 0.8 * (c["logins_ant"][idx] < 1)
                 + 0.1 * np.minimum(c["msc"][idx], 12) + 0.3 * np.log10(np.maximum(pat, 1000)) - 4)
        p = sigmoid(risco)
        p = np.clip(p * self.cfg["retencao"]["taxa_acao_rotina"] / p.mean(), 0, 0.9)
        p = np.where(visivel_saida, np.maximum(p, 0.45), p)
        p[c["bloqueio_exp"][idx] >= t] = 0
        escolhidos = rng.random(len(idx)) < p

        if t == self.t_exp:
            elegiveis = (c["estado"][idx] == ATIVO) & ~escolhidos
            coorte = elegiveis & (rng.random(len(idx)) < self.cfg["retencao"]["experimento_fracao_elegivel"])
            pos = np.where(coorte)[0]
            braco = rng.integers(0, 4, size=len(pos))
            c["bloqueio_exp"][idx[pos]] = t + 6
            self._registrar("experimento", cliente_id=idx[pos], data_sorteio=np.full(len(pos), self._datas(t, 1)[0]),
                            braco=ACOES[braco])
            tratados = braco > 0
            delta[pos[tratados]] = self._aplicar_acoes(t, idx[pos[tratados]], braco[tratados], "experimento")

        pos = np.where(escolhidos)[0]
        recl_taxa = c["ult_recl"][idx[pos]] == 3
        perf_ruim = c["ema"][idx[pos]] < -0.003
        pesos = np.stack([
            np.full(len(pos), 1.0),
            np.where(perf_ruim, 1.5, 0.4),
            np.where(recl_taxa | (pat[pos] > 1e6), 1.2, 0.25),
        ], axis=1)
        pesos /= pesos.sum(axis=1, keepdims=True)
        acao = 1 + (rng.random(len(pos))[:, None] > pesos.cumsum(axis=1)).sum(axis=1)
        delta[pos] += self._aplicar_acoes(t, idx[pos], acao, "rotina")
        return delta

    def _atualizar_satisfacao(self, idx, efeito_contato, reclamou, delta_acoes):
        c, cfg = self.c, self.cfg["satisfacao"]
        sens_rent = ent.SENSIBILIDADE_RENTABILIDADE[c["perfil"][idx]]
        rho = cfg["persistencia"]
        c["S"][idx] = (rho * c["S"][idx] + (1 - rho) * c["mu"][idx]
                       + cfg["peso_rentabilidade"] * sens_rent * c["ema"][idx]
                       + efeito_contato
                       - cfg["peso_meses_sem_contato"] * np.minimum(c["msc"][idx], 12) * (1 - 0.6 * c["passivo"][idx])
                       - cfg["peso_reclamacao"] * reclamou
                       + delta_acoes
                       + self.rng.normal(0, cfg["ruido"], len(idx)))

    def _decidir_saidas(self, t, idx):
        c, rng, cfg, m = self.c, self.rng, self.cfg["churn"], self.mercado.iloc[t]
        S = c["S"][idx]
        idade = c["idade0"][idx] + (t - c["mes_criacao"][idx]) / 12
        pat = c["saldos"][idx].sum(axis=1)
        p_conc = sigmoid(cfg["base_concorrente"] - cfg["sensibilidade_satisfacao"] * S
                         + cfg["efeito_oferta_concorrente"] * c["sens_preco"][idx] * (c["oferta"][idx] > 0)
                         + 0.8 * (c["alerta"][idx] > 0) + 0.25 * (pat > 3e6))
        p_liq = sigmoid(cfg["base_liquidez"] + 60 * max(0.0, m["ipca_mes"] - 0.004) + 0.5 * (pat < 50_000) - 0.2 * S)
        p_suc = sigmoid(cfg["base_sucessao"] + 0.085 * (idade - 40))

        u = rng.random(len(idx))
        conc = u < p_conc
        liq = (u >= p_conc) & (u < p_conc + p_liq)
        suc = (u >= p_conc + p_liq) & (u < p_conc + p_liq + p_suc)
        parcial = conc & (rng.random(len(idx)) < 0.3)
        self._iniciar_saida(idx[conc & ~parcial], t, CONC)
        self._iniciar_saida(idx[parcial], t, PARC)
        self._iniciar_saida(idx[liq], t, LIQ)
        self._iniciar_saida(idx[suc], t, SUC)

    def _observaveis(self, t, idx):
        c, rng = self.c, self.rng
        idade = c["idade0"][idx] + (t - c["mes_criacao"][idx]) / 12
        lam = np.exp(1.3 + 0.45 * c["S"][idx] - 1.3 * c["passivo"][idx] - 0.012 * (idade - 45)
                     - 0.8 * (c["estado"][idx] == SAINDO))
        logins = rng.poisson(lam)
        c["logins_ant"][idx] = logins
        mes = np.datetime64(self.meses[t].start_time.date(), "D")
        k = len(idx)
        self._registrar("acessos_app", cliente_id=idx, mes=np.full(k, mes), logins=logins)

        if self.meses[t].month % 3 == 0:
            responde = rng.random(k) < 0.10
            nota = np.clip(np.round(7.2 + 1.6 * c["S"][idx] + rng.normal(0, 1.3, k)), 0, 10).astype(int)
            self._registrar("pesquisas_nps", cliente_id=idx[responde], data=self._datas(t, responde.sum()), nota=nota[responde])

        saldos = c["saldos"][idx]
        receita = (saldos * ent.ROA_ANUAL / 12).sum(axis=1) * np.where(c["isencao"][idx] > 0, 0.4, 1.0)
        self._registrar("receitas_mensais", cliente_id=idx, mes=np.full(k, mes), receita=receita)
        for j, classe in enumerate(ent.CLASSES):
            self._registrar("posicoes_mensais", cliente_id=idx, mes=np.full(k, mes),
                            classe=np.full(k, classe), saldo=saldos[:, j])
        self._registrar("g_satisfacao", cliente_id=idx, mes=np.full(k, mes), satisfacao=c["S"][idx],
                        oferta_concorrente=c["oferta"][idx] > 0)

    def executar(self):
        esc = self.cfg["escala"]
        entradas = np.array([np.datetime64((self.meses[0] - int(m)).start_time.date(), "D")
                             for m in self.rng.integers(1, 121, size=esc["assessores_iniciais"])])
        for e in entradas:
            self._contratar(1, e)
        self._criar_clientes(esc["clientes_iniciais"], 0, iniciais=True)

        for t in range(self.T):
            if t > 0:
                k = self.rng.poisson(esc["novos_clientes_mes"])
                self._criar_clientes(k, t)
            self._movimentar_assessores(t)

            vivos = np.where(np.isin(self.c["estado"][: self.n], [ATIVO, SAINDO]))[0]
            self._retornos(t, vivos)
            ativos = vivos[self.c["estado"][vivos] == ATIVO]
            self._fluxos(t, ativos)
            saindo = vivos[self.c["estado"][vivos] == SAINDO]
            saindo = saindo[self.c["mes_decisao"][saindo] < t]
            self._transferir(t, saindo)

            vivos = np.where(np.isin(self.c["estado"][: self.n], [ATIVO, SAINDO]))[0]
            reclamou = self._ofertas_e_reclamacoes(t, vivos)
            efeito_contato = self._contatos(t, vivos)
            delta = self._acoes_retencao(t, vivos)
            self._atualizar_satisfacao(vivos, efeito_contato, reclamou, delta)

            ativos = vivos[self.c["estado"][vivos] == ATIVO]
            self._decidir_saidas(t, ativos)
            self._observaveis(t, vivos)

        abertos = np.where(np.isin(self.c["estado"][: self.n], [ATIVO, SAINDO]))[0]
        self._registrar("vinculos", cliente_id=abertos, assessor_id=self.c["assessor"][abertos],
                        data_inicio=self.c["vinc_inicio"][abertos],
                        data_fim=np.full(len(abertos), np.datetime64("NaT", "D"), "datetime64[D]"),
                        motivo_fim=np.full(len(abertos), None, dtype=object))
        return self

    def tabelas(self):
        saida = {}
        for nome, partes in self.log.items():
            colunas = partes[0].keys()
            saida[nome] = pd.DataFrame({col: np.concatenate([p[col] for p in partes]) for col in colunas})

        c, a, n, na = self.c, self.a, self.n, self.na
        ids = np.arange(n)
        referencia = np.array([np.datetime64(m.start_time.date(), "D") for m in self.meses])[c["mes_criacao"][:n]]
        nascimento = referencia - (c["idade0"][:n] * 365.25).astype("timedelta64[D]")
        saida["clientes"] = pd.DataFrame({
            "cliente_id": ids,
            "data_nascimento": nascimento,
            "uf": ent.sortear_uf(self.rng, c["regiao"][:n]),
            "regiao": ent.REGIOES[c["regiao"][:n]],
            "perfil_risco": ent.PERFIS[c["perfil"][:n]],
            "canal_entrada": ent.CANAIS[c["canal"][:n]],
            "data_abertura": c["abertura"][:n],
        })
        saida["assessores"] = pd.DataFrame({
            "assessor_id": np.arange(na),
            "regiao": ent.REGIOES[a["regiao"][:na]],
            "data_entrada": a["entrada"][:na],
            "data_saida": a["saida"][:na],
        })
        saida["g_clientes"] = pd.DataFrame({
            "cliente_id": ids, "mu": c["mu"][:n], "sens_preco": c["sens_preco"][:n],
            "sens_contato": c["sens_contato"][:n], "passivo": c["passivo"][:n],
        })
        saida["g_assessores"] = pd.DataFrame({"assessor_id": np.arange(na), "qualidade": a["qualidade"][:na]})

        mov = saida["movimentacoes"].sort_values("data", kind="stable").reset_index(drop=True)
        mov.insert(0, "movimentacao_id", np.arange(len(mov)))
        saida["movimentacoes"] = mov
        inter = saida["interacoes"].sort_values("data", kind="stable").reset_index(drop=True)
        inter.insert(0, "interacao_id", np.arange(len(inter)))
        saida["interacoes"] = inter
        recl = saida["reclamacoes"].sort_values("data", kind="stable").reset_index(drop=True)
        recl.insert(0, "reclamacao_id", np.arange(len(recl)))
        saida["reclamacoes"] = recl
        saida["vinculos"] = saida["vinculos"].sort_values(["cliente_id", "data_inicio"]).reset_index(drop=True)
        return saida
