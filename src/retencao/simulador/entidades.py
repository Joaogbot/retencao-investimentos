import numpy as np

CLASSES = ["pos_fixado", "inflacao", "multimercado", "renda_variavel"]

REGIOES = np.array(["Sudeste", "Sul", "Nordeste", "Centro-Oeste", "Norte"])
PESO_REGIOES = np.array([0.55, 0.17, 0.14, 0.09, 0.05])
UFS = {
    "Sudeste": (["SP", "RJ", "MG", "ES"], [0.55, 0.25, 0.16, 0.04]),
    "Sul": (["PR", "SC", "RS"], [0.36, 0.30, 0.34]),
    "Nordeste": (["BA", "PE", "CE", "RN", "PB", "AL", "SE", "PI", "MA"],
                 [0.26, 0.20, 0.18, 0.07, 0.07, 0.06, 0.05, 0.05, 0.06]),
    "Centro-Oeste": (["DF", "GO", "MT", "MS"], [0.40, 0.30, 0.17, 0.13]),
    "Norte": (["PA", "AM", "TO", "RO", "AC", "AP", "RR"],
              [0.40, 0.28, 0.12, 0.11, 0.04, 0.03, 0.02]),
}

PERFIS = np.array(["conservador", "moderado", "arrojado", "agressivo"])
ALOCACAO_ALVO = np.array([
    [0.70, 0.20, 0.07, 0.03],
    [0.45, 0.25, 0.15, 0.15],
    [0.25, 0.20, 0.20, 0.35],
    [0.10, 0.10, 0.20, 0.60],
])
SENSIBILIDADE_RENTABILIDADE = np.array([1.35, 1.0, 0.8, 0.65])

CANAIS = np.array(["indicacao", "marketing_digital", "migracao_banco", "evento"])
PESO_CANAIS = np.array([0.35, 0.30, 0.25, 0.10])
EFEITO_CANAL_SATISFACAO = np.array([0.35, -0.25, 0.0, 0.15])
EFEITO_CANAL_PRECO = np.array([-0.2, 0.45, 0.15, 0.0])

ROA_ANUAL = np.array([0.004, 0.006, 0.012, 0.010])


def gerar_assessores(rng, n, cfg, mes_entrada):
    qualidade = rng.beta(*cfg["qualidade_beta"], size=n)
    cap_min, cap_max = cfg["capacidade_contatos_mes"]
    capacidade = rng.integers(cap_min, cap_max + 1, size=n)
    regiao = rng.choice(len(REGIOES), size=n, p=PESO_REGIOES)
    return {
        "qualidade": qualidade,
        "capacidade": capacidade,
        "regiao": regiao,
        "mes_entrada": np.full(n, mes_entrada),
    }


def perfil_por_idade(rng, idade):
    jovem = np.clip((60 - idade) / 40, 0, 1)
    pesos = np.stack([
        0.20 + 0.35 * (1 - jovem),
        0.35 * np.ones_like(jovem),
        0.15 + 0.20 * jovem,
        0.05 + 0.15 * jovem,
    ], axis=1)
    pesos /= pesos.sum(axis=1, keepdims=True)
    acumulado = pesos.cumsum(axis=1)
    sorteio = rng.random(len(idade))[:, None]
    return (sorteio > acumulado).sum(axis=1)


def gerar_clientes(rng, n, cfg_cli, mes_abertura):
    idade = rng.triangular(cfg_cli["idade_min"], 42, cfg_cli["idade_max"], size=n)
    perfil = perfil_por_idade(rng, idade)
    canal = rng.choice(len(CANAIS), size=n, p=PESO_CANAIS)
    regiao = rng.choice(len(REGIOES), size=n, p=PESO_REGIOES)

    fator_idade = np.exp(0.018 * (idade - 45))
    patrimonio = rng.lognormal(np.log(cfg_cli["patrimonio_mediana"]), cfg_cli["patrimonio_sigma"], size=n)
    patrimonio = np.clip(patrimonio * fator_idade, 5_000, 60_000_000)

    alvo = ALOCACAO_ALVO[perfil]
    alocacao = np.array([rng.dirichlet(a * 40) for a in alvo])
    saldos = patrimonio[:, None] * alocacao

    mu = rng.normal(0.55, 0.5, size=n) + EFEITO_CANAL_SATISFACAO[canal]
    sens_preco = np.clip(rng.normal(1.0, 0.35, size=n) + EFEITO_CANAL_PRECO[canal], 0.1, None)
    sens_contato = np.clip(rng.normal(1.0, 0.35, size=n), 0.1, None)
    passivo = rng.random(n) < np.where(canal == 2, 0.30, 0.15)

    return {
        "idade": idade,
        "perfil": perfil,
        "canal": canal,
        "regiao": regiao,
        "saldos": saldos,
        "alocacao_alvo": alocacao,
        "mu": mu,
        "sens_preco": sens_preco,
        "sens_contato": sens_contato,
        "passivo": passivo,
        "mes_abertura": np.asarray(mes_abertura),
    }


def sortear_uf(rng, regiao_idx):
    ufs = np.empty(len(regiao_idx), dtype=object)
    for i, nome in enumerate(REGIOES):
        mascara = regiao_idx == i
        opcoes, pesos = UFS[nome]
        ufs[mascara] = rng.choice(opcoes, size=mascara.sum(), p=pesos)
    return ufs
