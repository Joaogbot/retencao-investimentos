# Retenção de Clientes em um Escritório de Investimentos

[English version below](#english)

Sistema para prever, explicar e reduzir a saída de clientes de um escritório de investimentos. O projeto parte de uma pergunta de negócio real: **quem vai sair, quando, por quê, quanto patrimônio está em risco e qual ação de retenção funciona para cada cliente**.

A base de clientes é sintética, gerada por um simulador próprio, mas o cenário econômico é real: CDI, IPCA e Selic vêm da API de séries temporais do Banco Central (SGS) e o Ibovespa vem do histórico da B3. Assim, eventos como o ciclo de alta de juros de 2021–2022 afetam a rentabilidade das carteiras e, por consequência, o comportamento dos clientes.

## Simulador

O simulador evolui mês a mês uma base de cerca de 27 mil clientes e 40 assessores entre 2020 e 2025.

**Clientes** têm idade, região, perfil de risco, canal de entrada e uma carteira distribuída entre pós-fixado, inflação, multimercado e renda variável. Cada classe rende de acordo com o mercado real do mês: o pós-fixado acompanha o CDI, os títulos de inflação sofrem marcação a mercado quando a Selic sobe e a renda variável segue o Ibovespa com dispersão individual.

**Satisfação oculta.** Cada cliente tem uma satisfação latente que nunca aparece nos dados publicados. Ela evolui com a rentabilidade relativa ao CDI (ponderada pelo perfil de risco), a frequência de contato do assessor, reclamações, trocas de assessor e ações de retenção. Os dados observáveis (acessos ao app, aportes, resgates, NPS e reclamações) são sintomas dela, como acontece na prática.

**Assessores** têm qualidade e capacidade de atendimento limitadas. Eles priorizam clientes de maior patrimônio e com sinais de problema, o que deixa a base de varejo mais tempo sem contato. Quando um assessor deixa o escritório, parte da carteira dele vai junto.

**Tipos de saída**, cada um com causas próprias:

| Tipo | Causa principal |
|---|---|
| Concorrente | baixa satisfação e ofertas de outras instituições (mais fortes com juros altos e clientes sensíveis a preço) |
| Parcial | o cliente transfere de 30% a 70% da custódia e permanece |
| Liquidez | necessidade de recursos, mais frequente com inflação alta e patrimônio baixo |
| Sucessão | falecimento do titular, ligado à idade |
| Acompanhou o assessor | saída do assessor, mais provável em relacionamentos longos |

As saídas não são instantâneas: a custódia é transferida ao longo de 1 a 4 meses, gerando sinais de alerta antes do encerramento. O motivo declarado no encerramento é ruidoso: às vezes está ausente e às vezes não corresponde à causa real.

**Ações de retenção.** O histórico contém ligações do assessor, revisões de carteira e isenções de taxa. Essas ações não são aleatórias, pois os assessores agem sobre quem já demonstra risco, o que torna a comparação ingênua entre tratados e não tratados enviesada. Os efeitos são heterogêneos:

- a revisão de carteira ajuda mais quem está com rentabilidade abaixo do CDI;
- a isenção de taxa só faz diferença para clientes sensíveis a preço com uma oferta concorrente na mesa;
- a ligação ajuda quem está há muito tempo sem contato, mas pode despertar clientes passivos e satisfeitos a comparar alternativas (*sleeping dogs*).

**Experimento.** A partir de julho de 2025, metade dos clientes elegíveis é sorteada em quatro braços (controle, ligação, revisão de carteira e isenção de taxa), o que permite medir o efeito causal de cada ação.

## Dados gerados

| Tabela | Conteúdo |
|---|---|
| `clientes` | cadastro: nascimento, UF, perfil de risco, canal de entrada, abertura |
| `assessores` | região, entrada e saída do escritório |
| `vinculos` | histórico cliente–assessor, com motivo de troca |
| `posicoes_mensais` | saldo por cliente, mês e classe de ativo |
| `movimentacoes` | aportes, resgates e transferências de custódia |
| `receitas_mensais` | receita gerada por cliente |
| `interacoes` | contatos do assessor e do cliente, por canal |
| `reclamacoes` | reclamações por categoria e canal |
| `acessos_app` | logins mensais |
| `pesquisas_nps` | notas de NPS trimestrais (amostra de respondentes) |
| `acoes_retencao` | ações de retenção, origem (rotina ou experimento) e custo |
| `experimento` | sorteio dos braços do experimento |
| `encerramentos` | data e motivo declarado |

As variáveis latentes (satisfação, ofertas concorrentes, tipo real de saída, qualidade dos assessores e efeito real de cada ação) ficam separadas em `data/gabarito` e servem apenas para avaliar se os modelos recuperam a verdade.

## Execução com Docker

```bash
cp .env.example .env
docker compose --profile dados run --rm mercado
docker compose --profile dados run --rm simulador
```

## Estrutura

```
config/simulacao.yaml        parâmetros do simulador
src/retencao/mercado/        ingestão de CDI, IPCA, Selic e Ibovespa
src/retencao/simulador/      entidades, dinâmica mensal e exportação
tests/                       invariantes da simulação
```

---

<a id="english"></a>

# Client Retention at an Investment Advisory Firm

A system to predict, explain and reduce client attrition at an investment advisory firm. It is built around a real business question: **who will leave, when, why, how much money is at risk, and which retention action works for each client**.

The client base is synthetic, produced by a custom simulator, but the economic scenario is real: CDI, IPCA and Selic come from the Central Bank of Brazil time series API (SGS) and the Ibovespa from B3 history. Events such as the 2021–2022 rate hike cycle therefore affect portfolio returns and, in turn, client behavior.

## Simulator

The simulator evolves about 27,000 clients and 40 advisors month by month from 2020 to 2025.

**Clients** have age, region, risk profile, acquisition channel and a portfolio split across floating-rate, inflation-linked, multi-strategy funds and equities. Each asset class follows the real market of the month: floating-rate tracks CDI, inflation-linked bonds are marked to market when Selic rises, and equities follow the Ibovespa with individual dispersion.

**Hidden satisfaction.** Every client has a latent satisfaction that never appears in the published data. It moves with returns relative to CDI (weighted by risk profile), advisor contact frequency, complaints, advisor changes and retention actions. Observable data (app logins, deposits, withdrawals, NPS and complaints) are its symptoms, as in real life.

**Advisors** have limited quality and capacity. They prioritize wealthier clients and those showing problems, so retail clients go longer without contact. When an advisor leaves the firm, part of their book follows them.

**Exit types**, each with its own drivers: competitor (low satisfaction plus competing offers, stronger under high rates and for price-sensitive clients), partial (30% to 70% of custody transferred while the client stays), liquidity needs (more frequent with high inflation and low wealth), succession (age-driven) and following a departing advisor (more likely in long relationships). Exits unfold over 1 to 4 months of custody transfers, producing warning signals before the account closes. The stated closing reason is noisy: sometimes missing and sometimes different from the true cause.

**Retention actions.** History contains advisor calls, portfolio reviews and fee waivers. They are not random, because advisors act on clients who already look at risk, which biases naive treated-versus-untreated comparisons. Effects are heterogeneous:

- portfolio reviews help most when returns lag CDI;
- fee waivers only matter for price-sensitive clients holding a competing offer;
- calls help clients who have gone long without contact, but can wake up passive, satisfied clients to compare alternatives (*sleeping dogs*).

**Experiment.** From July 2025, half of the eligible clients are randomized into four arms (control, call, portfolio review and fee waiver), allowing the causal effect of each action to be measured.

## Generated data

The tables listed in the Portuguese section above cover client registry, advisors, client–advisor links, monthly positions, transactions, revenue, interactions, complaints, app logins, NPS surveys, retention actions, the experiment assignment and account closures. Latent variables (satisfaction, competing offers, true exit type, advisor quality and true action effects) are kept apart in `data/gabarito` and are used only to check whether the models recover the truth.

## Running with Docker

```bash
cp .env.example .env
docker compose --profile dados run --rm mercado
docker compose --profile dados run --rm simulador
```
