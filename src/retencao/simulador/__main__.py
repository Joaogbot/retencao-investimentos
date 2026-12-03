import argparse
import time
from pathlib import Path

from .config import Config, carregar_mercado
from .motor import Simulador


def exportar(tabelas: dict, destino_bruto: Path, destino_gabarito: Path):
    destino_bruto.mkdir(parents=True, exist_ok=True)
    destino_gabarito.mkdir(parents=True, exist_ok=True)
    for nome, df in tabelas.items():
        if nome.startswith("g_"):
            df.to_parquet(destino_gabarito / f"{nome[2:]}.parquet", index=False)
        else:
            df.to_parquet(destino_bruto / f"{nome}.parquet", index=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Simula a base de clientes do escritório")
    parser.add_argument("--config", default="config/simulacao.yaml")
    parser.add_argument("--mercado", default="data/mercado/mercado_mensal.csv")
    parser.add_argument("--bruto", default="data/bruto")
    parser.add_argument("--gabarito", default="data/gabarito")
    args = parser.parse_args(argv)

    inicio = time.perf_counter()
    cfg = Config.carregar(args.config)
    mercado = carregar_mercado(args.mercado, cfg.meses)
    tabelas = Simulador(cfg, mercado).executar().tabelas()
    exportar(tabelas, Path(args.bruto), Path(args.gabarito))

    for nome in sorted(tabelas):
        print(f"{nome:<22}{len(tabelas[nome]):>12,}")
    print(f"concluído em {time.perf_counter() - inicio:.1f}s")


if __name__ == "__main__":
    main()
