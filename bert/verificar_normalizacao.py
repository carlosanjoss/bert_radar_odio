"""Verifica que a normalização do projeto é IDÊNTICA à oficial.

Compara `normalize_document(text_raw)` com o `text_normalized` já gravado em
`periodo_eleicoes_1_turno` (produzido pelo normalizador oficial do v0.1). Se
bater 100%, a cópia em normalization.py pode ser usada com segurança nos
dados novos.

Uso:
    .venv/Scripts/python.exe verificar_normalizacao.py
    .venv/Scripts/python.exe verificar_normalizacao.py --limit 50000
"""
from __future__ import annotations

import argparse

import db
from config import settings
from normalization import normalize_document


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    sql = f"""
        SELECT {settings.id_column}, text_raw, text_normalized
        FROM public.{settings.source_table}
        WHERE text_raw IS NOT NULL
        ORDER BY {settings.id_column}
        {f'LIMIT {args.limit}' if args.limit else ''}
    """

    total = 0
    iguais = 0
    divergentes = 0
    exemplos = []

    with db.get_connection() as conn:
        with conn.cursor(name="verif") as cur:
            cur.itersize = 5000
            cur.execute(sql)
            for rid, raw, esperado in cur:
                obtido = normalize_document(raw)
                total += 1
                if obtido == esperado:
                    iguais += 1
                else:
                    divergentes += 1
                    if len(exemplos) < 5:
                        exemplos.append((rid, raw, esperado, obtido))

    print(f"registros comparados : {total:,}")
    print(f"idênticos            : {iguais:,}")
    print(f"divergentes          : {divergentes:,}")

    for rid, raw, esp, obt in exemplos:
        print("\n--- divergência id", rid, "---")
        print("  bruto     :", repr(raw[:200]))
        print("  esperado  :", repr((esp or '')[:200]))
        print("  obtido    :", repr((obt or '')[:200]))

    if divergentes == 0:
        print("\n✓ IDÊNTICO — a normalização do projeto reproduz o texto oficial.")
        return 0
    print("\n✗ DIVERGENTE — não use nos dados novos antes de corrigir.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
