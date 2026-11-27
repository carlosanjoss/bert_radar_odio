"""Fonte completa para a análise: normaliza TODO o `posts` + `comments`.

Cria/atualiza a tabela `analise_bert_fonte`, no mesmo formato de
`periodo_eleicoes_1_turno` (é o que o pipeline BERT consome), mas com **todos**
os registros de todas as redes — sem filtro de período.

O texto passa pelo normalizador oficial do v0.1 (`normalization.py`, cópia
verbatim verificada), o mesmo usado para gerar `text_normalized` dos dados que
já existem.

É **incremental**: reexecutar só traz o que é novo ou mudou
(`ON CONFLICT (kind, source_id) DO UPDATE`). Pode rodar sempre que coletar
dados novos.
"""
from __future__ import annotations

import logging
import time
from typing import Optional

import psycopg2
import psycopg2.extras
from tqdm import tqdm

import db
from config import settings
from normalization import normalize_document

log = logging.getLogger("radar.fonte")

FONTE_TABLE_DEFAULT = "analise_bert_fonte"
BATCH = 2000

# Colunas comuns às duas origens (mesma ordem do INSERT).
_COLS = [
    "kind", "source_id", "platform", "content_type", "external_id",
    "post_external_id", "parent_external_id", "author", "title", "url",
    "language", "is_anchor", "published_at", "collected_at",
    "text_raw", "text_normalized",
    # extras úteis para a análise (vêm de `comments`)
    "depth", "is_reply", "post_pk", "like_count", "reply_count", "quality_score",
]

_SQL_POSTS = """
    SELECT id, platform, content_type, external_id,
           NULL::text AS post_external_id,
           NULL::text AS parent_external_id, author, title, url, language,
           is_anchor, published_at, collected_at, text,
           NULL::int AS depth, NULL::bool AS is_reply, NULL::int AS post_pk,
           NULL::int AS like_count, NULL::int AS reply_count,
           NULL::real AS quality_score
    FROM posts p
    WHERE {filtro_extra}
      AND NOT EXISTS (
          SELECT 1 FROM {fonte} f
          WHERE f.kind = 'post' AND f.source_id = p.id
            AND f.text_raw IS NOT DISTINCT FROM p.text
      )
    ORDER BY p.id
"""

_SQL_COMMENTS = """
    SELECT id, platform, content_type, external_id, post_external_id,
           parent_external_id, author, NULL::text AS title, NULL::text AS url,
           language, FALSE AS is_anchor, published_at, collected_at, text,
           depth, is_reply, post_pk, like_count, reply_count, quality_score
    FROM comments c
    WHERE {filtro_extra}
      AND NOT EXISTS (
          SELECT 1 FROM {fonte} f
          WHERE f.kind = 'comment' AND f.source_id = c.id
            AND f.text_raw IS NOT DISTINCT FROM c.text
      )
    ORDER BY c.id
"""


def _ddl(tabela: str) -> str:
    return f"""
    CREATE TABLE IF NOT EXISTS public.{tabela} (
        id                 BIGSERIAL PRIMARY KEY,
        kind               TEXT        NOT NULL CHECK (kind IN ('post', 'comment')),
        source_id          INTEGER     NOT NULL,
        platform           TEXT        NOT NULL,
        content_type       TEXT,
        external_id        TEXT,
        post_external_id   TEXT,
        parent_external_id TEXT,
        author             TEXT,
        title              TEXT,
        url                TEXT,
        language           TEXT,
        is_anchor          BOOLEAN     NOT NULL DEFAULT FALSE,
        published_at       TIMESTAMPTZ,
        collected_at       TIMESTAMPTZ,
        text_raw           TEXT,
        text_normalized    TEXT,
        normalized_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        depth              INTEGER,
        is_reply           BOOLEAN,
        post_pk            INTEGER,
        like_count         INTEGER,
        reply_count        INTEGER,
        quality_score      REAL,
        CONSTRAINT uq_{tabela}_kind_source UNIQUE (kind, source_id)
    );
    CREATE INDEX IF NOT EXISTS idx_{tabela}_platform     ON public.{tabela} (platform);
    CREATE INDEX IF NOT EXISTS idx_{tabela}_collected_at ON public.{tabela} (collected_at);
    CREATE INDEX IF NOT EXISTS idx_{tabela}_published_at ON public.{tabela} (published_at);
    CREATE INDEX IF NOT EXISTS idx_{tabela}_kind         ON public.{tabela} (kind);
    """


def ensure_fonte_table(conn, tabela: str) -> None:
    with conn.cursor() as cur:
        cur.execute(_ddl(tabela))
    conn.commit()


def _filtro_extra(
    desde: Optional[str],
    plataformas,
    alias: str,
    ate: Optional[str] = None,
    date_column: str = "collected_at",
) -> str:
    parts = ["TRUE"]
    if date_column not in {"collected_at", "published_at"}:
        raise ValueError("date_column deve ser collected_at ou published_at")
    if desde:
        # valida o formato para não interpolar texto arbitrário no SQL
        from datetime import datetime

        datetime.strptime(desde, "%Y-%m-%d")
        parts.append(f"{alias}.{date_column} >= '{desde}'::timestamptz")
    if ate:
        from datetime import datetime

        datetime.strptime(ate, "%Y-%m-%d")
        parts.append(f"{alias}.{date_column} < ('{ate}'::date + INTERVAL '1 day')")
    if plataformas:
        lista = ", ".join("'" + p.replace("'", "''") + "'" for p in plataformas)
        parts.append(f"{alias}.platform IN ({lista})")
    return " AND ".join(parts)


def _processa(reader, writer, tabela: str, kind: str, sql: str, bar, stats: dict) -> None:
    """Lê pela conexão `reader` (cursor server-side) e grava pela `writer`.

    São conexões separadas de propósito: um commit fecharia o cursor
    server-side nomeado, então a leitura não pode commitar.
    """
    from datetime import datetime, timezone

    insert_cols = _COLS + ["normalized_at"]
    upsert = (
        f"INSERT INTO public.{tabela} ({', '.join(insert_cols)}) VALUES %s "
        f"ON CONFLICT (kind, source_id) DO UPDATE SET "
        + ", ".join(f"{c} = EXCLUDED.{c}" for c in _COLS if c not in ("kind", "source_id"))
        + ", normalized_at = EXCLUDED.normalized_at"
    )

    with reader.cursor(name=f"rd_{kind}") as cur:
        cur.itersize = BATCH
        cur.execute(sql)
        lote = []
        for row in cur:
            (sid, platform, content_type, external_id, post_ext, parent_ext,
             author, title, url, language, is_anchor, published, collected,
             text, depth, is_reply, post_pk, like_count, reply_count,
             quality_score) = row

            saida = normalize_document(text)
            if (text or "").strip() and not (saida or "").strip():
                stats["textos_esvaziados"] += 1

            lote.append((
                kind, sid, platform, content_type, external_id, post_ext,
                parent_ext, author, title, url, language, is_anchor,
                published, collected, text, saida,
                depth, is_reply, post_pk, like_count, reply_count, quality_score,
                datetime.now(timezone.utc),
            ))

            if len(lote) >= BATCH:
                with writer.cursor() as w:
                    psycopg2.extras.execute_values(w, upsert, lote, page_size=500)
                writer.commit()
                stats[kind] += len(lote)
                bar.update(len(lote))
                lote.clear()

        if lote:
            with writer.cursor() as w:
                psycopg2.extras.execute_values(w, upsert, lote, page_size=500)
            writer.commit()
            stats[kind] += len(lote)
            bar.update(len(lote))


def sync_fonte(
    tabela: str = FONTE_TABLE_DEFAULT,
    desde: Optional[str] = None,
    ate: Optional[str] = None,
    plataformas=None,
    date_column: str = "collected_at",
    total_hint: Optional[int] = None,
) -> dict:
    """Normaliza e grava no banco todo o `posts` + `comments` (incremental)."""
    stats = {"post": 0, "comment": 0, "textos_esvaziados": 0}

    reader = psycopg2.connect(settings.database_url)
    writer = psycopg2.connect(settings.database_url)
    try:
        ensure_fonte_table(writer, tabela)

        with writer.cursor() as cur:
            cur.execute(
                f"SELECT count(*) FROM public.comments c "
                f"WHERE {_filtro_extra(desde, plataformas, 'c', ate, date_column)} "
                f"AND NOT EXISTS (SELECT 1 FROM public.{tabela} f WHERE f.kind='comment' "
                f"AND f.source_id=c.id AND f.text_raw IS NOT DISTINCT FROM c.text)"
            )
            n_comments = cur.fetchone()[0]
            cur.execute(
                f"SELECT count(*) FROM public.posts p "
                f"WHERE {_filtro_extra(desde, plataformas, 'p', ate, date_column)} "
                f"AND NOT EXISTS (SELECT 1 FROM public.{tabela} f WHERE f.kind='post' "
                f"AND f.source_id=p.id AND f.text_raw IS NOT DISTINCT FROM p.text)"
            )
            n_posts = cur.fetchone()[0]

        pendente = n_posts + n_comments
        log.info("A normalizar: %d registros (%d posts + %d comentários).",
                 pendente, n_posts, n_comments)

        t0 = time.perf_counter()
        with tqdm(total=pendente, desc="normalizando", unit="reg", dynamic_ncols=True) as bar:
            if n_posts:
                _processa(
                    reader, writer, tabela, "post",
                    _SQL_POSTS.format(fonte=tabela,
                                      filtro_extra=_filtro_extra(desde, plataformas, "p", ate, date_column)),
                    bar, stats,
                )
            if n_comments:
                _processa(
                    reader, writer, tabela, "comment",
                    _SQL_COMMENTS.format(fonte=tabela,
                                         filtro_extra=_filtro_extra(desde, plataformas, "c", ate, date_column)),
                    bar, stats,
                )
        stats["segundos"] = time.perf_counter() - t0

        with writer.cursor() as cur:
            cur.execute(f"SELECT count(*) FROM public.{tabela}")
            stats["total_fonte"] = cur.fetchone()[0]
    finally:
        reader.close()
        writer.close()

    return stats
