# Radar Ódio v0.1 — Pipeline de produção BERT

> Este pipeline esta isolado na pasta `bert/`. Execute os comandos a partir desta pasta. A aplicacao NLI, seus modelos, dependencias e tabelas ficam separadamente em `../nli/`.

Aplicação Python que executa o **pipeline de produção do Radar Ódio v0.1**
sobre os dados da tabela `periodo_eleicoes_1_turno`, usando os dois
artefatos congelados publicados no Hugging Face:

| Etapa | Repositório | Saída |
|-------|-------------|-------|
| Binário | `Thraaxxxx/radarodio-v01-binary-ensemble` | `nao_hate` / `hate` |
| Multilabel | `Thraaxxxx/radarodio-v01-multilabel-ensemble` | 10 categorias |

O fluxo hierárquico é respeitado: o multilabel **só** roda quando o
binário retorna `hate`.

```
periodo_eleicoes_1_turno
        ↓
text_normalized
        ↓
Radar Ódio Binary Ensemble
        ↓
 ┌─────────────────────┐
nao_hate              hate
 │                     ↓
 │            Radar Ódio Multilabel
 └──────────┬──────────┘
            ↓
periodo_eleicoes_1_turno_bert
```

## Princípio fundamental

O código de inferência **não é reimplementado**. Tokenizer, Policy B
(255 primeiros + 255 últimos tokens), Temperature Scaling, thresholds
binário/categorias, agregação do ensemble e tokens especiais
(`<URL>`, `<USER>`, `<EMAIL>`, `<PHONE>`) fazem parte do `classify()`
oficial de cada repositório e são carregados com `trust_remote_code=True`.

Nada é treinado, recalibrado ou ajustado. As revisões (commit SHA) estão
pinadas em `config.py` para reprodutibilidade.

## Estrutura

```
bert_radar_odio/bert/
├── analise_completa.py  # COMANDO PRINCIPAL: sincroniza + infere + hierarquia
├── fonte.py             # normaliza posts+comments -> analise_bert_fonte
├── normalization.py     # cópia verbatim do normalizador oficial (verificada)
├── verificar_normalizacao.py  # prova que a normalização é idêntica
│
├── build_analise.py     # tabela analise_bert (recorte eleitoral); importado por analise_completa
├── main.py              # CLI do recorte eleitoral (inspect|schema|run|smoke|balance|progress)
├── progress.py          # monitor de progresso + ETA
│
├── config.py            # configuração (env + defaults), repos, revisões, categorias
├── db.py                # conexão, introspecção do schema, DDL, lotes, insert
├── models.py            # carregamento dos ensembles + classify() oficial
├── pipeline.py          # motor: lotes, commits, retomada, deduplicação, erros
│
├── requirements.txt
└── .env.example
```

## Instalação

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
# opcional:
cp .env.example .env   # ajuste DATABASE_URL / HF_TOKEN
```

## Uso

```bash
PY=.venv/Scripts/python.exe

# 1) Inspeciona o schema REAL da origem (nada é presumido)
$PY main.py inspect

# 2) Cria a tabela de saída espelhando a origem
$PY main.py schema

# 3) Testa os dois modelos com textos de exemplo (não toca no banco)
$PY main.py smoke

# 4) Executa o pipeline
$PY main.py run                 # processa tudo o que falta
$PY main.py run --limit 1000    # smoke real em 1000 registros
$PY main.py run --retry-errors  # reprocessa status != ok
$PY main.py run --batch-size 64 # batch de inferência

# 5) Acompanha o progresso e o tempo restante (ETA)
$PY progress.py                 # visão única
$PY progress.py --watch         # monitor contínuo (atualiza a cada 5s)
$PY progress.py --watch --interval 10
# equivalentes via CLI:
$PY main.py progress
$PY main.py progress --watch

# 6) Balanceamento por rede social
$PY main.py balance             # mostra a distribuição e o plano
$PY main.py balance --rebuild   # recria a seleção balanceada
$PY main.py run --rebuild-worklist
```

### Recorte normalizado para o dashboard

Para levar um período já normalizado em `analise_bert_fonte` ao mesmo fluxo
consumido pelo dashboard, use o executor específico. Ele seleciona por
`published_at`, copia somente o intervalo para `periodo_eleicoes_1_turno` e
grava a classificação em `periodo_eleicoes_1_turno_bert`.

```bash
# Planejamento somente leitura: mostra quantos registros serão processados.
$PY scripts/avaliar_periodo_dashboard.py --desde 2026-09-30 --ate 2026-10-30

# Copia o recorte normalizado e classifica somente esse período.
$PY scripts/avaliar_periodo_dashboard.py --desde 2026-09-30 --ate 2026-10-30 --apply
```

Use `--replace` apenas para apagar e recalcular os resultados BERT desse
mesmo intervalo; sem essa opção, registros já classificados são preservados.

### Balanceamento por rede social

O YouTube representa **83%** da base (2,82M de 3,40M) e dominaria qualquer
análise. Com `BALANCE_BY_PLATFORM=true` (padrão), o pipeline processa
**quantidades equivalentes por `platform`**:

| rede | disponível | será usada | % da rede |
|---|---:|---:|---:|
| youtube | 2.812.904 | 49.719 | 1,8% |
| tiktok | 263.062 | 49.719 | 18,9% |
| facebook | 114.311 | 49.719 | 43,5% |
| reddit | 91.385 | 49.719 | 54,4% |
| instagram | 67.455 | 49.719 | 73,7% |
| twitter | 49.719 | 49.719 | 100,0% |
| **TOTAL** | 3.398.836 | **298.314** | |

- **Cota automática** = o menor grupo (a rede limitante), então nenhuma rede é
  deixada de fora. Fixe um valor com `BALANCE_PER_PLATFORM`.
- **Seleção determinística**: amostragem uniforme dentro de cada rede por
  `md5(semente || id)`. Repetir a execução escolhe exatamente os mesmos
  registros (semente em `BALANCE_SEED`).
- **Ordem round-robin**: o pipeline pega a 1ª amostra de cada rede, depois a
  2ª de cada, etc. Assim **qualquer prefixo da execução já está equilibrado**
  — uma execução parcial ou interrompida continua balanceada.
- A seleção é materializada em `periodo_eleicoes_1_turno_bert_worklist`
  (`seq`, `original_id`) e reaproveitada nas execuções seguintes; recrie com
  `main.py run --rebuild-worklist`.
- Para processar a base inteira sem balancear: `BALANCE_BY_PLATFORM=false`.

## ANÁLISE COMPLETA — todos os dados (`analise_completa.py`)

Um comando só, **incremental**, para rodar sempre que coletar dados novos:

```bash
$PY analise_completa.py                # completa o que falta (normaliza + infere)
$PY analise_completa.py --so-sync      # só normaliza a fonte
$PY analise_completa.py --skip-sync    # só infere
$PY analise_completa.py --desde 2026-10-01
$PY analise_completa.py --plataformas youtube twitter
$PY analise_completa.py --recompute    # refaz a análise do zero
```

### O que ele faz

| Etapa | Entrada | Saída |
|---|---|---|
| 1. Sincronizar | `posts` + `comments` (**todos**, sem filtro de período) | `analise_bert_fonte` |
| 2. Inferir | `analise_bert_fonte` | `analise_bert_full` |
| 3. Hierarquia | `analise_bert_full` | `root_post_id`, `parent_id`, `hierarchy_depth`, `thread_size` |

- **`analise_bert_fonte`** — texto bruto + `text_normalized` de todo o
  `posts` + `comments`. É o formato que o pipeline BERT consome.
- **`analise_bert_full`** — o resultado (binário + 10 scores) e a hierarquia
  resolvida: **é daqui que você tira as análises**.

### Por que existe a etapa de normalização

Os modelos do v0.1 foram treinados sobre o texto **anonimizado** do
pré-processamento oficial (`<URL>`, `<USER>`, `<EMAIL>`, `<PHONE>`, `<ID>`,
NFC, colapso de espaços) — não sobre o texto cru. `normalization.py` é uma
**cópia verbatim** de
`social_data_pipeline/services/text_normalization.py`, e
`verificar_normalizacao.py` prova que ela reproduz o texto oficial:

```
registros comparados : 406,653
idênticos            : 406,653
divergentes          : 0
✓ IDÊNTICO
```

### Incremental

Rodar de novo custa quase nada: o sync só traz linhas **novas ou com texto
alterado** (`ON CONFLICT (kind, source_id) DO UPDATE`) e a inferência só roda
no que **ainda não tem resultado** na `analise_bert_full`. Testado: segunda
execução = `0 registros a normalizar, 0 a inferir`.

### Reaproveitamento

O que já foi avaliado na tabela do recorte eleitoral é copiado por
`(kind, source_id)` — não é recalculado. Use `--no-reuse` para ignorar.

### Volume e tempo

| | |
|---|---|
| `comments` | 3.588.752 |
| `posts` | 230.279 |
| **Total** | **3.819.031** |

Normalização: alguns minutos (≈1.400 reg/s). Inferência: **~25 h** com bf16,
na primeira execução; depois, só o delta.

> A tabela `analise_bert` (408.227 linhas, recorte do período eleitoral)
> continua intacta e separada — a `analise_bert_full` é a versão com tudo.



## Tabela de análise `analise_bert` (recorte eleitoral)

Tabela **separada e não-destrutiva** que reúne o conteúdo do recorte
eleitoral, com a hierarquia resolvida e o resultado do BERT.

```bash
$PY build_analise.py                 # cria/completa e roda a inferência que faltar
$PY build_analise.py --recompute     # refaz TUDO do zero
$PY build_analise.py --no-copy       # não reaproveita resultados existentes
$PY build_analise.py --skip-hierarchy
```

O script:
1. cria `analise_bert` (não apaga nada que já existe);
2. **reaproveita** os resultados já calculados pela avaliação principal;
3. roda o BERT **apenas nos registros que faltam** (mesmo motor, mesmas
   regras congeladas, retomável);
4. resolve toda a hierarquia e grava os campos derivados.

### O que a tabela contém

Além de **todas** as colunas da origem e do resultado do BERT (binário +
10 scores), ela traz:

| Coluna | Significado |
|---|---|
| `root_post_id` | id do post raiz da thread (nunca nulo) |
| `root_post_external_id` | external_id do post raiz |
| `parent_id` | id do item diretamente acima na árvore |
| `hierarchy_depth` | 0 = post · 1 = comentário de topo · 2+ = resposta |
| `thread_size` | quantos itens a thread tem ao todo |
| `is_hate` | atalho de `binary_label='hate'` |
| `n_hate_types` | quantas categorias de ódio passaram do threshold |

**Como a hierarquia é montada:** `kind` (`post`/`comment`) define o tipo;
`post_external_id` liga o comentário ao post raiz e `parent_external_id` liga
a resposta ao comentário pai, casando por `(platform, external_id)`. A
profundidade é calculada por recursão. Comentários cujo post raiz **não está
na base** (41.186) não ficam soltos: o topo da própria cadeia vira a raiz,
para que toda thread continue navegável.

### Estado atual (verificado)

| | |
|---|---|
| Linhas na origem / na tabela | 408.227 / **408.227** (faltando 0) |
| Posts / Comentários | 12.624 / 395.603 |
| Threads | 52.481 · profundidade máxima **10** |
| Maior thread | 15.906 itens |
| Hate | 17.746 (**4,35%**) |

Integridade checada: 0 linhas sem raiz, 0 sem profundidade, 0 sem
`thread_size`, e `profundidade(filho) = profundidade(pai) + 1` em 100% dos
casos.

### Exemplo de consulta

```sql
-- taxa de ódio por rede, só comentários de topo
SELECT platform,
       count(*) FILTER (WHERE is_hate) AS hate,
       round(100.0 * count(*) FILTER (WHERE is_hate) / count(*), 2) AS pct
FROM analise_bert
WHERE kind = 'comment' AND hierarchy_depth = 1
GROUP BY platform ORDER BY pct DESC;
```


### Monitor de progresso (`progress.py`)

Lê a tabela de saída e mostra: percentual concluído, total já analisado,
quantos faltam, breakdown por status (`ok`/`empty`/`error`), taxa de
processamento (reg/s) e a **estimativa de tempo restante (ETA)** com a
data/hora prevista de conclusão.

A taxa é derivada dos commits de lote (`inferred_at` agrupa cada
transação); há fallback pela latência média (`processing_time_ms`). O
monitor detecta se o pipeline está em execução (última gravação < 90s),
encerra sozinho quando `remaining == 0` e funciona em paralelo a um
`run` em andamento.

Com `--scope` você escolhe contra qual conjunto medir:

```bash
$PY progress.py --scope balanced   # só a seleção balanceada
$PY progress.py --scope rest       # só o restante (etapa 2)
$PY progress.py --scope all        # base inteira
$PY progress.py                    # auto: detecta a etapa em andamento
```


## Desempenho (medido nesta máquina — Ryzen 9 7900X, 12c/24t, CPU)

⚠️ **Atenção ao amostrar:** os primeiros registros da tabela (menores ids) são
**atípicos** — textos longos (p50 ≈ 223 tokens) e ~32% de vazios. Uma amostra
aleatória de 169.037 linhas mostra o quadro real do dataset: **mediana de 62
caracteres** (p95 = 299) e apenas **0,2% de vazios**. Estime sempre com
`--random`.

| Configuração | reg/s (amostra aleatória) | Ganho |
|---|---|---|
| fp32, bucketing, 24 threads | 20,0 | 1× |
| **bf16, bucketing, 24 threads** | **42,4** | **2,1×** |

Projeção (só compute BERT; exclui I/O do banco e o passo multilabel nas
linhas `hate`):

| Conjunto | fp32 (20 reg/s) | bf16 (42 reg/s) |
|---|---|---|
| Base inteira — 3.406.407 | ~2 dias | ~1 dia (~22 h) |
| **Balanceado — 298.314** | **~4 h** | **~2 h** |

Com o balanceamento por rede (298.314 registros) a execução completa cai para
**~2 h** com a configuração padrão (bf16).

> Nota histórica: medições feitas nos primeiros 120–250 registros davam 0,89–3,0
> reg/s e projetavam 11–38 dias. Aquele trecho não representa o dataset.

### O que já está ativo por padrão

- **`LENGTH_BUCKETING=true`** — agrupa textos de comprimento parecido no
  mesmo lote, reduzindo padding. O padding é mascarado pelo
  `attention_mask` do modelo oficial, então **a saída é idêntica**:
  validado em 250 textos reais → **0 flips de rótulo**, delta máx.
  `1,5e-07` (ruído de float).
- **`torch.inference_mode()`** — aplicado por fora (o método oficial já usa
  `torch.no_grad()`); não altera nada.
- **`MODEL_BATCH_SIZE=32`** — medido como o melhor ponto com bucketing
  (bs=64/128 ficam piores porque o texto mais longo do lote domina o padding).

### Opcional: `AUTOCAST_BF16=true` (2,1× extra)

Usa bf16 na CPU (o Ryzen 7900X tem AVX512-BF16). **Não é bit-idêntico**:
alterou os logits em até `1,4e-03` na amostra, mas **0 flips de rótulo em
250 textos**. Como o threshold binário é 0,64, registros cuja probabilidade
cair a menos de ~0,001 do threshold podem, em tese, mudar de rótulo — uma
fração mínima, mas não zero. Ideal para varredura exploratória; se você
precisa de reprodutibilidade exata, mantenha `false`.

```bash
TORCH_THREADS=24 AUTOCAST_BF16=true .venv/Scripts/python.exe main.py run
```

### Ganho muito maior: GPU

O código já usa CUDA automaticamente (`DEVICE=auto`). Nesta máquina só há
GPU integrada (sem CUDA), mas em qualquer máquina com NVIDIA o mesmo
pipeline roda ordens de magnitude mais rápido — é o caminho para tornar
factível processar os 3,4M em horas em vez de dias.

## Tabela de saída `periodo_eleicoes_1_turno_bert`

A tabela **espelha todas as colunas** de `periodo_eleicoes_1_turno`
(mesmos nomes e tipos), preservando a rastreabilidade, e adiciona:

- `original_id` — PK da origem (FK `ON DELETE CASCADE`, `UNIQUE` → anti-duplicado)
- Binário: `binary_label`, `binary_score`, `hate_probability`,
  `binary_original_content_tokens`, `binary_truncated_policy_b`
- Multilabel: `multilabel_labels` (`TEXT[]`) + `score_<categoria>` para as
  10 categorias, `multilabel_original_content_tokens`,
  `multilabel_truncated_policy_b`
- Proveniência: `binary_model_repo/revision`, `multilabel_model_repo/revision`
- Operação: `inferred_at`, `processing_time_ms`, `status`, `error_message`

Quando o binário retorna `nao_hate`, **todas** as colunas multilabel
permanecem `NULL` — o segundo modelo não é executado.

`status`: `ok` (classificado), `empty` (texto vazio/nulo), `error` (falha).

## Robustez

- **Lotes**: leitura em `keyset pagination` (`id > last_id ORDER BY id`).
- **Commits periódicos**: a cada lote, dentro de uma transação explícita.
- **Retomada**: usa `NOT EXISTS` contra a tabela de saída, então reinicia
  exatamente de onde parou — sem reprocessar o que já está `ok`.
- **Anti-duplicado**: `UNIQUE(original_id)` + `ON CONFLICT DO NOTHING`.
- **Exceções**: fallback linha-a-linha se o lote falhar; grava
  `status='error'` + `error_message` sem interromper o restante.
- **GPU/CPU**: CUDA quando disponível, fallback automático para CPU.
- **Progresso**: barra `tqdm` + log em `logs/radar_bert.log`.

## Observação sobre o banco

A tabela `periodo_eleicoes_1_turno` reside no banco **`radar_odio`**
(o banco `social_data_pipeline` não existe neste servidor PostgreSQL).
O nome do banco é totalmente configurável via `DATABASE_URL` — nenhuma
estrutura é presumida, ela é lida do schema real em tempo de execução.
