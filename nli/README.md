# NLI - Camadas 3 e 4

Aplicacao separada do BERT para classificar apenas registros que o pipeline BERT ja marcou como odio.

## Contrato

| Camada | Tarefa | Implementacao | Estado |
|---|---|---|---|
| 3 | intensidade ordinal N1--N5 | checkpoint supervisionado v15 local | uso interno guardado |
| 4 | cinco dimensoes multirrotulo | NLI zero-shot com hipoteses v2 | experimental |

A Camada 3 nao esta autorizada para automacao integral: sua validacao retrospectiva obteve 53,93% de precisao nas decisoes automaticas. N4, N5, abstencoes e baixa confianca recebem `PENDING`.

A Camada 4 nao possui checkpoint final supervisionado aprovado. Por isso ela usa a configuracao zero-shot selecionada em validacao e grava explicitamente `EXPERIMENTAL` ou `EXPERIMENTAL_WITH_ABSTENTION`. Seus resultados nao devem substituir revisao humana nem ser apresentados como teste final.

## Isolamento

```text
nli/
|-- .env.example
|-- requirements.txt
|-- config/
|   |-- camada3.json
|   `-- camada4.json
|-- artifacts/camada3/       # checkpoint v15 completo e congelado
|-- hypotheses/              # hipoteses NLI v2
|-- commands/                # um comando por operacao
|-- normalization.py         # copia independente da normalizacao oficial
|-- models.py
|-- db.py
|-- pipeline.py
`-- main.py
```

O NLI nao importa codigo da pasta `bert/`. A verificacao compara os hashes das duas copias de `normalization.py` e falha se houver divergencia.

## Entrada e saida

Entrada padrao: `public.analise_bert_full`, somente `status='ok' AND is_hate IS TRUE`, usando `text_normalized`.

Saida padrao: `public.analise_nli`. A tabela e incremental e separa todas as colunas por camada. O hash SHA-256 do texto acompanha cada resultado para detectar mudancas da entrada.

## Ordem de execucao

No Windows, execute os arquivos em `commands/` nesta ordem:

1. `00_instalar.cmd`
2. copie `.env.example` para `.env` e confira o banco;
3. `01_validar.cmd`
4. `01_inspecionar_fonte.cmd` (somente leitura);
5. `02_criar_schema.cmd`
6. `03_smoke_camada3.cmd`
7. `04_smoke_camada4.cmd`
8. `05_executar_camada3.cmd`
9. `06_executar_camada4.cmd`

O comando `07_executar_tudo.cmd` executa as duas camadas em sequencia. `08_progresso.cmd` consulta os totais.

> A Camada 4 executa 20 pares premissa--hipotese por registro. O smoke real em CPU levou aproximadamente 16,5 s por registro nesta maquina, incluindo a execucao em lotes pequenos. Para o conjunto completo, use GPU CUDA; mantenha os comandos separados para que a Camada 3 nao fique bloqueada pela Camada 4.

Para um teste pequeno no banco:

```text
.venv\Scripts\python.exe main.py run-c3 --limit 100
.venv\Scripts\python.exe main.py run-c4 --limit 100
```

## Configuracoes congeladas

### Camada 3

- protocolo `nli-c3-automation-macrof1-v15`;
- backbone mDeBERTa v3 base XNLI 2mil7;
- temperatura 1,0;
- limiar 0,35;
- N1--N3 podem receber `CANDIDATE_AUTO` apenas como sinal operacional interno, sem autorizacao de publicacao automatica;
- N4, N5 e abstencoes recebem `PENDING`.

### Camada 4

- modelo `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`;
- revisao `8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c`;
- hipoteses `nli-hypotheses-v2`;
- conjunto positivo `p2`, agregacao `max`, penalidade contrastiva 0;
- limiar -0,2, banda 0, desvio maximo 0,15;
- configuracao derivada apenas de development/validation, nunca de teste final.

## Verificacao realizada

Em 2026-10-31:

- hashes do checkpoint, tokenizer, configuracao e encoder C3 conferidos;
- normalizacao NLI identica por hash a normalizacao BERT;
- smoke local C3 concluido;
- smoke local C4 concluido com a revisao pinada;
- origem PostgreSQL inspecionada: 362.403 registros elegiveis;
- tabela `public.analise_nli` criada sem apagar tabelas existentes;
- smoke ponta a ponta persistiu 5 registros em cada camada, sem erros.
