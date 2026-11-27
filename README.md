# Radar Odio - pipelines separados

Este diretorio contem duas aplicacoes independentes:

```text
bert_radar_odio/
|-- bert/   # classificacao binaria e dez categorias do Radar Odio v0.1
`-- nli/    # Camada 3 (intensidade) e Camada 4 (dimensoes pragmaticas)
```

Cada pasta possui configuracao, dependencias, ambiente virtual, comandos e tabelas de saida proprios. O NLI le a saida normalizada do BERT, mas nao importa codigo nem modelos da pasta `bert/`.

- BERT: consulte `bert/README.md`.
- NLI: consulte `nli/README.md`.

Nao execute os arquivos Python a partir desta raiz. Entre na pasta do pipeline desejado ou use os arquivos `.cmd` fornecidos em cada aplicacao.
