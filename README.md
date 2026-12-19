# Onde cortar um documento para busca com RAG?

Uma biblioteca empresta livros por 21 dias e cobra multa de dois reais por dia de atraso. Um único corte no meio da frase pode separar o prazo do restante da regra. Este estudo acompanha o que acontece com cada passagem quando mudamos os limites dos trechos enviados à busca.

[**Abrir Busca com evidências**](https://gabriel-abi-acl.github.io/eval-harness/busca/) · [Documento original](data/eval/v1/acervo.txt) · [Código dos cortes](src/chunking_study/chunkers.py) · [Testes](tests/test_evidence.py)

## Busca com evidências

> Qual é o prazo do empréstimo de obras do acervo geral e qual é a multa por dia de atraso?

A primeira [pergunta do conjunto](data/eval/v1/queries.jsonl) pede duas informações. O prazo ocupa os caracteres `[264, 332)` de `acervo.txt` e a multa ocupa `[333, 375)`. Com limite de 320 caracteres e sem sobreposição, a diferença já aparece **antes de ranquear os resultados**.

| Estratégia | Prazo de empréstimo | Multa |
| --- | --- | --- |
| Janela fixa | A frase começa em `acervo-01` e termina em `acervo-02` | Inteira em `acervo-02` |
| Frases e parágrafos | Inteira em `acervo-02` | Inteira em `acervo-02` |

O segundo trecho começa no caractere 320 na janela fixa e no 264 no corte por frases. O ID indica a posição dentro de cada configuração. O documento e as posições dos caracteres permitem comparar o mesmo conteúdo entre configurações.

### Reproduza no terminal

Use Python 3.11 ou superior e [uv](https://docs.astral.sh/uv/) na raiz do repositório. Após instalar as dependências, os dois exemplos funcionam offline, sem chave de API.

```bash
uv sync --frozen
uv run --offline python -m chunking_study.evidence
uv run --offline python -m chunking_study.evidence --query v1-q03 --size 320
```

No segundo exemplo, a passagem sobre a cópia de mapas atravessa dois trechos em ambas as estratégias. Respeitar o fim das frases ainda permite separar informações que precisam aparecer juntas.

A função [`build_index`](src/chunking_study/evidence.py) recebe a pasta dos textos, a estratégia (`fixed` ou `sentence`) e o tamanho máximo em caracteres. Ela exporta `id`, `doc_id`, `start`, `end` e `text` de cada trecho. O corte acontece sem consultar o gabarito. O comando usa as passagens anotadas apenas para conferir os limites.

Na demonstração, o [reranking-study](https://github.com/Gabriel-Abi-Acl/reranking-study) ordena os trechos e o [rag-study](https://github.com/Gabriel-Abi-Acl/rag-study) monta o contexto. Os exemplos acima mostram como o texto se divide. A qualidade de recuperação com modelos de embeddings e a qualidade de respostas geradas ainda precisam de avaliação.

## Experimento de recuperação

O conjunto sintético da Cooperativa Rio Claro permite investigar se o corte altera a chance de recuperar passagens completas e o custo de indexação. Para comparar as estratégias, fixe o modelo de embeddings, o número de resultados (`top_k`) e as perguntas.

| Estratégia | Como define um trecho |
| --- | --- |
| `fixed` | Janela de caracteres ou tokens sem sobreposição |
| `fixed_overlap` | Mesma janela, com sobreposição |
| `sentence_paragraph` | Agrupa frases e parágrafos até o limite de caracteres. Corresponde a `sentence` na demonstração |
| `semantic` | Quebra quando cai a similaridade entre os embeddings de frases vizinhas |

A hipótese é que a sobreposição pode preservar uma passagem que cruza uma fronteira, desde que a nova janela contenha a passagem inteira. O corte semântico busca separar mudanças de assunto, ao custo de calcular um vetor para cada frase antes da indexação.

### Regras dos cortes

- As janelas avançam `size - overlap` unidades. A unidade é `chars` ou `tokens` (sequências que correspondem a `\S+`). Os limites gravados são sempre posições de caracteres em uma string Python. Com sobreposição zero, concatenar os trechos reconstrói o documento.
- O corte por frases reconhece `.`, `!`, `?` ou uma linha em branco. Abreviações com ponto também fecham uma unidade. A sobreposição reaproveita frases inteiras quando cabem nos dois limites. Uma frase maior que `size` é dividida em janelas de caracteres.
- O corte semântico calcula o cosseno entre cada frase e a anterior. Há quebra se o valor for estritamente menor que `SEMANTIC_SIMILARITY_THRESHOLD`. Os dois cortes por frases aceitam apenas `chars`.

### Como medir

Uma passagem de referência, chamada de *vão* nas métricas, precisa caber inteira em um único trecho do mesmo documento. O código verifica `chunk.start <= span.start` e `chunk.end >= span.end`. A busca ordena os vetores por similaridade de cosseno em um índice em memória.

A comparação usa recall@k, MRR, contenção, tamanho do índice e quantidade de textos enviados ao modelo de embeddings. A última medida inclui frases do corte semântico, trechos e perguntas. A execução calcula os vetores dos trechos mesmo após calcular os das frases.

## Verificação rápida

```bash
uv run python -m chunking_study
```

Esse comando usa o conjunto mínimo em `data/placeholder/` e o modelo local `fake`, que representa palavras por hash SHA-256. Ele imprime uma linha JSON por pergunta com a estratégia, o tamanho do índice, o volume processado, os IDs recuperados e as métricas. Use essa saída para verificar o funcionamento da busca. A comparação completa usa `data/eval/v1/`.

Para mudar os parâmetros do comando, copie `.env.example` para `.env`. Esse arquivo fica fora do Git. Com `env` explícito, `load_settings` ignora as variáveis do processo e o arquivo local, o que isola os testes de credenciais reais.

Os pacotes opcionais são `uv sync --extra gemini` e `uv sync --extra openai`. O SDK é carregado na primeira chamada de `embed`. Para usar Gemini na verificação rápida, configure `EMBEDDING_PROVIDER=gemini` e `GEMINI_API_KEY` no ambiente ou em `.env`. A integração contínua usa apenas o modelo local.

### Testes e análise estática

```bash
uv sync --frozen
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

## Avaliação offline

O comando `evaluate-chunking` é o mesmo que `python -m chunking_study.evaluate`. Ele percorre `data/eval/v1/` e grava uma linha JSON por pergunta em `records.jsonl`, além de um resumo em `summary.json`. Por padrão usa o modelo local de hash. Cada número produzido por esse modelo é uma verificação de execução, não achado sobre chunking. Este README não publica recall, MRR nem contenção. O diretório `results/` fica fora do Git.

Execute na raiz, sem chave de API.

```bash
uv run evaluate-chunking
uv run python -m chunking_study.evaluate --strategy fixed --chunk-size 120
```

- `--strategy` aceita os quatro nomes da tabela ou `all` (padrão). A grade de avaliação começa com 120 caracteres e limiar semântico de 0,5. A demonstração usa 320 caracteres para facilitar a comparação visual.
- `--overlap` vale 20 por padrão em `fixed_overlap` e 0 nos demais. `fixed` mantém sempre 0. Em `fixed_overlap`, a sobreposição precisa ser positiva. O padrão de 20 é apenas um ponto de partida.
- `--chunk-size`, `--overlap` e `--threshold` podem ser repetidos ou receber listas separadas por vírgulas. A avaliação cruza as combinações válidas, aplicando o limiar apenas a `semantic`. `--unit tokens` só vale para `fixed` e `fixed_overlap`.

`--output` define o diretório de saída (padrão `results/eval`). Para avaliar outro conjunto, use `--corpus` e `--queries`. As variáveis `CHUNK_STRATEGY`, `CHUNK_SIZE`, `TOP_K` e `EMBEDDING_PROVIDER` se aplicam apenas à verificação rápida.

O padrão de `--provider` é `fake`. `gemini` e `openai` exigem `--allow-live` e a chave (`GEMINI_API_KEY` ou `OPENAI_API_KEY`) no ambiente ou no `.env`. Sem `--allow-live`, ou sem a chave, o comando termina com código 2 e não chama a rede. A chave não entra no JSON nem na mensagem. A CI não usa esse caminho.

### Como ler o agregado

Cada objeto de `configs` é uma estratégia com um tamanho, um overlap e, no corte semântico, um limiar. `by_category` repete as métricas de recuperação nas categorias presentes. `chunk_count`, `mean_chunk_length` e `embedded_texts` são do índice daquela configuração, e têm o mesmo valor em cada categoria.

| campo | leitura |
| --- | --- |
| `recall_at_1`, `recall_at_3`, `recall_at_5` | Média, entre perguntas, da fração de vãos cobertos por algum chunk dos k primeiros. k é 1, 3 e 5. |
| `mrr` | Média do recíproco da posição do primeiro chunk, entre os cinco primeiros, que cobre algum vão. Acerto só depois do quinto vale 0, não 1/6. Nenhum acerto nos cinco vale 0. |
| `span_containment_rate` | Fração das perguntas em que cada vão cabe inteiro em algum chunk dos cinco primeiros. Com um de dois vãos coberto, o recall é 0,5 e a contenção é falsa. |
| `index_span_containment_rate` | Fração das perguntas em que cada vão cabe inteiro em algum chunk do índice, recuperado ou não. Isola o efeito do corte. |
| `chunk_count` | Quantidade de chunks gravados no índice. |
| `mean_chunk_length` | Média do comprimento dos chunks, em caracteres (`len` de `str`). Índice vazio deixa o campo nulo. |
| `embedded_texts` | Textos enviados ao embedder nessa configuração. Mede o volume de textos processados. |

Pergunta sem vão fica com métrica nula e `error` nulo. Erro de embedding ou de transporte preenche `error` e também anula a métrica. Se o corte falha, `chunk_count` e `mean_chunk_length` ficam nulos. `embedded_texts` ainda conta o que já foi enviado. A média ignora nulo e conserva o zero. O agregado fica nulo quando nenhum valor foi definido. `error_count` conta as linhas com erro. `query_count` inclui essas linhas.

O JSONL repete a configuração em cada linha, mais `query_id`, `category`, os três recalls, `reciprocal_rank`, `span_contained` (os cinco primeiros), `span_contained_in_index` e `retrieved_ids`. `embedded_texts` nessa linha é o total da configuração, não um prefixo.

## Conjunto de avaliação (v1)

O [conjunto de avaliação](data/eval/v1/) reúne 12 documentos em português e 48 perguntas distribuídas em quatro categorias.

Os textos foram escritos para este estudo. Não há fonte externa, log de usuário nem documento público. Cada passagem de referência é um trecho literal. `start` é inclusivo e `end` é exclusivo. Ambos usam índices de caracteres em strings Python. O offset foi calculado em Python na gravação do JSONL. `load_eval_queries` recusa o arquivo se `texto[start:end]` divergir da passagem, se o vão for vazio ou se cair fora do documento. `load_eval_corpus` e `load_eval_queries` estão em `chunking_study.corpus`.

### Documentos

O tamanho varia de propósito. O mais curto tem 1204 caracteres (`biblioteca-faq`) e o mais longo tem 2696 (`estatuto`). A soma é 19795 caracteres. Há parágrafo longo, lista curta, passo numerado, pergunta e resposta, e tabela em texto. O ponto de `Passo 1.` também fecha frase no chunker deste repositório. O vão de ouro não inclui esse número.

| documento | caracteres | forma |
| --- | --- | --- |
| `acervo` | 2645 | parágrafos longos |
| `agua` | 1448 | parágrafos e lista curta |
| `assembleia` | 1482 | ata em parágrafos |
| `biblioteca-faq` | 1204 | perguntas e respostas |
| `cozinha` | 1305 | passos numerados |
| `estatuto` | 2696 | parágrafos longos |
| `faq-associacao` | 1281 | perguntas e respostas |
| `horta-turno` | 1298 | passos numerados |
| `mutirao` | 1271 | lista curta |
| `oficina-precos` | 1394 | tabela em texto |
| `plantio` | 2421 | parágrafos longos |
| `transporte` | 1350 | tabela em texto |

### Perguntas

Cada documento tem uma pergunta de cada categoria. O campo `category` do JSONL é conferido pelo teste.

| categoria | perguntas | vão |
| --- | --- | --- |
| `single_sentence` | 12 | uma frase, de 41 a 72 caracteres. Cinco perguntas têm dois vãos no mesmo documento |
| `two_sentences` | 12 | duas frases vizinhas no mesmo parágrafo, de 201 a 271 caracteres |
| `paragraph_boundary` | 12 | duas frases separadas por uma linha em branco, de 191 a 301 caracteres |
| `paraphrase` | 12 | uma frase, de 54 a 80 caracteres, com pouca sobreposição lexical |

São 53 vãos. Nas três primeiras categorias a pergunta reaproveita palavras da passagem. Na paráfrase a pergunta foi escrita com outras palavras, e a resposta continua sendo a frase literal.

A sobreposição lexical do teste conta tokens em minúsculas, com letra ou dígito, de comprimento pelo menos 4, fora de uma lista curta de funcionais (por exemplo "para", "quando", "qual", "antes"). A razão é a fração desses tokens da pergunta que também aparecem na passagem. O teste exige no máximo 0,25 na paráfrase e no mínimo 0,50 nas outras. Neste arquivo as doze paráfrases ficaram em 0 e as demais entre 0,75 e 1. Esse critério mede apenas a repetição de palavras.

Um vão de uma frase cabe numa janela de 120 caracteres, o `CHUNK_SIZE` padrão do harness. Um vão de duas frases, ou um vão que atravessa a linha em branco, passa de 120 caracteres, então essa janela não o cobre inteiro. Isso descreve o gabarito. Não é resultado de recuperação.

### Limitações

O conjunto cobre uma única organização fictícia, um idioma e os formatos da tabela. Não inclui código, diálogo, PDF, peças de processos reais nem perguntas que exijam combinar dois documentos. O grau de coincidência lexical pode ser um indicador ruim da dificuldade de uma pergunta para um modelo de embeddings.

## Arquitetura

```
documentos → chunker → embedder → InMemoryVectorIndex
pergunta → embedder → top-k por cosseno → métricas
```

| módulo | papel |
| --- | --- |
| `chunking_study.evidence` | Cortes com offsets e comparação de passagens para Busca com evidências |
| `chunking_study.chunkers` | `fixed`, `fixed_overlap`, `sentence_paragraph`, `semantic` |
| `chunking_study.embeddings` | hash, Gemini ou OpenAI com SDK carregado na primeira chamada |
| `chunking_study.index` | cosseno em memória |
| `chunking_study.metrics` | recall@k, recíproco da posição, contenção do vão |
| `chunking_study.runner` | um registro por pergunta na verificação rápida |
| `chunking_study.evaluate` | grade no v1, JSONL, agregado e a trava do provedor real |
| `chunking_study.corpus` | `.txt`/`.md`, JSONL do placeholder e JSONL do eval com offset conferido |
| `chunking_study.config` | variáveis do `.env.example` |

## Próximo experimento

Rodar as quatro estratégias com o mesmo modelo de embeddings, registrar os parâmetros e publicar os resultados por categoria. Uma comparação útil deve mostrar quantas passagens continuam inteiras no índice, quantas chegam aos cinco primeiros resultados e quanto texto o modelo processa para construir cada índice.
