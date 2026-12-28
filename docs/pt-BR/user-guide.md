# Guia de uso

Este guia cobre a interface desktop, os comandos da CLI, as ações seguras sobre arquivos e a configuração opcional do modelo de GPU do `mediadiff` no Windows 10 e 11 x64.

## Abrindo o mediadiff

- **Interface desktop:** dê duplo clique em `mediadiff.exe`, ou execute `mediadiff` sem argumentos. Ao abrir pelo Explorador do Windows, a janela de console é fechada automaticamente.
- **Abrir sessão salva:** `mediadiff ui [--session "D:\work\session.sqlite"] [--cache <arquivo>] [--model <arquivo>] [--lang en|pt-BR]`.
- **Trocar idioma:** abra a aba **Opções** no rodapé da barra lateral esquerda para alternar entre Português (BR) e Inglês (`EN`).
- **Limpar cache, atualizações e sobre o programa:** abra **Opções** no rodapé lateral para ver tamanho e contagem de linhas do cache SQLite, limpar e compactar o cache (**Limpar cache**), verificar e instalar atualizações verificadas por SHA-256 das Releases do GitHub (**Verificar atualizações** / **Baixar e instalar**), configurar a revisão opcional por IA/VLM local ou abrir o repositório e Releases no GitHub.

## As filas de revisão

Cada aba lateral é uma fila, com sua contagem. A linha de comando e os relatórios chamam **Iguais** de *Green* (verde) e as demais filas de *Yellow* (amarelo).

- **Iguais:** duplicatas confirmadas aptas a ações em massa, ordenadas primeiro por certeza (`Exata`, depois `Mesmos pixels`, depois `Re-codificada`) e depois por espaço recuperável:
  - **Exata:** arquivos idênticos byte a byte (mesmo hash `BLAKE3`) em caminhos diferentes.
  - **Mesmos pixels:** bytes diferentes, mas todos os pixels RGBA nativos batem bit a bit após orientação EXIF, com atributos compatíveis (por exemplo, PNG vs BMP ou JPEG sem metadados).
  - **Re-codificada:** imagens visualmente idênticas aprovadas na verificação Oklab com micro-alinhamento (`cell_err <= 0,0206`, `cell_bias <= 0,00276`, ponto mais diferente abaixo de `0,16`) e atributos compatíveis. Uma mudança pequena e forte, como outra expressão no mesmo desenho, manda o par para **Variante**.
- **Quase igual:** nenhuma diferença visível ou quase nenhuma, mas sem prova suficiente para **Iguais**, ou bloqueada por atributo (contagem de quadros diferente, canal alfa, mais de 8 bits, HDR ou perfil de cor não-sRGB).
- **Variante:** a mesma imagem editada: recortada, rotacionada, espelhada, com outra cor, com marca d'água ou com uma mudança local.
- **Semelhante:** imagens relacionadas, como uma sequência de fotos, outra pose ou a mesma cena.
- **Ignorado pela IA:** pares que a revisão opcional por IA considerou sem relação. A aba só aparece quando há algum. Nada nela foi apagado; abra-a para conferir a IA.

Em **Quase igual**, **Variante** e **Semelhante**, um grupo é uma imagem e as que formam par direto com ela; por isso, a mesma imagem pode estar em mais de um grupo. Em um conjunto grande de imagens quase iguais, como quadros de animação, a varredura guarda os grupos e a correspondência mais próxima de cada imagem, e só conta os outros pares ([ADR 0008](../adr/0008-yellow-review-sets.md)).

Arquivos marcados em uma fila só são descartados a partir de uma fila que os mostra marcados. Nada fora de **Iguais** entra nas ações em massa dela.

## Revisando e comparando imagens

Em todas as filas:

- **Navegar:** clique em um item ou use `Seta para cima` / `Seta para baixo` (a lista acompanha automaticamente). Os previews são decodificados em segundo plano com barra de progresso para evitar travamentos.
- **Lado a lado:** divisão fixa em 50%/50% comparando a referência do grupo (esquerda) com a cópia selecionada (direita).
- **Piscar (A/B):** clique diretamente na imagem (ou pressione `B`) para alternar entre `[A]` e `[B]`.
- **Mapa de diferenças:** pressione `D` para ver o mapa de diferenças de alto contraste (`#1E1B4B` índigo escuro = idêntico, ciano -> âmbar -> magenta = diferença local mais forte).
- **Zoom e arrasto (pan):** use a rodinha do mouse ou `+` / `-` / `0` (`100%` a `800%`). Clique e arraste para mover ambos os painéis sincronizados durante o zoom.
- **Informações para decisão:** cada cópia mostra formato, resolução, tamanho (com bytes exatos quando tamanhos arredondados empatam), data de modificação (`★ mais antiga` no arquivo mais antigo), data de captura EXIF `DateTimeOriginal` quando presente, marcações de presença de metadados (`[EXIF·ICC·XMP]`) e o aviso `diff só na resolução nativa` quando uma cópia `Re-codificada` tem `cell_err == 0,0000` em 512 px mas difere nos pixels nativos.
- **Verificar recorte (todas as filas, menos Iguais):** clique em **Verificar recorte** para rodar o registro 2D FFT/NCC sob demanda e desenhar uma caixa ciano ao redor da região correspondente na imagem maior.
- **Marcar como revisado:** pressione `R` ou clique em **Revisado** para acompanhar o progresso em sessões de vários dias.

## Seleção em massa e Pasta A x Pasta B

- **Auto: manter melhor:** mantém a cópia viva de maior qualidade em cada grupo da fila aberta e marca as demais cópias vivas para descarte.
- **Aba Pasta A x Pasta B:** lista pares de pastas que têm imagens iguais em comum. Escolha a direção (**Manter Pasta A, descartar B** ou **Manter Pasta B, descartar A**) para visualizar grupos afetados e espaço recuperável. Se qualquer grupo mantiver uma cópia inferior (menor resolução, lossy sobre lossless, perda de alfa, perda de alta profundidade de bits, perda de HDR, menos quadros ou arquivo menor no mesmo formato), o botão **Aplicar seleção** permanece bloqueado até você clicar em **Confirmar rebaixamento**.

## Execução segura e Desfazer

- **Enviar à Lixeira:** verifica suporte da Lixeira por volume, `NukeOnDelete` e cota livre antes de tocar no disco, usando `IFileOperation` com `FOFX_RECYCLEONDELETE` (impedindo fallback silencioso para exclusão permanente). Compartilhamentos de rede e Lixeiras sem cota são bloqueados antes de qualquer ação.
- **Mover para pasta:** move arquivos descartados para uma pasta fora das raízes varridas preservando subpastas relativas, adicionando ` (1)`, ` (2)` em caso de colisão (nunca sobrescreve) e validando `BLAKE3` em cópias entre volumes diferentes.
- **Invariante de sobrevivência:** o `mediadiff` recusa descartar a última cópia física viva de qualquer grupo, tanto na UI quanto em `actions::plan_actions`, e recalcula `BLAKE3` de um sobrevivente e do alvo imediatamente antes de agir.
- **Histórico / Desfazer:** cada lote grava um manifesto JSON em `manifests\batch-*.json` ao lado do arquivo de sessão. Restaure um lote movido pela aba **Histórico / Desfazer** ou pela CLI:

```powershell
mediadiff undo "D:\work\manifests\batch-....json" --session "D:\work\session.sqlite"
```

## Referência da CLI

```powershell
mediadiff scan <pasta>... [opções]
mediadiff update [--check]
```

| Opção | Padrão | Efeito |
| --- | --- | --- |
| `--exclude <pasta>` | nenhuma | Ignora uma subpasta (repetível). |
| `--cache <arquivo>` | `%LOCALAPPDATA%\mediadiff\cache.sqlite` | Caminho do cache (deve ficar fora das pastas varridas). |
| `--session <arquivo>` | nenhum | Salva Grupos Verdes e Alertas Amarelos em uma sessão SQLite. |
| `--json <arquivo>` | nenhum | Grava relatório JSON completo (nunca sobrescreve arquivo existente). |
| `--csv <arquivo>` | nenhum | Grava CSV dos grupos exatos (nunca sobrescreve arquivo existente). |
| `--threads <n>` | `8` | Leitores paralelos de arquivo (`>= 1`). |
| `--decode-threads <n>` | automático (até 16) | Decodificadores paralelos de imagem. |
| `--exact-only` | desligado | Executa apenas agrupamento exato por bytes (Etapa 1). |
| `--no-embed` | desligado | Para após decodificação e hashes perceptuais (Etapa 2). |
| `--no-verify` | desligado | Para após busca de candidatos (Etapa 3). |
| `--crop-mode <off\|auto\|always>` | `off` | Registro de recorte FFT/NCC em lote na Etapa 4. |
| `--thumb-cache-mib <n>` | `2048` | Teto de RAM para as miniaturas da Etapa 4 e o que é calculado a partir delas (`>= 1`). |
| `--all-alerts` | desligado | Guarda todos os pares amarelos, inclusive os que só ligam duas imagens que já estão em revisão. Em uma biblioteca grande podem ser milhões. |
| `--model <arquivo>` | autodescoberta | Caminho explícito para `sscd_disc_mixup.onnx`. |
| `--ep <auto\|dml\|cuda\|cpu>` | `auto` | Provedor de execução para embeddings SSCD. |
| `--knn-ep <auto\|cuda\|dml\|cpu>` | `auto` | Provedor de execução para busca exata `f16`. |
| `--embed-min-side <n>` | `64` | Lado menor mínimo em px para SSCD (`0` inclui todas). |
| `--top-k <n>` | `32` | Vizinhos candidatos por imagem (`>= 1`). |
| `--min-cosine <f>` | `0.5` | Similaridade cosseno mínima do SSCD (`0.0` a `1.0`). |
| `--max-phash <n>` | `48` | Distância Hamming máxima do pHash8 (`0` a `256`). |
| `--memory-mib <n>` | `1024` | Limite de bytes em trânsito (`>= 1`). |
| `--allow-drive-root` | desligado | Permite varrer a raiz inteira de uma unidade (ex.: `D:\`). |

Pressione `Ctrl+C` durante a varredura para parar com segurança: tudo que já foi lido, decodificado e embutido fica salvo no cache SQLite e a próxima varredura retoma de onde parou.

## Configuração opcional do modelo SSCD

O `mediadiff` procura `sscd_disc_mixup.onnx` nesta ordem:
1. `--model <caminho>`
2. Variável de ambiente `MEDIADIFF_SSCD_MODEL`
3. `<pasta_do_exe>\models\sscd_disc_mixup.onnx`
4. `<pasta_do_exe>\sscd_disc_mixup.onnx`
5. `%LOCALAPPDATA%\mediadiff\models\sscd_disc_mixup.onnx`

Para exportar `sscd_disc_mixup.onnx` a partir dos pesos oficiais da Meta, consulte `scripts/export-models.py`.
