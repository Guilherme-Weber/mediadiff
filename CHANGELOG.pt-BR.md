# Histórico de versões

Todas as mudanças relevantes do `mediadiff` são registradas neste arquivo.
O formato segue [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/) e [Versionamento Semântico](https://semver.org/lang/pt-BR/).

## [1.5.2] - 2026-12-30

### Corrigido

- **Pico de memória bem menor no fim de uma varredura grande (`src/groups.rs`).** O agrupamento copiava todos os alertas antes de descartar os que nenhuma revisão precisa. Em 8,1 milhões de alertas, ele agora usa 0,9 GiB em vez de 8,1, com o mesmo resultado.

## [1.5.1] - 2026-12-30

### Corrigido

- **Picos de memória menores ao varrer pastas com imagens muito grandes (`src/decode.rs`).** Até 16 imagens eram abertas ao mesmo tempo sem limite para o tamanho somado. Agora elas dividem 2 GiB. Em 1.275 imagens de 12 megapixels ou mais, o pico vai de 11,3 para 5,9 GiB, com o mesmo resultado.
- **Sessões de revisão anteriores à 1.4.2 ainda podiam enviar uma imagem diferente à Lixeira em uma ação em massa (`src/session.rs`).** Essas versões podiam juntar imagens diferentes em um grupo “Re-codificada”, e a sessão salva mantém os grupos. O app agora avisa quando a sessão pode ser antiga assim, e **Auto: manter melhor** e **Pasta A × Pasta B** ignoram os grupos “Re-codificada” dela. Marcar um arquivo por vez continua funcionando, e uma nova varredura corrige os grupos.
- **A busca de vizinhos agora usa CUDA no app instalado (`src/ai.rs`, `src/win.rs`).** As bibliotecas CUDA que vêm com a IA local (versão CUDA do `llama-server`) não eram encontradas, e a busca rodava em DirectML. Em 200 mil imagens, ela vai de 201 s para 7 s. Sem essas bibliotecas, nada muda.

## [1.5.0] - 2026-12-29

### Adicionado

- `mediadiff scan --all-alerts` guarda todos os pares amarelos, como nas versões anteriores.

### Alterado

- **Muito menos grupos para revisar em conjuntos grandes de imagens quase iguais ([ADR 0008](docs/adr/0008-yellow-review-sets.md)).** A varredura guarda os grupos de revisão e a correspondência mais próxima de cada imagem, e só conta os pares que ligam duas imagens que já estão em revisão. Em uma biblioteca de 1,17 milhão de imagens, as filas vão de 3,7 milhões de grupos para 284 mil, e nenhuma imagem sai da revisão. Vale para varreduras novas.
- **A verificação visual ficou cerca de duas vezes mais rápida ([ADR 0009](docs/adr/0009-verification-order-and-allocator.md)).** Imagens ligadas entre si são comparadas juntas, então cada arquivo é lido e decodificado menos vezes, e as threads não esperam mais umas pelas outras. Uma varredura completa de 1,17 milhão de imagens vai de 5 h 38 min para 3 h 24 min. A memória padrão para miniaturas (`--thumb-cache-mib`) passa de 512 MiB para 2 GiB, e o pico dessa varredura, de 13,4 para 17,4 GiB; `--thumb-cache-mib 512` traz de volta o limite antigo.

### Corrigido

- **Uma sessão de revisão com milhões de pares podia levar horas para abrir (`src/sets.rs`, `src/workspace.rs`).** O agrupamento agora é rápido e roda em segundo plano, e marcar um arquivo não procura mais em todos os grupos.
- **Marcas salvas em Quase igual, Variante e Semelhante podiam se perder ou contar na fila errada quando os grupos mudavam, por exemplo depois de uma revisão por IA.** Agora elas acompanham o arquivo.

## [1.4.2] - 2026-12-27

### Alterado

- **Menos imagens diferentes em Variante por causa de uma moldura, um logo ou um menu em comum ([ADR 0006](docs/adr/0006-weak-geometry-needs-matching-pixels.md)).** Uma correspondência com poucos pontos agora também compara a área que as duas imagens têm em comum e vai para Semelhante quando a maior parte dela é diferente. Em 80 pares novos rotulados desse tipo, os corretos foram de 24 para 44 sem a revisão por IA e de 47 para 52 com ela, sem perder nenhuma variante. Vale para varreduras novas; as sessões salvas não mudam.

### Corrigido

- **Duas versões de uma imagem com uma diferença pequena podiam ficar no mesmo grupo de Iguais ([ADR 0007](docs/adr/0007-green-checks-the-worst-pixel.md)).** Uma cópia recodificada era aceita pela média de cada área, na qual outra boca, sobrancelha ou marca pequena sumia, e os 2 pixels da borda nem eram comparados. Agora o ponto mais diferente também conta, inclusive na borda, e um par assim vai para Variante. Em 32 pares rotulados desse tipo, de uma biblioteca real, nenhum continua em Iguais; em um corpus de teste novo, 8 de 1.894 cópias verdadeiras passam para Variante. **Faça uma nova varredura antes de usar ações em massa em grupos Recodificados:** as sessões salvas mantêm os grupos antigos.
- **O resumo da revisão por IA podia contar mais pares sem relação do que a aba "Ignorado pela IA" mostra (`src/gpui_ui/mod.rs`, `src/workspace.rs`).** Ele contava as respostas do modelo, mesmo quando o app mantém o par em Semelhante. Agora conta a aba em que cada par ficou, e a linha de progresso não substitui mais o resumo quando a revisão termina.

## [1.4.1] - 2026-12-23

### Corrigido

- **O servidor VLM local podia continuar rodando, com o modelo na memória da GPU, depois que o app saía (`src/ai.rs`, `src/win.rs`).** Acontecia ao fechar a janela enquanto o modelo ainda carregava, ou quando o app travava ou era encerrado pelo Gerenciador de Tarefas. Agora o Windows encerra o servidor junto com o app em todos os casos.

## [1.4.0] - 2026-12-23

### Alterado

- **O Qwen3.5-9B passa a ser o VLM local recomendado ([ADR 0004](docs/adr/0004-default-vlm-model.md)).** Em pares nunca usados para escrever os prompts, ele põe `81,3%` na fila de revisão certa, contra `64,7%` do MiniCPM-V 4.5 Q6_K, com a mesma memória de GPU. Clique em **Baixar e instalar VLM** nas Opções para obtê-lo (~7,8 GiB). Ele agora é o único modelo oferecido ali: o MiniCPM-V 4.5 saiu da configuração rápida, mas uma cópia instalada ou qualquer outro GGUF em `vlm\models\` continua funcionando.
- **Uma aba lateral por fila de revisão (`src/gpui_ui/`).** As abas Verde e Amarelo, com filtros dentro, agora são **Iguais**, **Quase igual**, **Variante**, **Semelhante** e **Ignorado pela IA**, cada uma com sua contagem. A última aparece quando uma revisão por IA põe algo nela. **Enviar para a Lixeira**, **Mover para pasta** e a contagem de pendentes agora valem só para a fila aberta; antes, pegavam também arquivos marcados em outras categorias do Amarelo.
- **A revisão por IA também cobre parte dos pares que entram em Variante só pela geometria ([ADR 0005](docs/adr/0005-vlm-reviews-geometry-only-variants.md)).** Uma moldura ou um logo em comum podia prender duas imagens diferentes em Variante. Quando as duas imagens têm a mesma proporção, o VLM agora pode mover esse par para Semelhante, nunca para Ignorado pela IA. Com proporções diferentes o par continua travado, porque quase sempre é um corte. Em 53 pares rotulados, os corretos foram de 41 para 46. A revisão completa cobre 12% mais pares em uma varredura real; esses ficam por último.
- **Varreduras usam cerca de metade do tempo de CPU com os mesmos resultados (`src/verify/`, `src/simd.rs`, `src/decode.rs`).** Em um corpus de 8.564 pares, a etapa de verificação caiu de `136 s` para `60 s` e a varredura completa de `157 s` para `81 s`, com os mesmos candidatos, grupos Verdes, alertas Amarelos e classes. Os laços mais pesados agora usam AVX2 + POPCNT quando a CPU tem suporte; os erros de célula exibidos podem mudar na 7ª casa decimal porque a raiz cúbica passou a ser arredondada corretamente.
- **Busca de candidatos por pHash mais rápida (`src/knn.rs`).** O Multi-Index Hashing da `1.2.0`, que era mais lento que a varredura que substituiu, deu lugar a uma varredura em blocos: de `3,9 s` para `0,47 s` em 26.785 hashes e de `259 s` para `25 s` em 214.280, com pares idênticos. A busca de vizinhos também deixou de copiar cada embedding (2 KiB por imagem).
- **Manter e Descartar ficam no fim da linha de cada cópia (`src/gpui_ui/comparer.rs`).** Eles se alinham no mesmo lugar em todas as linhas e estão maiores.

### Adicionado

- **Verificação de precisão em imagens inéditas (`scripts/corpus-holdout.py`, `scripts/corpus-score.py`).** Monta um corpus rotulado com imagens nunca usadas no desenvolvimento e pontua o relatório da varredura com intervalos de confiança. Resultado: `0,10%` de falso verde (`5 / 5.053`) e `0 / 1.479` em pares diferentes ([docs/review-2026-12.md](docs/review-2026-12.md)).
- **Benchmark do VLM local (`examples/pair_eval.rs`, `scripts/vlm-run.py`, `scripts/vlm-score.py`).** Roda os prompts do próprio app sobre pares rotulados. Em 252 pares inéditos, o modelo anterior (MiniCPM-V 4.5) põe `64,7%` na fila certa e o Qwen3.5-9B, `81,3%`, com a mesma memória.

### Corrigido

- **Uma cópia sem diferença visível podia cair em Variante (`src/verify/mod.rs`).** Quando duas imagens são iguais em quase tudo, uma diferença minúscula em um ponto parecia uma edição local. Esses pares agora ficam em Quase igual, inclusive em sessões salvas. Isso move 28 de 39.502 alertas Amarelos em uma varredura real.
- **A última cópia de um grupo Amarelo podia ser descartada em uma sequência rara (`src/workspace.rs`).** Mover um arquivo que estava em dois grupos e desfazer deixava uma marca oculta de Descartar no segundo grupo. Depois que a outra cópia do primeiro grupo era descartada, uma ação podia levar também o arquivo restaurado. Agora as marcas são limpas em todos os grupos, e uma ação é recusada quando levaria a última cópia viva de qualquer grupo.
- **A barra do comparador podia cortar o botão Revisado (`src/gpui_ui/comparer.rs`).** Agora ela quebra em duas linhas quando a janela é estreita.
- **A configuração rápida ignorava o modelo que acabara de instalar quando havia outro na pasta (`src/gpui_ui/mod.rs`).** O app sempre iniciava o maior arquivo de `vlm\models\`. Agora o modelo instalado é salvo.
- **Um GIF malformado minúsculo podia esgotar a memória (`src/decode.rs`).** Um quadro muito maior que a tela fazia o decodificador alocar gigabytes (7 GB para um arquivo de 144 bytes). Esses arquivos agora são ignorados como corrompidos.
- **Os workflows semanais de fuzz e Miri nunca rodaram.** Ambos fixavam o `Swatinem/rust-cache` em um SHA de commit truncado, e o GitHub os recusava antes do primeiro passo. A compilação do Miri e as opções de instrumentação MSVC do `scripts/fuzz.ps1` também foram corrigidas.
- **Afirmações corrigidas na documentação:** uso de rede (atualizações, download do VLM e o servidor VLM configurado se conectam, só a pedido), o benchmark de VLM (não era cego: os prompts foram ajustados nos mesmos pares) e o uso de AVX2/FMA na busca por CPU.

## [1.3.1] - 2026-12-20

### Corrigido

- **Corrigido corte horizontal de botões nos cards de Opções (`src/gpui_ui/settings.rs`).** Adicionados `.min_w_0()` nas colunas de texto `.flex_1()` e `.flex_shrink_0()` nos grupos de botões de todos os cards de Opções, e movidos os botões do Quick Setup (**Baixar e instalar VLM** / **Cancelar** + **Abrir pasta `vlm/`**) para sua própria linha inferior com quebra automática para nunca cortar em nenhuma largura de janela.
- **Tratamento de junctions quebradas no Windows durante o Quick Setup (`src/ai_setup.rs`).** Remove automaticamente uma junction órfã em `%LOCALAPPDATA%\mediadiff\vlm` antes de criar `llama-server\` e `models\`, evitando o erro `os error 183`.

## [1.3.0] - 2026-12-20

### Adicionado

- **Configuração rápida (1 clique) do VLM local em Opções (`src/ai_setup.rs`, `src/gpui_ui/settings.rs`).** Adicionado painel de Quick Setup dentro de **Opções → Revisão local por IA / VLM** sem novas dependências Cargo: detecta automaticamente NVIDIA CUDA (`nvcuda.dll`) vs. Vulkan (`AMD / Intel / NVIDIA`), oferece presets `MiniCPM-V 4.5 Q6_K` (`16 GB+ VRAM`, ~7,3 GiB) e `MiniCPM-V 4.5 Q4_K_M` (`8–12 GB VRAM`, ~5,7 GiB), baixa os binários oficiais `ggml-org/llama.cpp` Windows x64 e os pesos `openbmb/MiniCPM-V-4_5-gguf` em `%LOCALAPPDATA%\mediadiff\vlm\` via `curl.exe -C -` retomável com barra de progresso ao vivo e cancelamento limpo, valida todos os arquivos em SHA-256 em Rust puro e inclui o botão **Abrir pasta `vlm/`**.

## [1.2.0] - 2026-12-20

### Adicionado

- **Atualização automática verificada por SHA-256 nas Opções e CLI (`src/update.rs`).** Adicionadas verificação e instalação de atualizações oficiais do GitHub Releases (`mediadiff update [--check]` e **Opções → Atualizações → Verificar atualizações / Baixar e instalar**) sem crates externas de rede, usando `System32\curl.exe` (HTTPS estrito + allowlist de hosts GitHub + TLS nativo Schannel) e `System32\tar.exe`, validação SHA-256 FIPS 180-4 em Rust puro contra `SHA256SUMS.txt`, bloqueio de symlinks/reparse points, checagem de diretório portátil gravável e substituição segura preservando `models/`, `vlm/`, sessões e cache SQLite.
- **Script de regressão CLI lado a lado (`scripts/regression.ps1`).** Compara qualquer tag de release ou executável base contra um binário candidato em cópias somente leitura, comparando grupos Verdes, alertas Amarelos e tempo total com opção `-FailOnGreenDiff`.
- **Capturas de tela em alta resolução da interface (`docs/images/`).** Adicionadas imagens sintéticas de **Duplicatas (Verde)** Lado a lado e **Alertas (Amarelo)** Mapa de diferenças no `README.md` e `README.pt-BR.md`.

### Alterado

- **Multi-Index Hashing (MIH) exato para `phash_candidates` em coleções grandes (`src/knn.rs`).** Substituída a varredura `O(N^2)` para coleções com `>= 2.048` hashes únicos (`max_dist <= 49`) por índice CSR exato em 25 fatias disjuntas sobre as 8 orientações, validado bit a bit contra a busca linear.
- **Zoom e arrasto (pan) nativos na GPU no comparador GPUI (`src/gpui_ui/comparer.rs`, `src/comparer.rs`).** Eliminado o fatiamento em CPU e re-upload de textura D3D11 a cada quadro de zoom/pan, usando transformações de escala/deslocamento diretamente na GPU (`ZoomState::gpu_quad_transform`).
- **Atualização de dependências.** Atualizados `rusqlite` `0.43.0` -> `0.44.0` (SQLite embutido) e `serde` `1.0.228` -> `1.0.230` no workspace e em `fuzz/`.

## [1.1.0] - 2026-12-19

### Alterado

- **Pipeline de VLM local evoluído para prévia em `768 px`, Prompt Híbrido v3 (`SimilarSemantic` + `BorderlineVariant`) e `--reasoning off` (`ADR 0003`).** Em benchmark cego de 7 famílias de VLM (11 rodadas) sobre 45 pares reais rotulados (33 na fronteira VLM) na RTX 5070 Ti 16 GB, a combinação de prévia Lanczos `768 px` + prompts separados elevou o **`MiniCPM-V-4.5 Q6_K`** para **`31 / 33` (`93,9%` de acurácia de UI)** com **`0` recusas**, **`0` falsos `Unrelated`**, **`5 / 5` `Unrelated`**, **`10 / 10` `Variant`** (recortes, edições de `geom` baixo e trocas de roupa), **`9 / 9` poses/IRL** e **`6 / 7` templates/bordas** (`12,0 GiB` pico de VRAM, `1,58 s/par`), contra `21 / 33` (`63,6%`) na `v1.0.0`.
- **Refinamento da Opção 2A estendido para molduras de alto erro e baixo gradiente.** Alertas com `geom_inliers.is_none()`, `cell_err >= 0,35` e `0,35 <= frame_grad_cos < 0,50` (como bordas de quadrinhos com personagens diferentes vs. trocas de roupa na mesma arte) agora passam por `AiPairMode::BorderlineVariant` junto aos `16 <= geom_inliers < 40`, mantendo estritamente travados `Near-identical`, edições alinhadas por pixel (`cell_err <= 0,20`), `grad >= 0,50`, recortes confirmados e `geom >= 40`.

## [1.0.0] - 2026-12-19

### Adicionado

- **Revisão opcional por VLM local nos alertas Amarelos (`ADR 0003`).** Adicionados cliente HTTP/1.1 compatível com OpenAI em Rust puro (zero crates novas no `Cargo.toml`, barreira de privacidade restrita a `localhost`/LAN RFC1918) e supervisor opcional de `llama-server.exe` portátil em `src/ai.rs` (com `--alias` normalizado e encerramento limpo no `Drop`). Reclassifica alertas `Parecida` sem alinhamento geométrico e `Variante` limítrofes (`geom < 40` sem alinhamento de pixel, como marcas d'água ou mobília fixa) em `SameCharacterDiffPose` / `SameSeriesTemplate` (`Parecida` com motivo `[AI XX%]` em EN ou PT-BR), `SameArtworkVariant` (`Variante`) ou `YellowCategory::Unrelated` (oculto de `Todos` sob a pílula dedicada `Sem relação (IA)`), preservando integralmente a autoridade determinística de pixel/RANSAC sobre `Verde`, `Quase idêntica`, `Variante` alinhada por pixel e recortes fortes (`geom >= 40`). Persiste vereditos em SQLite (`ai_verdicts` em `cache.sqlite` + colunas em `alerts` da sessão) para reuso em 0 ms e cancelamento retomável, com controles em Opções para `llama-server`, Ollama e LM Studio.

### Corrigido

- **Eliminados alertas Amarelos duplicados entre cópias do mesmo `GreenGroup`.** A deduplicação de alertas em `src/groups.rs` passou a agrupar por `(GreenGroup | EqClass)` preferindo a cópia âncora de maior qualidade do grupo Verde, evitando que duas cópias `Reencoded` já agrupadas no Verde gerem dois alertas Amarelos separados contra a mesma terceira imagem.
- **Suporte a `CARGO_TARGET_DIR` em `scripts/package-release.ps1`.** Permite empacotar builds de diretórios de saída customizados sem fixar `target\release`.

## [0.2.0] - 2026-12-17

### Alterado

- **Interface desktop migrada do Slint 1.19.1 para GPUI Kit 1.0.0 (`ADR 0002`).** Substituídos `src/gui.rs`, `ui/app.slint` e `build.rs` por um frontend nativo GPUI Direct3D 11 (`src/gpui_ui/`) diretamente sobre o `ReviewWorkspace`. Na sessão de 61.668 alertas do corpus, o Working Set ao vivo caiu de `174,2 MiB` para `133,2 MiB` (`-23,5%`) e Private Bytes de `263,6 MiB` para `200,8 MiB` (`-23,8%`), lendo as listas direto via `uniform_list` sem clonar linhas (executável release completo com ONNX Runtime: `48,12 MiB` vs `44,42 MiB` na `v0.1.1`; ZIP portátil: `85,43 MiB`).
- **Stack permissiva MIT/Apache-2.0 e auditoria mais enxuta.** Removidos `slint` (`GPL-3.0-only OR LicenseRef-Slint-Royalty-free-2.0`) e `slint-build`, reduzindo as exceções `unmaintained` sem CVE em `.cargo/audit.toml` de 7 para 5 (`RUSTSEC-2024-0436` `paste`, `RUSTSEC-2026-0192` `ttf-parser` e Linux-only `RUSTSEC-2026-0370`/`0371`/`0372` `zvariant`/`zbus_names`; 0 CVEs, 0 unsoundness). A UI GPUI passou a ficar sob a feature padrão `ui`, deixando `fuzz/Cargo.lock` e Miri com núcleo headless e 0 avisos de GPUI.
- **Atalhos GPUI nativos, listas virtualizadas com barras de rolagem e ações assíncronas.** Adicionados atalhos via `actions!` (`Seta para cima`/`Seta para baixo` com `scroll_to_item`, `B`, `D`, `+`/`-`/`0`, `R` e recuperação de foco), barras de rolagem em todas as listas e painéis, zoom pela rodinha do mouse e arrasto sincronizado, execução em segundo plano para ações em lote/desfazer/limpar cache/**Verificar recorte** 2D FFT/NCC, lista virtualizada de cópias dos grupos verdes e testes headless `#[gpui_kit::test]` sobre `WorkspaceView`.

### Corrigido

- **Endurecimento do núcleo de verificação, KNN, ações seguras (TOCTOU) e COM no Windows.** Bloqueada promoção de animações multi-frame a `Certainty::Green` (`Reencoded`) sem verificação de todos os quadros; protegidos `compare_frame`, `register_crop` e `embed_batch_owned` contra buffers/dimensões malformados; tornado simétrico o `phash_candidates` para evitar privação de pares por hubs densos; aceito tipo TIFF `13` (`IFD`) em `src/header.rs`; endurecido `actions` contra troca de sobrevivente por symlink/reparse-point/hard-link, bypass de `undo` com `roots` vazios ou `RecycleBin`+`Moved`, destino com `..` e movimentação indevida de hard links não marcados; pré-alocado manifesto antes da primeira mutação em disco; isolado `IFileOperation` em thread STA quando chamado de MTA e checado `Policies\Explorer\NoRecycleFiles`; escopado ciclo COM do WIC fora do TLS; incluído `THIRD_PARTY_NOTICES.txt` e validação estrita de DLLs no empacotamento.

### Adicionado

- **Agrupamento multi-imagem nos Amarelos, verificação geométrica por RANSAC, sincronia entre grupos e comparação livre `[A]`/`[B]`.** Adicionados `PairClass::NearIdentical` (compressão, resolução, ajuste global de contraste/otimizador via normalização afim em Oklab com limites rígidos, contraste uniforme sobre fundo escuro ou perfil ICC logo fora do teto `0,02%` de falso verde) e `PairClass::Variant` provado estruturalmente via cosseno de gradiente em Oklab (`grad_cos >= 0,35`) e matching de pontos-chave Harris multi-escala + descritor 64-D + RANSAC 2D determinístico em Rust puro (`src/verify/geom.rs`, cobrindo recortes, zoom, bordas, balões de fala, assinaturas e edições de roupa/fundo enquanto elimina falsos positivos de fundo escuro). Incluídos 3 filtros nos Amarelos (`Todos`, `Quase idêntica`, `Variante`, `Parecida`), grupos multi-imagem em estrela (`YellowGroup`), sincronização automática de `Descartar` entre grupos com guarda de sobrevivência cruzada, seleção livre de `[B]` (clique esquerdo) e `[A]` (clique direito) em grupos Verdes e Amarelos, exibição de formato + resolução (`L×A`), **Verificar recorte** FFT/NCC bidirecional `0,25..=1,0`, `Auto: manter melhor` por categoria + `Limpar seleção` e ações de Lixeira/Mover isoladas das regras em lote dos Verdes.
- **Metadados de apoio à decisão no comparador (1ª leva).** Adicionadas extração limitada da data de captura EXIF `DateTimeOriginal` (`0x9003`, fallback `0x0132`) e marcações de presença `EXIF` / `ICC` / `XMP` em `src/header.rs` (carregadas em segundo plano no `ReviewWorkspace`), além do aviso `diff só na resolução nativa` quando uma cópia `Reencoded` tem `cell_err == 0,0000` em 512 px mas difere nos pixels nativos.
- **Tema Windows 11 Dark Fluent e indicadores visuais claros de Manter/Descartar e `[A]`/`[B]`.** Aplicada a paleta `#202020` / `#2B2B2B` / `#1C1C1C` / `#60CDFF` / `#6CCB5F` / `#FCE100` / `#FF99A4` em `src/gpui_ui/theme.rs`, removido o botão redundante de idioma na barra superior (mantido em Opções), corrigidos o corte vertical da 3ª linha na lista e a legenda duplicada no Mapa de diferenças, e adicionados marcadores `[A]`/`[B]`, barras laterais coloridas, pílulas e botões preenchidos de Manter/Descartar.

## [0.1.1] - 2026-12-15

### Corrigido

- **Crash `RefCell already mutably borrowed` na interface desktop ao abrir sessão, concluir varredura, navegar com setas ou alternar revisado.** Empréstimos diretos `RefCell::borrow_mut()` dentro de expressões `match` e cadeias `if let` em `src/gui.rs` permaneciam ativos durante chamadas `refresh_*`. Todo acesso de estado no adaptador agora passa pelos helpers com escopo fechado `with_state` / `with_state_mut` (impostos pelo `clippy.toml`) e é validado por testes headless dos callbacks Slint.

### Adicionado

- **Layout lateral WinUI 3 escuro, página de Opções e limpeza do cache SQLite.** Reestruturada a interface Slint com `NavigationView` lateral recolhível no estilo Windows 11 Fluent escuro, separando as abas principais (**Duplicatas**, **Alertas**, **Pasta A x Pasta B**) do rodapé lateral (**Histórico / Desfazer**, **Opções**). Adicionada a aba **Opções** com escolha de idioma, estatísticas e botão **Limpar cache** (`DELETE` + `VACUUM` + WAL truncate), botão **Verificar atualizações** (planejado para a próxima release) e dados do programa com links para o GitHub.

### Alterado

- **Inglês como idioma padrão e barra de progresso unificada no rodapé.** Alterado o idioma padrão da interface para inglês (o botão de idioma agora mostra o idioma ativo: `EN` ou `PT-BR`) e unificada a barra de progresso de varredura/sessão no rodapé de status para remover texto duplicado.
- **Dependências atualizadas respeitando o cooldown de 7 dias.** Atualizadas `windows-sys` (`0.61.2` para `0.101.0`, alinhada ao `windows 0.101.0`), `moxcms` (`0.8.1` para `0.9.2`), `serde` (`1.0.228` para `1.0.230`) e crates transitivas (`getrandom 0.4.4`, `r-efi 7.2.0`, `schannel 0.1.31`, `unicode-segmentation 1.14.0`).
- **CI e pipeline de release aprimorados.** Atualizada `actions/attest-build-provenance` para `v4.2.2`, atualizado `cargo-llvm-cov` na CI para `0.9.4` (com SHA-256 verificado) e restringido o gatilho `push` da CI à branch `main` para evitar execuções duplicadas em PRs.

## [0.1.0] - 2026-12-15

### Adicionado

- **Motor de varredura somente leitura para Windows e cache SQLite WAL.** Enumera diretórios com `FileId` do NTFS via `GetFileInformationByHandleEx`, ignora reparse points e arquivos na nuvem, colapsa hard links, calcula `BLAKE3` com 8 leitores em fluxo sob teto de memória e retoma varreduras interrompidas a partir de `%LOCALAPPDATA%\mediadiff\cache.sqlite` (`ADR 0001`).
- **Decodificação com limites e hashes perceptuais.** Lê cabeçalhos antes de alocar memória (teto de 300 MP, PNG em streaming acima de 64 MP), decodifica JPEG (`mozjpeg`), PNG, GIF, WebP, BMP, TIFF, ICO e HEIF/AVIF via Windows WIC (com fallback de alfa `auxC`), converte perfis não-sRGB com `moxcms`, verifica atributos que bloqueiam o verde e calcula `pixel_hash` RGBA nativo mais `pHash`/`dHash` de 256 bits nas 8 orientações.
- **Busca de candidatos na GPU.** Gera embeddings SSCD `288x288` em letterbox (`DirectML`, `CUDA` fp32 ou `CPU`) e executa busca exata de vizinhos em `f16` (`CUDA`, `DirectML` em 2 estágios ou `CPU` `f32`) com reavaliação exata em `f32`, CSLS, pré-colapso de `same_pixels` e união com `pHash8`.
- **Verificação em camadas no espaço Oklab e grupos sem encadeamento.** Decodifica JPEGs candidatos em escala cheia `8/8` (até 64 MP), verifica micro-alinhamento de `+-1 px` sobre fundo preto e branco (`cell_err <= 0,0206`, `cell_bias <= 0,00276`), aplica ramo nativo para `< 64 px`, oferece registro de recorte 2D FFT/NCC sob demanda e monta grupos determinísticos em estrela ordenados como `Exata`, `Mesmos pixels`, `Re-codificada` (`0,021%` de falso verde no corpus de 9.315 pares), mantendo alertas amarelos separados.
- **Ações reversíveis seguras e Desfazer.** Planeja ações apenas sobre grupos verdes, garante que *"ao menos uma cópia física sobrevive"* por grupo, refaz o hash `BLAKE3` do sobrevivente e do alvo antes de agir (proteção TOCTOU), verifica cota da Lixeira por volume (`FOFX_RECYCLEONDELETE`), move sem sobrescrever (`MoveFileW` e cópia verificada `create_new` entre volumes), grava manifestos JSON duráveis por lote e valida os caminhos no `mediadiff undo`.
- **Interface desktop (Slint 1.19.1, pt-BR padrão e inglês).** Abre diretamente com duplo clique (soltando o console criado pelo Explorer), carrega sessões SQLite WAL e previews de forma assíncrona em segundo plano com barras de progresso, oferece modos Lado a lado (divisão 50/50), Piscar A/B com clique na imagem e Mapa de diferenças de alto contraste com zoom na rodinha do mouse e arrasto sincronizado, destaca o arquivo mais antigo e bytes exatos em empates, e mostra prévia de Pasta A x Pasta B com confirmação separada para rebaixamento de qualidade.
- **Suíte de endurecimento e pacote portátil Windows x64.** Inclui 129 testes unitários, de integração em disco real e `proptest` (hard links NTFS, mover com colisão e `undo`, invariante multi-grupo, testes headless do `ReviewWorkspace` e validação de isolamento no `ScanJob`), 6 alvos `cargo-fuzz` em `fuzz/`, workflows semanais de fuzz e Miri, `scripts/package-release.ps1` com DLLs app-local DirectML/CUDA/CRT e `.github/workflows/release.yml`.

### Limitações conhecidas

- Apenas Windows x64. Reparse points, arquivos offline na nuvem e imagens acima de 300 MP são pulados e registrados nos relatórios.
- Dois arquivos HEIF de teste do Android com bloco `meta` no final falham no codec Windows WIC com `E_INVALIDARG` e são registrados como imagens puladas.

### Omissões intencionais

- Exclusão permanente de arquivos é omitida por projeto. Arquivos só saem das pastas varridas pela Lixeira do Windows ou por movimentação verificada com manifesto.
- Formatos RAW de câmera e deduplicação de vídeo estão fora do escopo da `0.1.0`.
- Miniaturas de preview ficam em cache na memória (LRU de 128 MiB) em vez de persistidas em disco na `0.1.0`.
