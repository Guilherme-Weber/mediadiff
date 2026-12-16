# Histórico de versões

Todas as mudanças relevantes do `mediadiff` são registradas neste arquivo.
O formato segue [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/) e [Versionamento Semântico](https://semver.org/lang/pt-BR/).

## [Não lançado]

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
