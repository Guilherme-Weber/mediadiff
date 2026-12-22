<div align="center">
  <h1>mediadiff</h1>
  <p><strong>Localizador de imagens duplicadas focado em precisão para Windows: busca de candidatos na GPU, verificação em camadas no espaço Oklab, grupos sem encadeamento e ações reversíveis que nunca apagam arquivos em definitivo.</strong></p>

  <p>
    <a href="https://github.com/Guilherme-Weber/mediadiff/releases"><img src="https://img.shields.io/github/v/release/Guilherme-Weber/mediadiff?style=flat-square" alt="Última versão" /></a>
    <a href="https://github.com/Guilherme-Weber/mediadiff/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/Guilherme-Weber/mediadiff/ci.yml?branch=main&style=flat-square&label=CI" alt="Status da CI" /></a>
    <a href="LICENSE"><img src="https://img.shields.io/github/license/Guilherme-Weber/mediadiff?style=flat-square" alt="Licença MIT" /></a>
    <img src="https://img.shields.io/badge/platform-Windows%2010%2F11%20x64-0078D4?style=flat-square" alt="Windows 10/11 x64" />
    <img src="https://img.shields.io/badge/rust-1.100-orange?style=flat-square" alt="Rust 1.100" />
  </p>

  <p>
    <a href="README.md">English</a> · <strong>Português (Brasil)</strong>
  </p>
</div>

O `mediadiff` é um aplicativo desktop e CLI em Rust para Windows que encontra imagens duplicadas em bibliotecas grandes sem misturar fotos editadas, recortadas ou apenas parecidas em lotes de remoção. Ele combina hash exato de bytes (`BLAKE3`), hash de pixels nativos, embeddings na GPU (`SSCD` em DirectML ou CUDA), hashes perceptuais nas 8 orientações e verificação em camadas no espaço Oklab em duas filas separadas: duplicatas confirmadas (**Verde**) e alertas visuais (**Amarelo**).

**Situação:** `v1.3.1` (Windows 10 e 11 x64). A interface desktop usa GPUI Kit (`gpui-kit 1.0.0`, Direct3D 11), abre em inglês por padrão e alterna para português do Brasil em tempo real (`--lang pt-BR` ou na aba **Opções**).

<p align="center">
  <img src="docs/images/ui-green-sbs.png" alt="mediadiff Duplicatas (Verde) Lado a lado" width="49%" />
  <img src="docs/images/ui-yellow-diff.png" alt="mediadiff Alertas (Amarelo) Mapa de diferenças" width="49%" />
</p>

## Por que usar o mediadiff

Localizadores baseados apenas em hash perceptual costumam juntar capturas de tela com textos diferentes, imagens recortadas, cópias com marca d'água ou rajadas de fotos no mesmo grupo de duplicatas. O `mediadiff` trata falso duplicado como risco de perda de dados e verifica cada par candidato antes de liberar ações em massa:

| Recurso | `mediadiff` | Ferramentas só por hash (ex.: Czkawka) |
| --- | --- | --- |
| Taxa de falso verde, corpora rotulados | `0,10%` em imagens inéditas (`5 / 5.053`), `0,021%` no corpus de desenvolvimento (`1 / 4.740`); `0 / 2.078` em pares diferentes | `24%` a `56%` |
| Separa duplicatas confirmadas de alertas visuais | Sim (grupos `Verde` x alertas `Amarelo` isolados) | Lista única de similaridade |
| Grupos sem encadeamento (zero deriva transitiva) | Sim (grupos em estrela ancorados na maior qualidade) | Agrupamento transitivo |
| Bloqueio de atributos que impedem o verde | Sim (animação, alfa, >8 bits, HDR, perfil ICC/CICP não-sRGB) | Parcial ou ausente |
| Colapso de hard links NTFS | Sim (`(volume_serial, file_id)` antes de agrupar) | Costuma contar links como duplicatas |
| Ações reversíveis e garantia de sobrevivência | Sim (checagem de cota da Lixeira ou movimentação verificada + `undo`) | Remoção direta ou lixeira simples |
| Cache SQLite retomável e sessões salvas de revisão | Sim (modo WAL, sobrevive a `Ctrl+C` e revisão em vários dias) | Apenas cache |

### Quando usar outra ferramenta

- **[Czkawka](https://github.com/qarmin/czkawka):** se você precisa de suporte a Linux ou macOS, ou quer procurar vídeos, músicas ou arquivos vazios duplicados. O `mediadiff` foca em imagens estáticas e animadas no Windows x64.
- **Ferramentas simples de duplicatas exatas:** se você precisa apenas de comparação byte a byte sem GPU nem verificação visual (`mediadiff scan --exact-only` também atende esse modo).

## Resultados medidos e segurança

As medições abaixo vêm de um corpus rotulado de 9.315 pares (8.719 imagens, 7,12 GiB) e de uma biblioteca real de 1,17 milhão de imagens em HDD no Windows 11 x64 (Ryzen 7 5700X3D, RTX 5070 Ti, 32 GB RAM). As matrizes completas de confusão e medições estão em [docs/stage4-verify-groups.md](docs/stage4-verify-groups.md) e [docs/stage6-hardening.md](docs/stage6-hardening.md).

- **Precisão em imagens inéditas (8.564 pares de 372 origens nunca usadas no desenvolvimento):** `0,10%` de falso verde (`5 / 5.053`, IC 95% `0,04–0,23%`, sem contar edições sem efeito visível), `0 / 1.479` em pares diferentes, `57,13%` de recall verde e `98,29%` das duplicatas reais encontradas como Verde ou Amarelo. Veja [docs/review-2026-12.md](docs/review-2026-12.md).
- **Precisão no corpus de desenvolvimento de 9.315 pares:** `0,021%` de falso verde em todos os pares não-verdes (`1 / 4.740`), `0,045%` na divisão de teste (`1 / 2.231`) e `0,00%` em imagens diferentes (`0 / 599`). O recall verde é `48,45%` no total (`2.124 / 4.384`) e `46,96%` no teste (`1.060 / 2.257`), encontrando 537 grupos verdes (`1.925,4 MiB` recuperáveis) com 0 sobreposições de grupo e 0 alertas amarelos intra-grupo.
- **Velocidade de varredura:** varredura fria das Etapas 1 a 3 em 8.719 imagens em `25,8 s` (embeddings DirectML + kNN CUDA `f16`); reexecução quente do cache SQLite em `1,2 s` com 0 leituras de disco. No corpus inédito (60.583 candidatos), a varredura fria completa leva `81 s`, dos quais `60 s` na verificação Oklab (Etapa 4). Em 1,32 milhão de arquivos (1,17 milhão de imagens) em HDDs, a Etapa 1 levou 118 min a frio e 126 s do cache.
- **Sem remoção permanente:** `std::fs::remove_file`, `remove_dir`, `remove_dir_all`, `rename`, `File::create` e `fs::write` são bloqueados pelo compilador via [clippy.toml](clippy.toml). Arquivos só saem das pastas varridas pela Lixeira do Windows (`IFileOperation` com `FOFX_RECYCLEONDELETE`, após checar cota por volume e `NukeOnDelete`) ou por movimentação sem sobrescrita (`MoveFileW` no mesmo volume; cópia `create_new` + `sync_all` + verificação `BLAKE3` entre volumes).
- **Ao menos uma cópia física sempre sobrevive:** `actions::plan_actions` recusa qualquer lote que deixe zero cópias físicas sobreviventes em um grupo, e `execute_plan` refaz o hash `BLAKE3` tanto de um sobrevivente quanto do alvo imediatamente antes de agir (proteção TOCTOU). Cada lote grava um manifesto JSON durável validado no `mediadiff undo`.
- **Compilações verificadas:** 164 testes unitários, de integração em disco real, de UI GPUI headless, de VLM local simulado, de auto-update com SHA-256, de Quick Setup do VLM e `proptest` (além de 2 testes opt-in ao vivo no GitHub), 6 alvos `cargo-fuzz` em `fuzz/`, Clippy com `-D warnings` e `cargo audit` estrito (principal + `fuzz/Cargo.lock`) a cada push e diariamente.

## Instalação

1. Baixe `mediadiff-<versao>-x86_64-pc-windows-msvc.zip` em [GitHub Releases](https://github.com/Guilherme-Weber/mediadiff/releases) e extraia em uma pasta local.
2. Dê duplo clique em `mediadiff.exe` para abrir a interface desktop, ou execute pelo PowerShell para varreduras via CLI.
3. Modelo opcional de GPU: coloque `sscd_disc_mixup.onnx` na pasta `models\` ao lado do `mediadiff.exe` (ou em `%LOCALAPPDATA%\mediadiff\models\`). Sem o modelo, o `mediadiff` continua funcionando com bytes exatos, mesmos pixels nativos e candidatos `pHash`/`dHash` nas 8 orientações.
4. Revisão opcional por VLM local (`ADR 0003`): abra **Opções → Revisão local por IA / VLM** e clique em **Baixar e instalar VLM** (configuração rápida em 1 clique do `ggml-org/llama.cpp` oficial CUDA/Vulkan + `openbmb/MiniCPM-V-4_5-gguf` com verificação SHA-256 e retomada de download), ou conecte a um servidor local compatível com OpenAI (`llama-server`, Ollama ou LM Studio).

> [!NOTE]
> O `mediadiff.exe` não possui assinatura Authenticode, então o SmartScreen do Windows pode exibir um aviso de editor desconhecido na primeira abertura. Confira o download antes de executar:

<details>
<summary><strong>Verificar hash SHA-256 e atestado de build do GitHub</strong></summary>

```powershell
# Compare o hash local com o arquivo SHA256SUMS.txt publicado na release
(Get-FileHash mediadiff-<versao>-x86_64-pc-windows-msvc.zip -Algorithm SHA256).Hash

# Verifique a procedência do build pelo GitHub Actions (requer GitHub CLI)
gh attestation verify mediadiff-<versao>-x86_64-pc-windows-msvc.zip --repo Guilherme-Weber/mediadiff
```

</details>

## Requisitos e formatos suportados

| Componente | Requisito | Observações |
| --- | --- | --- |
| Sistema | Windows 10 ou 11 (64 bits) | App nativo Win32 + GPUI (Direct3D 11); não exige privilégios de administrador. |
| GPU (opcional) | GPU DirectX 12 (DirectML) ou NVIDIA (CUDA) | `DirectML.dll` vai empacotada; fallback em CPU funciona sem GPU. |
| Formatos | `jpg`/`jpeg`, `png` (incl. APNG), `gif` (estático e animado), `webp` (estático e animado), `bmp`, `tif`/`tiff`, `ico`, `heic`/`heif`, `avif` | HEIF e AVIF decodificam via Windows WIC com limite de pixels e fallback de alfa `auxC`. |

## Início rápido e CLI

Dê duplo clique em `mediadiff.exe` para escolher uma pasta ou abrir uma sessão de revisão salva. Pelo PowerShell:

```powershell
# Varredura somente leitura salvando uma sessão SQLite para a interface
mediadiff scan "D:\Fotos" --session "D:\mediadiff-work\session.sqlite"
```

Exemplo de saída na CLI:

```text
Files: 17448 in 411 folders (0 skipped folders, 0 empty, 0 links, 0 cloud placeholders)
Stage 3: embed=dml (0 new, 7258 from cache), knn=cuda (64085 SSCD + 47208 pHash8 -> 67306 candidates)
Stage 4: 67306 verified (3711 green [133 same-px, 3578 reenc], 63590 yellow [47709 edited, 15881 similar], 5 diff; 6919 thumbs, 1242 native-hash) -> 537 green groups (2257 extra, 1925.4 MiB), 61668 yellow alerts
Review session: D:\mediadiff-work\session.sqlite
```

Outros comandos:

```powershell
mediadiff                                                                  # abre a interface desktop
mediadiff ui --session "D:\mediadiff-work\session.sqlite" --lang pt-BR     # abre sessão salva em português
mediadiff update --check                                                   # verifica novas versões no GitHub
mediadiff undo "D:\mediadiff-work\manifests\batch-....json" --session "D:\mediadiff-work\session.sqlite"
mediadiff scan "D:\Fotos" --json "D:\mediadiff-work\report.json" --csv "D:\mediadiff-work\exact.csv"
mediadiff scan "D:\Fotos" --exact-only                                     # apenas duplicatas exatas (Etapa 1)
```

Atalhos do comparador: `Seta para cima`/`Seta para baixo` navegam entre grupos ou alertas (com rolagem automática), clique na imagem no modo Piscar ou `B` alternam A e B, rodinha do mouse ou `+`/`-`/`0` aplicam zoom sincronizado (`100%` a `800%`), clique e arraste movem as duas imagens juntas, `D` alterna o mapa de diferenças e `R` marca como revisado. Consulte [docs/pt-BR/user-guide.md](docs/pt-BR/user-guide.md) para todas as opções da CLI e da interface.

## Documentação

| Documento | Conteúdo |
| --- | --- |
| [docs/pt-BR/user-guide.md](docs/pt-BR/user-guide.md) | Controles da interface, flags da CLI, Pasta A x Pasta B, Desfazer e modelo SSCD ([em inglês](docs/user-guide.md)) |
| [docs/architecture.md](docs/architecture.md) | Pipeline de 4 etapas, `ReviewWorkspace`, `ScanJob`, bancos SQLite WAL e regras de segurança |
| [docs/adr/](docs/adr/README.md) | Registros de decisões arquiteturais (ADRs) com medições e gatilhos de revisão |
| [docs/spikes/](docs/spikes/) | Spikes da Etapa 0 (leitura em HDD, decodificação, kNN na GPU, corpus de 9.315 pares) |
| [docs/gpui-migration-plan.md](docs/gpui-migration-plan.md) | Migração concluída do Slint para GPUI Kit sobre o `ReviewWorkspace` (`ADR 0002`) |
| [GLOSSARY.md](GLOSSARY.md) | Termos de domínio usados no código e na documentação |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Ambiente, verificações antes do commit, regras de código e fluxo de PRs |
| [SECURITY.md](SECURITY.md) | Versões suportadas, modelo de confiança e reporte privado de vulnerabilidades |
| [CHANGELOG.pt-BR.md](CHANGELOG.pt-BR.md) | Histórico de versões ([em inglês](CHANGELOG.md)) |

## Dados e rede

O cache de varredura (`cache.sqlite`) e a sessão padrão (`session.sqlite`) ficam em `%LOCALAPPDATA%\mediadiff`. Os manifestos de ação ficam em `manifests\` ao lado do arquivo de sessão. O `mediadiff` não faz nenhuma conexão de rede ao varrer, revisar ou agir sobre arquivos e não envia telemetria. Só se conecta a pedido: verificação e instalação de atualizações (GitHub), download do Quick Setup do VLM (GitHub e Hugging Face) e o servidor VLM que você configurar (só rede local, a menos que você permita hosts remotos). Veja [SECURITY.md](SECURITY.md) para detalhes do modelo de confiança.

## Compilando a partir do código-fonte

Requer Windows 10 ou 11 x64, Rust `1.100.1` (fixado em [rust-toolchain.toml](rust-toolchain.toml)), ferramentas C++ do Visual Studio e PowerShell 7 (`pwsh`). Veja [CONTRIBUTING.md](CONTRIBUTING.md) para o passo a passo completo.

```powershell
cargo fmt --check
cargo clippy --all-targets --locked -- -D warnings
cargo test --locked
pwsh -File scripts/package-release.ps1 -OutDir dist
```

## Licença

O `mediadiff` é distribuído sob a [Licença MIT](LICENSE). A interface desktop usa GPUI Kit (`Apache-2.0`), formando uma stack Rust permissiva MIT/Apache-2.0, e as releases portáteis empacotam DLLs de provedores do ONNX Runtime sob suas licenças originais.
