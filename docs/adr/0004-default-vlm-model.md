# ADR 0004: Qwen3.5-9B is the default local VLM

- **Status:** Accepted
- **Date:** 2026-12-22
- **Supersedes:** the model recommendation of [ADR 0003](0003-local-vlm-review.md) (decision 4). The rest of that record stands.

## Context

ADR 0003 recommended MiniCPM-V 4.5 Q6_K from 33 pairs that had also been used to write the prompts.
Six models were compared on 252 pairs no prompt was tuned on ([review](../review-2026-12.md)). The
maintainer then labeled, without seeing any answer, 24 pairs drawn at random from the 75 where the
two leading candidates disagree.

| | MiniCPM-V 4.5 Q6_K | Qwen3.5-9B Q6_K |
| --- | ---: | ---: |
| Right queue, 252 new pairs | 64.7% | 81.3% |
| Same, with the maintainer's 24 labels applied | 64.7% | 79.4% |
| Right on the maintainer's 24 disputed pairs | 4 | 17 (p = 0.007) |
| Right queue, 33 development pairs | 97.0% | 93.9% |
| Related pairs sent to Unrelated, new pairs | 19 / 167 | 4 / 167 |
| GPU memory in use | 9.0 GiB | 9.0 GiB |

## Decision

1. Quick Setup recommends `Qwen3.5-9B-Q6_K.gguf` with its own `mmproj-F16.gguf`, pinned to a commit
   of `unsloth/Qwen3.5-9B-GGUF` and to SHA-256 digests. Prompts, input size and the authority
   boundary of ADR 0003 do not change.
2. Quick Setup offers only this model. Both `MiniCPM-V 4.5` presets are removed: Q6_K uses the same
   memory with worse answers, and Q4_K_M was never measured on the new pairs. A GPU with less than
   12 GB can still use a smaller GGUF put in `vlm\models\`, Ollama, or LM Studio.
3. The model installed by Quick Setup is saved, so other models can share the folder.

## Rejected alternatives

- **MiniCPM-V 4.7 35B-A3B (88.1%) and Qwen3.8-27B (84.9%):** 15 GiB or more in use, no room for the
  desktop on a 16 GB card.
- **Gemma 4 12B (81.7%):** a tie on new pairs, 3 GiB more memory, 81.8% on the development pairs.
- **Qwen3-VL-8B (75.8%):** hides the most related pairs (32 / 167).

## Reopen triggers

- A model that beats 81% on the same pairs in about 10 GiB, or a GPU with more memory.
