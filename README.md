# Two-card Mistral 5 Nano, raw results

Measurements behind the two-card pull requests of this fork, all from 31 December 2026 on one PC. RTX 5080 at 360 W as the
main card, RTX 5060 Ti 16 GB at 180 W as the second, both on PCIe 5.0 x8, without peer access between them. Ryzen 9 7950X3D,
128 GB of RAM, Linux, driver 620.70.06. File paths of the machine are replaced by short names. Nothing else is edited.

| Folder | What it holds |
| --- | --- |
| [Mapped replies and all three patches](mapped-window/) | Reproduction guide, code revisions, two-card tests on main, and comparison with both companion patches |
| `cards/` | Cards drawn by Basalt's own page. The file without a run number is the run with the highest conversation speed of five |
| `page/` | The five page runs behind each card. The tuned build's values are read from its cards |
| `rounds/` | The page's requests sent with fixed seeds 897 to 900, one line a request |
| `abba/` | `basalt-bench -o json` in the order base, change, change, base |
| `checks/` | Greedy identity, bitwise logits, batch conformance and long conversations |
| `quality/` | The quality suite's smoke slice. The tuned engine was driven by the `basalt-bench` of `main`, whose revision that file names |

## Builds

| Name in the files | Source |
| --- | --- |
| `main`, `base` | Basalt `c3500f6960` |
| `layout` | branch `mistral5-peer-decode`, `c90444a1b9` for one slot and `6d735d44da` for two. Its head `a1e5683408` only takes one-card starts with several slots back out |
| `lone-slot` | `306697b94e` on branch `mistral5-lone-slot` |
| `both-changes` | `6d735d44da` and `306697b94e` merged |
| `tuned` | the engine on branch `two-card-nano` |

## Model packs

The mapped reply tests use BreadChonk v4 throughout. The following notes describe the earlier folders.

- **Page runs and seeded rounds.** [BreadChonk v4](https://huggingface.co/chleba/breadchonk-nano-95b/tree/784bd1c54195feecb2a77a936db8fa1d108db0be)
  converted to MXFP4 with its MTP drafter.
- **ABBA, checks and quality.** The published `Mistral-5-Nano-Preview-MXFP4.basalt`, SHA-256
  `a4112e8130f4ac34979a4e3b41ef93327786e5cb85a8ccc64d8a25a653fcc200`, and the reference
  `ref_mistral5_nano_assistant.safetensors`, SHA-256
  `d4d448ec63c1a6eb5415fc2d46d8449e8f35dcda899d12b7015999d71a532f76`. `abba/layout-automatic` is the exception and uses BreadChonk v4.
