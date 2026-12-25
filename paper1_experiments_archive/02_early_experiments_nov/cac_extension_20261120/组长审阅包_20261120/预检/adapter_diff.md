# CAC evaluator adapter diff (vs main-B deployed adapter)

Base: `/root/autodl-tmp/paper1_forty_unet/contracts/mainB_retry_20261119_v1/code/`
New:  `contracts/cac_20261120_v1/code/`

Only `contracts_v2.py` changes; all other evaluator files are byte-identical.

| file | main-B | CAC adapter |
|---|---|---|
| `common.py` | `64e6c06fe2d07eb2dc6b22d7833d163079d0b3d73b2743b5da4d16732d1e6516` | `64e6c06fe2d07eb2dc6b22d7833d163079d0b3d73b2743b5da4d16732d1e6516` |
| `contracts_v2.py` | `1c251b62836427957b3e757018b22ceef53badce460cfa55fbc4e6b36385443a` | `9b8abb9e510913daa47dd78da4ff1452e6c092916ba6440af42167199f8fc692` |
| `evaluate_v2.py` | `c2d53928714f9289ddcea1cfe58ac5f41cf5bc5707c73f117b1556fbfbc0753a` | `c2d53928714f9289ddcea1cfe58ac5f41cf5bc5707c73f117b1556fbfbc0753a` |
| `metrics_v2.py` | `9ee55a3441837f02c0d06e9d3925a321c7c8e586c3507ca2a1d4d2ac9d71ae1b` | `9ee55a3441837f02c0d06e9d3925a321c7c8e586c3507ca2a1d4d2ac9d71ae1b` |
| `paired_v2.py` | `63bc6eb94f45676cf64658b6910f6b304fbe3be5e226ba4992b695a1b71a33bf` | `63bc6eb94f45676cf64658b6910f6b304fbe3be5e226ba4992b695a1b71a33bf` |
| `scenes_v2.py` | `4f7f3a64d31ad4027cebb873665ccc5095019922ba9e577b56738e4287896136` | `4f7f3a64d31ad4027cebb873665ccc5095019922ba9e577b56738e4287896136` |
| `vendor/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `vendor/cloud_haze.py` | `a6170460e07998798fa1549dff6f9572b07c205a7b473bcf32bb868ac7bea210` | `a6170460e07998798fa1549dff6f9572b07c205a7b473bcf32bb868ac7bea210` |
| `vendor/forest_unet.py` | `5dfcf81163be83fa7af0345d476efe7bc41796a88a09ec81f3d15b20225d9a2e` | `5dfcf81163be83fa7af0345d476efe7bc41796a88a09ec81f3d15b20225d9a2e` |

changes in `contracts_v2.py`:
- `VERSION`: `ruan-fixed-eval-v2.2-p2-lineage-20261118` -> `ruan-fixed-eval-v2.2-cac-20261120`
- `GROUPS`: add `'CAC':('CAC','additive',False)`
- `TRAINING_FILES`: add `cac.py`
- error text: `frozen 22-run matrix` -> `frozen CAC matrix`

unchanged semantics: contract loading, hash checks, lineage checks, provenance validation, scene generation, metrics, model inference and derived rules all remain the accepted bytes.
