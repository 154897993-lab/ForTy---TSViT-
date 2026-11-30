# P1 v7.2 Step 2A validation interfaces

Phase 1 verifies the interfaces on CPU. Use the formal 20k manifest, a shared epoch count and both operators' parity receipts only after the run is released. The official test split stays sealed.

## Runtime

Use the project's chong-paper1 Python environment. The optional plotting and independent generator dependencies tested with the existing Torch build are:

~~~shell
python -m pip install "matplotlib==3.11.2" "Pillow==13.0.0" "kornia==0.9.2"
python -m pip install --no-deps "satellite-cloud-generator @ git+https://github.com/strath-ai/SatelliteCloudGenerator.git@d0787cbdc1b39a7976f89aa085f1430f3207eda6"
~~~

Install a CJK font for Chinese Fig. 3. English and Chinese figures render as 300 dpi PNG and vector PDF/SVG.

## Training and selection

Use train_v72.py with --train-manifest, --monitor-val-manifest, --select-val-manifest, --norm-stats and --data-root. Supply the agreed --epochs, --kl-warmup-mode and --workers, and the frozen batch size, seed, precision and learning rate. The legacy --val-manifest still accepts a single validation manifest. With a step cap it supports the Step 1 timing workflow. Uncapped real training requires the full validation set for selection.

With both manifests, train_v72.py logs S0 monitoring each epoch and evaluates S0 on all 19,661 samples in the last three epochs. It saves all three epoch checkpoints and selects by three-class forest Macro F1. A tie selects the earlier epoch. To recompute, run train_v72.py with --select-checkpoints PATH1 PATH2 PATH3, --select-val-manifest, the same --norm-stats and --epochs, --data-root and a fresh --output. Use --selection-smoke only for small CPU fixtures. The final best.pt stores the three scores and candidate hashes. Its own SHA-256 is in run_summary.json.

### Resume at an epoch boundary

Keep the original total epoch count in both commands. For example, in PowerShell with a project Python:

~~~powershell
$run = @(
  '--group','CAC','--seed','20261113','--epochs','25','--batch-size','32',
  '--lr','0.001','--lr-min','0.00001','--kl-warmup-mode','epoch','--precision','float32',
  '--train-manifest','train_20k.csv','--monitor-val-manifest','val_2000.csv',
  '--select-val-manifest','validation_manifest.csv','--norm-stats','norm_stats.json',
  '--data-root','NVME_DATA_DIR','--device','cuda:0','--output','RUN_DIR'
)
python train_v72.py @run --stop-after-epoch 1
python train_v72.py @run --resume
~~~

On an interrupted run, retain the output directory and repeat the original command with --resume. last.pt is the boundary commit marker. It is replaced atomically after an epoch's work and records the optimizer, LR scheduler, history, accumulated timing, peak memory, and final-three candidate paths and digests. The checkpoint being published is excluded from its own timing snapshot. GPU and wall time accumulated before a resume are carried forward.

Resume checks the Git commit, engine, normalization and manifest hashes, model initialization, training configuration, step counters and recorded candidate digests before continuing. It starts at the next epoch and reseeds with seed + epoch. The dataset keeps the original train seed and current epoch, and the loader uses seed + epoch. An older checkpoint without boundary state, a finished job, a step-capped timing run, or a non-deterministic run is rejected. An epoch interrupted before its checkpoint is committed is replayed from its beginning. The requested early stop only controls when the process exits, leaving the learning-rate schedule tied to the original total epochs.

For the real-data GPU restart check, run the same two commands with --resume-smoke, --epochs 2, and --train-manifest and --val-manifest pointing at the small disjoint verified subsets (at most 32 samples each). Supply the frozen --norm-stats and retain the same options in both segments. This mode records a resume_smoke checkpoint without model selection. The second log includes the loaded and next epochs, scheduler learning rate, history length and verified hashes.

## Evaluation outputs

- eval_v72.py needs --checkpoint, --val-manifest, --norm-stats, --data-root and --output. It writes metrics.csv, eval_summary.json and block_confusions.csv. Pass --paired-bootstrap CAC_RESULT_DIR DUALSUP_RESULT_DIR with --output to recompute a fixed-training-seed paired 95% interval. The common bootstrap weights are applied to both methods and all cloud scenarios before computing the effect.
- The primary classification metrics use only V=1 and one pooled confusion matrix per scenario and cloud seed. BF1 uses valid four-neighbor class transitions, a two-pixel Euclidean matching radius, and a macro average across classes with reference boundaries. ECE uses 15 equal-width top-1 confidence bins. Definitions and counts are included in the JSON.
- eval_perm4_v72.py takes --checkpoints in A, DualSup, CAC order and the same validation input flags. It writes per-tile pairing data, per-block NLL sums and counts, whole-tile high/low F1 and Fig. 3. A paired pixel belongs to V=1, has all original 40 bands observed, and lies in the XOR of Ma and Mb. The k=3 point averages AB and BA at that pixel. Each bootstrap draw resamples the same blocks for every model and x position.
- eval_scg_v72.py takes one trained checkpoint and the validation input flags. The interface uses a fixed one-season Perlin challenge through the public generator, with three deterministic cloud seeds, which is reported separately from S0–S3. The interface uses 40 optical channels and exports a replay, observation-zeroing and 44-channel rejection receipt. Formal second-generator comparisons use the agreed protocol between the two operators.

### A+R oracle recovery

~~~shell
python eval_ar_v72.py --checkpoint train/A/best.pt --val-manifest validation_manifest.csv --norm-stats norm_stats.json --data-root NVME_DATA_DIR --s0-preds-dir eval/A/S0_predictions --output eval/A_plus_R
~~~

A+R uses the same-seed A checkpoint. At S0 it can use the A cache or run the same A forward directly. --verify-s0-preds checks cached labels against a direct forward on V=1. Current exports include top-1 confidence for ECE. Legacy caches without confidence can use --verify-s0-preds to recompute it. The cache is checked against the checkpoint and manifest SHA-256 and per-tile digests.

At S1–S3 only the generated cloudy reflectance, M >= 0.5 and O reach the recovery function. It replaces each observed cloudy band with the median of valid clear-season donors. No donor keeps the original value. Normalization follows recovery and zeroes O=0. Scoring uses V=1, the regular metrics and separate A+R output files.

Run --verify-isolation on a representative validation subset with all three forest classes. It checks the actual median against independently computed donor medians, verifies O=0 exclusion and zeroing, probes missing donors, and perturbs V=0 logits to confirm invariant evaluation metrics. The report is ar_isolation_check.json.

## Cross-operator parity and A handoff

Run check_step2a_parity.py with the approved --train-manifest, --monitor-val-manifest, --select-val-manifest, --norm-stats, --data-root, agreed --epochs and --kl-warmup-mode, and --output. Both peers should use the same Git commit and runtime. Use --peer-report to enforce equality. The fingerprint hashes sorted state-dict entries with UTF-8 JSON name, dtype and shape headers followed by C-order CPU tensor bytes. Head tensors and all other shared tensors are hashed separately.

Agreed paths for the first seed, relative to the planned AWS root /home/ubuntu/paper1-v72/step2a_seed20261113:

| Artifact | Relative path |
| --- | --- |
| Selected A checkpoint | train/A/best.pt |
| A score and checkpoint digest receipt | train/A/run_summary.json |
| A clean predictions | eval/A/S0_predictions/tiles/<sample_id>.npz |
| A prediction index and source receipt | eval/A/S0_predictions/index.csv and provenance.json |

Use eval_v72.py --export-s0-preds for the A prediction directory. Each NPZ contains sample_id, prediction_raw, valid_mask, and top-1 softmax confidence. Predicted class IDs are raw ForTy IDs 1–8 on V=1 and 0 elsewhere. The index gives the block ID, relative NPZ path and file SHA-256. A+R can reuse these files on S0 and the same A checkpoint for cloudy recovery.
