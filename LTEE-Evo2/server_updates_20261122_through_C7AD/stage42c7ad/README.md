# Stage 4.2C.7AD — alternative DNA foundation model (NT-v2 500M)

This run swaps only the frozen DNA representation. It reuses the same C7AB variable-horizon LTEE rows, temporal split, history/horizon features, nested leave-one-population-out evaluation, ridge/BCE fitting, and calibration grid. The paired comparison is `nt500m_history_horizon` against `history_horizon` and persistence.

## Representation

Model: `InstaDeepAI/nucleotide-transformer-v2-500m-multi-species` (500M parameters). For every 2,048-bp reference/alternate pair, the script mean-pools the final hidden-layer token vectors with padding masked, then computes alternate minus reference. The model remains frozen. This tests whether a different sequence representation helps this task; it does not change the prediction problem or guarantee improvement.

The model card uses custom Hugging Face code (`trust_remote_code=True`) and recommends a current Transformers installation. The existing Evo2 environment may or may not have a compatible Transformers version; check imports before submitting. Avoid upgrading Transformers inside the working Evo2 environment unless you are willing to risk changing that setup. The model is distributed under CC-BY-NC-SA 4.0; check whether those terms fit your intended use.

## Big Red setup

The Slurm script assumes the previously used C7AB bundle exists at:

`$HOME/stage42c7ab/runs/9169608/input_bundle`

If your successful C7AB input bundle is elsewhere, edit `INPUT_DIR` in `run_stage42c7ad.slurm` before submission. Transfer and unpack this package into `$HOME/stage42c7ad`, then:

```bash
cd "$HOME/stage42c7ad"
mkdir -p logs
sbatch run_stage42c7ad.slurm
```

On completion, inspect the printed `RESULTS=...` path and `report.json`. Embeddings and outputs are kept under `runs/<jobid>/`.

If the preflight import fails because `transformers` is absent or too old, stop there and install/test a compatible version in a separate environment before submitting the GPU run. The embedding script downloads the model on its first run, so the compute node needs Hugging Face access or a populated cache.

## Main outputs

- `nt_embeddings/variant_embedding_delta.npy`: one 1,024-D alternate-minus-reference vector per variant (actual dimension is recorded in the report).
- `nt_embeddings/embedded_variant_index.csv`: row-to-variant mapping.
- `lopo_results/paired_population_deltas.csv`: paired population-level deltas; negative favors the model named on the left.
- `lopo_results/overall_model_metrics.csv`, `outer_model_selections.csv`, `heldout_predictions.csv`, `report.json`.

This remains exploratory development evidence: LTEE confirmation outcomes have already been examined, and only 12 population clusters are available.
