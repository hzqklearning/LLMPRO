# LLMPRO: Learning Recommendation-Favorable Projections through Fine-Grained Semantic Mining for Recommendation

PyTorch implementation of our AAAI 2027 paper. [Appendix (PDF)](AAAI2027_Appendix.pdf)

The appendix provides additional experimental details, supplementary results, and theoretical proofs.

LLMPRO learns recommendation-favorable projections with an SVD-anchored autoencoder to amplify discriminative cues and attenuate dominant shared features. It jointly optimizes semantic reconstruction and degree-adaptive uniformity, then initializes a CF backbone without changing the downstream architecture or extra inference cost.

## Environment

Use Python 3.10 and the dependencies in `requirements.txt`:

```bash
conda create -n llmpro python=3.10
conda activate llmpro
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

Run commands from the repository root to import the bundled, modified `recbole/` package. A separate installation of RecBole is unnecessary.

Set CPU thread limits before training:

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4
```

Use the same physical GPU ID for `CUDA_VISIBLE_DEVICES` and `--gpu`.

## Datasets

The processed Amazon datasets with 768-dimensional MPNet item embeddings are included in [llmpro-amazon-mpnet.tar.gz](data/llmpro-amazon-mpnet.tar.gz). Extract the archive from the repository root:

```bash
tar -xzf data/llmpro-amazon-mpnet.tar.gz
```

This creates `dataset/{dataset-name}/{dataset-name}.inter` and `.item` files. Interactions with ratings ≥ 4 are retained and iterative 5-core filtering is applied. Item descriptions combine title, sales type, and categories, encoded with frozen `sentence-transformers/all-mpnet-base-v2`.

Atomic files use tab-separated typed headers:

- `.inter`: `user_id:token`, `item_id:token`, `rating:float`, `timestamp:float`.
- `.item`: `item_id:token`, `description:token_seq`, `llm_embedding:token_seq`. Each embedding is stored as a Python list string, e.g. `[0.123456, -0.234567, ...]`.

To regenerate the data from raw Amazon atomic files:

```bash
python scripts/prepare_amazon_datasets.py \
  Amazon_Beauty Amazon_Toys_and_Games Amazon_Tools_and_Home_Improvement \
  --raw-root /path/to/raw/atomic/files --output-root dataset --encoders mpnet
```

The raw directory must contain each category's `.inter` and `.item` files, e.g. `Amazon_Beauty/Amazon_Beauty.inter`. Use `--mpnet-model /path/to/all-mpnet-base-v2` for a local encoder checkpoint.

## How to run

The best hyperparameters are provided in [configs/best_hyperparameters.json](configs/best_hyperparameters.json).

For example, run SGL-LLMPRO on Beauty:

```bash
CUDA_VISIBLE_DEVICES=0 python run_recbole.py \
  --model=SGL --dataset=amazon-beauty --opt=llmpro \
  --config_files=configs/main_experiment.yaml \
  --ae_tail_power=5 --ae_uniform_weight=1 --seed=2020 --gpu=0
```

Print or run all 45 LLMPRO experiments (3 backbones × 3 datasets × 5 seeds):

```bash
python experiments/run_main.py --gpu 0 --dry-run
python experiments/run_main.py --gpu 0
```

To run a subset, add e.g. `--models SGL --datasets amazon-beauty --seeds 2020`. The runner sets CPU thread limits and GPU IDs automatically.

To reproduce all Table 1 initialization settings, including the original backbones and LLMInit-Rand/Uni/Var:

```bash
python experiments/run_main.py --initializations none rand uni var llmpro --gpu 0
```

For a direct command, omit `--opt` for the original backbone or use `--opt=rand`, `--opt=uni`, or `--opt=var` for the corresponding LLMInit strategy.

For reproduction instructions of the baselines (LLMRec, RLMRec, QUEREC, AlphaRec, TextGCN, and TextGCN-MLP), please refer to their original papers and official implementations.
