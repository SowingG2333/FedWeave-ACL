# FedWeave

FedWeave code and FedClash reconstruction files for *FedWeave: Weaving Expertise across Languages in Federated Fine-Tuning*.

## Reconstruct FedClash

This repository provides split indices and multilingual instruction templates. The source examples, annotations and rendered data stay on your machine. Review [the source terms](DATA_LICENSES.md) before obtaining or using the datasets.

Use Python 3.10 and run the following commands from the repository root. Data preparation requires no model or GPU.

```bash
python -m pip install -r requirements.txt
python prepare_data.py
```

The script downloads 43 files from six pinned Hugging Face dataset revisions into `data/upstream/`. It verifies the downloaded files, renders all seven JSONL files and checks their SHA-256 digests against [the reference digests](data/sha256.json) before installing them under `data/fedclash/`. Both directories are ignored by Git.

To rebuild without network access, reuse the downloaded files with `python prepare_data.py --offline`. For a separate cache, add `--source-dir PATH`. Each source file belongs at `PATH/<source key>/<path>` as specified in [sources.json](data/sources.json). Run `python -m fedweave.data` to check split sizes, client assignments and held-out languages after reconstruction.

## Train and evaluate

Use a CUDA GPU with BF16 support for the paper models.

```bash
python -m fedweave.train --model Qwen/Qwen3-4B-Base \
    --partition a01 --seed 43 --output runs/qwen-a01-43
```

The runner simulates clients sequentially on one device. It aligns local clusters with rank-2 probes, then trains a rank-7 shared adapter, five rank-1 residual experts and a client-wise router for 25 rounds. It saves the final adapters and router in `fedweave.pt` and prints six-language test scores. To evaluate the saved model again, use the same backbone.

```bash
python -m fedweave.train --model Qwen/Qwen3-4B-Base \
    --evaluate runs/qwen-a01-43/fedweave.pt
```

`--model` accepts a Hugging Face model ID or a local snapshot directory. The paper uses seeds 43, 44 and 45 with the following base model revisions. Obtain model access separately and pass the corresponding local snapshot for an exact revision.

- `Qwen/Qwen3-4B-Base` at `906bfd4b4dc7f14ee4320094d8b41684abff8539`
- `meta-llama/Llama-3.2-3B` at `13afe5124825b4f3751f836b40dafda64c1ed062`

## FedClash

Each `data/fedclash/train-<partition>.jsonl` is a complete allocation of 4,320 examples to 32 clients. Choose one partition per run. The monolingual options are `task-iid`, `a05`, `a03` and `a01` (Task-IID and Dirichlet α = 0.5, 0.3 and 0.1). The bilingual option `bi-a01` reassigns the examples from `a01` while preserving client task and style counts.

Training rows include `client_id`. Each row contains the prompt, target, task, language, instruction style, source identifiers and scoring metadata. All partitions share `validation.jsonl` (320 examples) and `test.jsonl` (2,880 examples). English, Chinese, Russian and German participate in training. Spanish and Arabic appear only in the test set.

Each CSV in [data/indices](data/indices) preserves the row order of one reconstructed file. The fields identify the client, task, language and instruction style. `source_row` is the zero-based physical row in the pinned source file. For records with a separate benchmark ID, `example_index` preserves its numeric component. Blank client IDs denote test examples. The source split for each task is documented in [DATA_LICENSES.md](DATA_LICENSES.md).
