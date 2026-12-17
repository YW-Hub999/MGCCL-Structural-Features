# MGCCL Structural Features

Python implementation of recipient-frequency entropy and star score for directed Ethereum EOA transfer networks. The package also computes the associated record and amount statistics and joins the extracted features to account attributes by address.

## Environment

Python 3.9 or later, NumPy and pandas.

```bash
python -m pip install -r requirements.txt
```

## Input

The edge table is a CSV with the following fields.

| Field | Meaning |
|---|---|
| `:START_ID` | Sender account address |
| `:END_ID` | Recipient account address |
| `count` | Number of transactions represented by an edge record; required only for count-weighted entropy |
| `sum` | Total transferred amount represented by a record; optional for amount statistics |

Keep directed edges and repeated records. Amounts must be nonnegative. Use the same address representation in the edge table and base attribute table. The base table must contain an `Address` column. Extracted features use `addr` as the address key.

The supplied examples are synthetic and do not contain benchmark results or account identifiers from the Ethereum datasets.

## Feature definitions

For sender i, let R(i) contain its distinct outgoing recipients. Let n(i,j) be the number of input rows from i to j. The default recipient-frequency entropy is

`H(i) = -sum_j p(i,j) log2(p(i,j))`, with `p(i,j) = n(i,j) / sum_j n(i,j)`.

The default mode is `edge_rows`. It counts input rows even when a row represents multiple transactions. In a table with one row per ordered sender–recipient pair, this entropy reduces to log2 of the distinct recipient count.

The star score uses the distinct outgoing neighbor set Gamma(u) of each recipient u. For k = |R(i)| > 1,

`S(i) = 1 - sum_{u in R(i)} |Gamma(u) intersection R(i)| / (k*(k-1) + 1e-12)`.

A sender with one distinct recipient has star score 1. Self-links are retained in the numerator and scores can therefore be negative. Accounts absent from the extracted sender table obtain zero for the appended features during the address-based left join.

The `all` feature set contains nine columns:

| Column | Description |
|---|---|
| out_deg | Number of outgoing edge records |
| num_unique_recv | Number of distinct recipients |
| recv_entropy | Recipient-frequency entropy |
| avg_amount | Mean of record amounts (`sum`) |
| std_amount | Population standard deviation of record amounts |
| gini_recv_amount | Gini coefficient of total amounts grouped by recipient |
| max_recv_share | Largest recipient share of total amount |
| star_k | Number of distinct recipients |
| starness | Star score |

If the `sum` column is absent, the three amount statistics are zero and `max_recv_share` uses the fraction of rows assigned to the most frequent recipient. `num_unique_recv` and `star_k` count the same quantity.

## Usage

Run the included example.

```bash
python extract_features.py --edge-file example/transactions.csv --output outputs/example_features.csv
python merge_eoa_features.py --base example/base_eoa.csv --features outputs/example_features.csv --output outputs/example_merged.csv
```

The corresponding reference outputs are `example/expected_features.csv` and `example/expected_merged.csv`.

For Phish, use the EOA-to-EOA transfer table and the base EOA attributes. The default `all` and `edge_rows` configuration is the Phish feature definition.

```bash
python extract_features.py --dataset Phish --dataset-root dataset --output outputs/phish_features.csv --report outputs/phish_extract.json
python merge_eoa_features.py --base dataset/node_hete_EOA.csv --features outputs/phish_features.csv --output outputs/phish_eoa.csv --report outputs/phish_merge.json
```

The same extractor can process the Ponzi EOA-to-EOA transfer table.

```bash
python extract_features.py --dataset Ponzi --dataset-root dataset --output outputs/ponzi_features.csv --report outputs/ponzi_extract.json
```

This command generates Ponzi EOA features for a separately specified input configuration. It does not establish that existing Ponzi model runs used these features.

For controlled feature comparisons, select only the desired columns.

```bash
python extract_features.py --dataset Ponzi --feature-set entropy --output outputs/ponzi_entropy.csv
python extract_features.py --dataset Ponzi --feature-set star --output outputs/ponzi_star.csv
python extract_features.py --dataset Ponzi --feature-set both --output outputs/ponzi_both.csv
```

All three commands operate on the same EOA transfer table. For a downstream comparison, merge the selected columns onto the same base EOA attributes and hold the data partition and training protocol fixed.

Count-weighted entropy is also available as an alternative definition using `n(i,j) = sum(count)` across rows from i to j.

```bash
python extract_features.py --dataset Phish --entropy-frequency transaction_count --output outputs/phish_count_weighted.csv
```

This option changes only the entropy weights. Amount statistics, row counts and star score keep their definitions. Use separately reported results for models trained with this option.

Each command writes to a new output path unless `--overwrite` is explicitly supplied. Input files cannot be used as output paths.

## Timing

The optional `--report` argument saves the actual input record count, output sender count, phase-level wall-clock times and peak process RSS in GiB where supported. The extraction report covers CSV reading, feature computation and output writing. The merge report covers address matching, zero filling and output writing. Run each command in a fresh process when collecting resource measurements. The code reads the selected edge table into memory. Memory and wall time depend on the input graph and machine. Full-graph costs require measurement on the appropriate full input.

## Validation

```bash
python -m unittest discover -s tests -v
```

Tests check formulas, feature subsets, the alternative weighting mode, zero-filling, data validation and the optional timing report.
