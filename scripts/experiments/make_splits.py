#!/usr/bin/env python3
"""Congela o dataset de fine-tuning: divide POR ARTIGO (PMCID), com seed fixa,
grava train/val/test.jsonl, splits.json e um manifest com hashes SHA-256.

Uso:
  python make_splits.py --input data/raw_examples.jsonl --output-dir data \
      --id-field id --group-field pmcid --seed 42 --ratios 0.8 0.1 0.1

Cada linha do JSONL de entrada deve ter, no mínimo, um campo de grupo (PMCID).
Exemplo:
  {"id": "PMC123_s4", "pmcid": "PMC123", "text": "...", "triples": [{"s": "...", "r": "...", "o": "..."}]}
Linhas com "triples": [] (exemplos negativos) são mantidas.
"""
import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, type=Path, help="JSONL com todos os exemplos")
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--group-field", default="pmcid", help="campo usado para agrupar (default: pmcid)")
    ap.add_argument("--id-field", default="id", help="campo com ID único do exemplo (default: id)")
    ap.add_argument("--triples-field", default="triples", help="campo com as triplas SRO (default: triples)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratios", type=float, nargs=3, default=[0.8, 0.1, 0.1],
                    metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--exclude-groups", type=Path, default=None,
                    help="arquivo texto (um PMCID por linha) a manter FORA do treino/val "
                         "(ex.: artigos do GloBI usados como padrão-ouro); vão todos para o test")
    args = ap.parse_args()

    if abs(sum(args.ratios) - 1.0) > 1e-6:
        sys.exit("As proporções devem somar 1.0")

    # 1. Ler e agrupar
    groups = defaultdict(list)
    n_rows = 0
    with args.input.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if args.group_field not in row:
                sys.exit(f"Linha {lineno}: campo '{args.group_field}' ausente")
            groups[row[args.group_field]].append(row)
            n_rows += 1

    # 2. Verificar IDs duplicados
    ids = [r.get(args.id_field) for rows in groups.values() for r in rows]
    if args.id_field and None not in ids:
        dup = [k for k, v in Counter(ids).items() if v > 1]
        if dup:
            sys.exit(f"IDs duplicados ({len(dup)}), ex.: {dup[:5]}")

    # 3. Dividir os grupos (determinístico: ordena e embaralha com seed)
    forced_test = set()
    if args.exclude_groups:
        forced_test = {l.strip() for l in args.exclude_groups.read_text().splitlines() if l.strip()}
        forced_test &= set(groups)

    pool = sorted(g for g in groups if g not in forced_test)
    random.Random(args.seed).shuffle(pool)

    n = len(pool)
    r_train, r_val, _ = args.ratios
    n_train = round(n * r_train)
    n_val = round(n * r_val)
    split_groups = {
        "train": pool[:n_train],
        "val": pool[n_train:n_train + n_val],
        "test": pool[n_train + n_val:] + sorted(forced_test),
    }

    # 4. Garantir que não há vazamento
    sets = {k: set(v) for k, v in split_groups.items()}
    assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"]), \
        "Vazamento: mesmo artigo em mais de um conjunto"

    # 5. Gravar
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": args.seed, "ratios": args.ratios, "input": str(args.input),
                "input_sha256": sha256_file(args.input), "files": {}}
    stats = {}
    for name, gs in split_groups.items():
        rows = [r for g in sorted(gs) for r in groups[g]]
        out = args.output_dir / f"{name}.jsonl"
        with out.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        neg = sum(1 for r in rows if not r.get(args.triples_field))
        stats[name] = {"articles": len(gs), "examples": len(rows), "negative_examples": neg}
        manifest["files"][out.name] = sha256_file(out)

    (args.output_dir / "splits.json").write_text(
        json.dumps({"seed": args.seed, **{k: sorted(v) for k, v in split_groups.items()}},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    manifest["stats"] = stats
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Total: {n_rows} exemplos em {len(groups)} artigos (seed={args.seed})")
    for name, s in stats.items():
        print(f"  {name:5s}: {s['articles']:5d} artigos | {s['examples']:6d} exemplos | {s['negative_examples']} negativos")
    print("Hashes:")
    for fn, h in manifest["files"].items():
        print(f"  {h}  {fn}")


if __name__ == "__main__":
    main()