#!/usr/bin/env python3
"""Converte o CSV de interações (uma linha por tripla SRO + snippet) em JSONL com
UM EXEMPLO POR SNIPPET, agrupando todas as triplas que compartilham o mesmo trecho.

Saída (uma linha por exemplo):
  {"id": "PMC3342268_s0", "pmcid": "PMC3342268", "text": "<snippet>",
   "triples": [{"s": "...", "r": "...", "o": "..."}]}

Depois rode make_splits.py sobre o JSONL gerado.

Uso:
  python csv_to_examples.py --input data/interacoes.csv --output data/raw_examples.jsonl
  # opcional: --require-term-match --max-distance 50 --require-in-text
"""
import argparse
import csv
import json
import re
import sys
from collections import OrderedDict

csv.field_size_limit(sys.maxsize)


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def in_text(name: str, text: str) -> bool:
    """True se o nome completo OU o primeiro token (gênero/táxon) aparece no texto."""
    t = text.lower()
    n = name.lower().strip()
    return n in t or n.split()[0] in t


def truthy(v: str) -> bool:
    return str(v).strip().lower() in {"true", "1", "yes", "sim"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--id-col", default="pmid", help="coluna com o PMCID (no seu CSV chama 'pmid')")
    ap.add_argument("--require-term-match", action="store_true",
                    help="manter só linhas com relation_term_matched == True")
    ap.add_argument("--max-distance", type=int, default=None,
                    help="descartar linhas com distance_chars maior que este valor")
    ap.add_argument("--require-in-text", action="store_true",
                    help="descartar triplas cujo sujeito/objeto não aparece no snippet")
    args = ap.parse_args()

    groups: "OrderedDict[tuple, list]" = OrderedDict()
    c = dict(rows=0, no_found=0, no_term=0, too_far=0, empty=0, not_in_text=0, dup=0)

    with open(args.input, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            c["rows"] += 1
            text = norm_ws(row.get("snippet", ""))
            if not text:
                c["empty"] += 1
                continue
            if not truthy(row.get("found", "True")):
                c["no_found"] += 1
                continue
            if args.require_term_match and not truthy(row.get("relation_term_matched", "True")):
                c["no_term"] += 1
                continue
            if args.max_distance is not None:
                try:
                    if int(row.get("distance_chars", 0)) > args.max_distance:
                        c["too_far"] += 1
                        continue
                except ValueError:
                    pass
            s, r, o = (row[k].strip() for k in ("subject", "relation", "object"))
            if args.require_in_text and not (in_text(s, text) and in_text(o, text)):
                c["not_in_text"] += 1
                continue
            triple = {"s": s, "r": r, "o": o}
            lst = groups.setdefault((row[args.id_col].strip(), text), [])
            if triple in lst:
                c["dup"] += 1
            else:
                lst.append(triple)

    per_article = {}
    n_triples = 0
    with open(args.output, "w", encoding="utf-8") as out:
        for (pmcid, text), triples in groups.items():
            k = per_article.get(pmcid, 0)
            per_article[pmcid] = k + 1
            out.write(json.dumps({"id": f"{pmcid}_s{k}", "pmcid": pmcid, "text": text,
                                  "triples": triples}, ensure_ascii=False) + "\n")
            n_triples += len(triples)

    print(f"Linhas lidas: {c['rows']}")
    print(f"Descartadas: sem found={c['no_found']}, sem term match={c['no_term']}, "
          f"longe={c['too_far']}, fora do texto={c['not_in_text']}, snippet vazio={c['empty']}, "
          f"triplas duplicadas={c['dup']}")
    print(f"Exemplos (snippets únicos): {len(groups)} | triplas: {n_triples} | artigos: {len(per_article)}")


if __name__ == "__main__":
    main()