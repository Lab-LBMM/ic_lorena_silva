#!/usr/bin/env python3
"""Extrai trechos candidatos (formiga + microrganismo) de artigos do BioC-PMC.

Fluxo:
1. Obtém PMCIDs: de um arquivo (--pmcids), de uma busca no Europe PMC (--europepmc-query),
   ou diretamente dos arquivos já salvos em cache (--cache-dir) caso nenhuma fonte seja passada.
2. Carrega cada artigo em BioC JSON do cache local (ou baixa da API do NCBI se ausente).
3. Filtra apenas as seções permitidas (Abstract, Discussão e Conclusão).
4. Divide em frases, roda Regex e (opcionalmente) TaxoNERD, monta janelas de N frases e
   mantém as que citam formiga E microrganismo (ou múltiplos táxons relevantes).
5. Grava JSONL de candidatos SEM triplas (para anotação). NÃO passe este arquivo ao
   make_splits.py antes de anotar: sem o campo 'triples' ele não é um dataset de treino.

Uso (reprocessando apenas o cache local):
  .venv-taxonerd/bin/python scripts/experiments/extract_candidates.py \
      --cache-dir data/interim/bioc_cache \
      --exclude-pmcids data/globi_pmcids.txt \
      --output data/interim/candidates.jsonl \
      --use-taxonerd --taxonerd-model en_ner_eco_md
"""
import argparse
import json
import random
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

BIOC_URL = "https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/BioC_json/{pmcid}/unicode"
EPMC_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
DEFAULT_QUERY = ('(Formicidae OR ants) AND (fungus OR fungi OR bacteria OR microbiome OR symbiont '
                 'OR pathogen) AND OPEN_ACCESS:y')

# Pontos de partida (incompletos de propósito): substitua por listas completas.
ANT_GENERA = """Acromyrmex Atta Camponotus Formica Lasius Solenopsis Linepithema Myrmica Pheidole
Crematogaster Cephalotes Tetraponera Pseudomyrmex Oecophylla Cardiocondyla Trachymyrmex Apterostigma
Cyphomyrmex Mycocepurus Sericomyrmex Atta Paratrechina Nylanderia Messor Pogonomyrmex Leptothorax
Temnothorax Ectatomma Neoponera Odontomachus Anochetus Dinoponera Paraponera Azteca Dolichoderus
Tapinoma Iridomyrmex Monomorium Tetramorium Aphaenogaster Rhytidoponera Platythyrea Harpegnathos
Diacamma Ooceraea Cerapachys Eciton Neivamyrmex Dorylus Aenictus Technomyrmex Prenolepis Plagiolepis
Cataglyphis Polyrhachis Colobopsis Myrmecocystus Trachymyrmex Mycetomoellerius""".split()

MICROBE_TERMS = """fung* bacteri* yeast* microb* symbiont* pathogen* parasit* mycorrhiz* actinobacteri*
Ophiocordyceps Cordyceps Metarhizium Beauveria Escovopsis Pseudonocardia Wolbachia Blochmannia
Burkholderia Streptomyces Leucoagaricus Leucocoprinus Trichoderma Aspergillus Candida Rickettsia
Spiroplasma Bartonella Serratia Pseudomonas Bacillus Entomophthora Pandora Hirsutella Isaria
Tolypocladium Lecanicillium Fusarium Penicillium Cladosporium Rhizopus Mucor Laboulbenia Rickia
Herpomyces Eurotiales Chaetothyriales Capnodiales""".split()

ANT_WORDS = r"\b(?:formicidae|formicids?|ants?)\b"

# Mantém exclusivamente Abstract, Discussão e Conclusão (incluindo variações do padrão BioC)
ALLOWED_SECTIONS = {"ABSTRACT", "DISCUSS", "DISCUSSION", "CONCL", "CONCLUSION"}
SKIP_TYPES = {"ref", "table", "table_caption", "table_footnote", "footnote", "front", "title"}

NO_SPLIT_AFTER = re.compile(r"(?:\b[A-Z]|\bet al|\bsp|\bspp|\bvar|\bsubsp|\bFig|\bfig|\bcf|\bno|\bvs)\.$")


def load_taxonerd(model_name="en_ner_eco_md"):
    """Carrega o modelo TaxoNERD sob demanda."""
    try:
        from taxonerd import TaxoNERD
    except ImportError:
        sys.exit(
            "Erro: TaxoNERD não instalado. Rode usando o ambiente .venv-taxonerd."
        )
    print(f"Carregando modelo TaxoNERD ({model_name})...", file=sys.stderr)
    ner = TaxoNERD(prefer_gpu=False)
    return ner.load(model=model_name)


def load_terms(path, default):
    if path:
        return [l.strip() for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    return default


def term_regex(terms, ignore_case):
    parts = []
    for t in sorted(set(terms), key=len, reverse=True):
        parts.append(re.escape(t[:-1]) + r"\w*" if t.endswith("*") else re.escape(t))
    return re.compile(r"\b(?:" + "|".join(parts) + r")\b", re.I if ignore_case else 0)


def split_sentences(text):
    pieces = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])", text)
    out = []
    for p in pieces:
        if out and NO_SPLIT_AFTER.search(out[-1]):
            out[-1] += " " + p
        else:
            out.append(p)
    return [s.strip() for s in out if s.strip()]


def http_get(url, retries=3):
    req = urllib.request.Request(url, headers={"User-Agent": "ic-lbmm-extractor/1.0"})
    for i in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read().decode("utf-8")
        except Exception:  # noqa: BLE001
            if i == retries - 1:
                raise
            time.sleep(2 * (i + 1))
    return ""


def search_europepmc(query, max_articles):
    if query == "default":
        query = DEFAULT_QUERY
    ids, cursor = [], "*"
    while len(ids) < max_articles:
        params = urllib.parse.urlencode({"query": query, "format": "json", "resultType": "lite",
                                         "pageSize": 100, "cursorMark": cursor})
        data = json.loads(http_get(f"{EPMC_URL}?{params}"))
        results = data.get("resultList", {}).get("result", [])
        ids += [r["pmcid"] for r in results if r.get("pmcid")]
        nxt = data.get("nextCursorMark")
        if not results or not nxt or nxt == cursor:
            break
        cursor = nxt
        time.sleep(0.3)
    return list(dict.fromkeys(ids))[:max_articles]


def get_article(pmcid, cache_dir):
    f = cache_dir / f"{pmcid}.json"

    def validate_bioc(data):
        if not isinstance(data, list) or not data:
            raise ValueError("BioC inválido: raiz deve ser uma lista não vazia")
        valid_collections = []
        for collection in data:
            if not isinstance(collection, dict):
                continue
            documents = collection.get("documents")
            if not isinstance(documents, list):
                continue
            valid_documents = [
                doc for doc in documents
                if isinstance(doc, dict) and isinstance(doc.get("passages"), list)
            ]
            if valid_documents:
                valid_collections.append(collection)
        if not valid_collections:
            raise ValueError("BioC inválido: nenhuma coleção com documentos/passages válidos")
        return data

    if f.exists():
        try:
            cached = json.loads(f.read_text(encoding="utf-8"))
            return validate_bioc(cached)
        except (json.JSONDecodeError, ValueError, TypeError) as e:
            print(f"[cache inválido] {pmcid}: {e}", file=sys.stderr)
            f.unlink(missing_ok=True)

    raw = http_get(BIOC_URL.format(pmcid=pmcid))
    if not raw or not raw.strip():
        raise ValueError("Resposta vazia da API BioC")

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        preview = raw[:200].replace("\n", " ")
        raise ValueError(f"Resposta não JSON da API BioC: {preview}")

    data = validate_bioc(data)
    f.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    time.sleep(0.4)
    return data


def passages(data):
    """Aceita lista de coleções ou uma coleção; devolve (section, type, text) apenas das seções permitidas."""
    colls = data if isinstance(data, list) else [data]
    for c in colls:
        for d in c.get("documents", []):
            for p in d.get("passages", []):
                inf = p.get("infons", {})
                sec = str(inf.get("section_type", "")).upper()
                typ = str(inf.get("type", "")).lower()
                if sec not in ALLOWED_SECTIONS or typ in SKIP_TYPES or not p.get("text"):
                    continue
                yield sec, typ, p["text"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pmcids", type=Path, help="arquivo com um PMCID por linha")
    ap.add_argument("--europepmc-query", help="consulta do Europe PMC, ou 'default'")
    ap.add_argument("--max-articles", type=int, default=300)
    ap.add_argument("--exclude-pmcids", type=Path, help="PMCIDs a ignorar (ex.: artigos do GloBI/teste)")
    ap.add_argument("--cache-dir", type=Path, default=Path("data/interim/bioc_cache"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--window", type=int, default=2, help="frases por janela (default 2)")
    ap.add_argument("--min-chars", type=int, default=60)
    ap.add_argument("--max-chars", type=int, default=1500)
    ap.add_argument("--max-per-article", type=int, default=10, help="candidatos por artigo")
    ap.add_argument("--ant-genera", help="arquivo com gêneros de formigas (um por linha)")
    ap.add_argument("--microbe-terms", help="arquivo com termos de microrganismos (um por linha)")
    ap.add_argument("--use-taxonerd", action="store_true",
                    help="usa TaxoNERD para ampliar detecção de táxons além do Regex")
    ap.add_argument("--taxonerd-model", default="en_ner_eco_md",
                    help="modelo spaCy do TaxoNERD (default: en_ner_eco_md)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ids = []
    if args.pmcids:
        ids += [l.strip() for l in args.pmcids.read_text().splitlines() if l.strip()]
    if args.europepmc_query:
        ids += search_europepmc(args.europepmc_query, args.max_articles)
    # Se nenhuma fonte externa for passada, lê diretamente os artigos já salvos no cache local
    if not ids and args.cache_dir.exists():
        ids = [p.stem for p in sorted(args.cache_dir.glob("PMC*.json"))]

    ids = list(dict.fromkeys(i if i.startswith("PMC") else f"PMC{i}" for i in ids))
    if args.exclude_pmcids and args.exclude_pmcids.exists():
        ex = {l.strip() for l in args.exclude_pmcids.read_text().splitlines() if l.strip()}
        ids = [i for i in ids if i not in ex]
    if not ids:
        sys.exit("Nenhum PMCID encontrado. Verifique --cache-dir, --pmcids ou --europepmc-query.")

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    genera = load_terms(args.ant_genera, ANT_GENERA)
    ant_re = re.compile(ANT_WORDS, re.I)
    genus_re = term_regex(genera, ignore_case=False)
    mic_re = term_regex(load_terms(args.microbe_terms, MICROBE_TERMS), ignore_case=True)

    nlp = load_taxonerd(args.taxonerd_model) if args.use_taxonerd else None

    rng = random.Random(args.seed)
    n_art = n_fail = n_cand = 0

    with args.output.open("w", encoding="utf-8") as out:
        for pmcid in ids:
            try:
                data = get_article(pmcid, args.cache_dir)
            except Exception as e:  # noqa: BLE001
                n_fail += 1
                print(f"[aviso] {pmcid}: {e}", file=sys.stderr)
                continue
            n_art += 1
            cands = []

            for sec, typ, text in passages(data):
                sents = split_sentences(text)
                if not sents:
                    continue

                # Extrai entidades do TaxoNERD em lote por parágrafo
                sent_taxa = [set() for _ in sents]
                if nlp is not None:
                    for idx, doc in enumerate(nlp.pipe(sents, batch_size=32)):
                        sent_taxa[idx] = {ent.text.strip() for ent in doc.ents if ent.text.strip()}

                i = 0
                while i < len(sents):
                    win_sents = sents[i:i + args.window]
                    win = " ".join(win_sents)

                    if not (args.min_chars <= len(win) <= args.max_chars):
                        i += 1
                        continue

                    ants = set(m.group(0) for m in ant_re.finditer(win)) | set(m.group(0) for m in genus_re.finditer(win))
                    mics = set(m.group(0) for m in mic_re.finditer(win))
                    mics -= ants

                    taxa = set()
                    if nlp is not None:
                        for t_set in sent_taxa[i:i + args.window]:
                            taxa |= t_set

                    classic_match = bool(ants and mics)
                    hybrid_match = bool(
                        nlp is not None
                        and len(taxa) >= 2
                        and (ants or mics)
                    )

                    if classic_match or hybrid_match:
                        cand = {
                            "pmcid": pmcid,
                            "section": sec or typ,
                            "text": win,
                            "ant_hits": sorted(ants),
                            "microbe_hits": sorted(mics),
                        }
                        if nlp is not None:
                            cand["taxonerd_hits"] = sorted(taxa)

                        cands.append(cand)
                        i += args.window  # janelas sem sobreposição
                    else:
                        i += 1

            rng.shuffle(cands)
            for k, c in enumerate(cands[:args.max_per_article]):
                c["id"] = f"{pmcid}_c{k}"
                out.write(json.dumps(c, ensure_ascii=False) + "\n")
                n_cand += 1

    print(f"Artigos processados: {n_art} (falhas: {n_fail}) | candidatos gravados: {n_cand} -> {args.output}")


if __name__ == "__main__":
    main()