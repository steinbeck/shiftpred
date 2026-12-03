#!/usr/bin/env python3
"""Sealed holdout, NMRexp part: select records first published from 2024-01-01 by metadata only.

Reads ONLY the columns Filename (= DOI of the source SI), NMR_type and the row position of the
NMRexp parquet; shift text is never read. The publication year comes from the DOI pattern where
the publisher encodes it (ACS new-style, RSC, Wiley, Elsevier, MDPI, Beilstein, Thieme-year),
otherwise from Crossref (`published` date). Undated records are NOT sealed but listed separately
and excluded from every experiment as well (conservative).

Output (private, ponder):
  sealed/nmrexp_sealed_rows.txt   one row index per line (13C records with year >= 2024)
  sealed/nmrexp_undated_rows.txt  13C rows whose year could not be determined
  sealed/nmrexp_doi_years.tsv     doi, year, method
  sealed/nmrexp_sealed.sha256     sha256 of the sealed row list + the parquet's sha256
"""
import collections
import hashlib
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

import pyarrow.parquet as pq

PRIV = os.path.expanduser("~/shiftprediction-private")
PARQ = f"{PRIV}/raw/nmrexp/NMRexp_10to24_1_1004.parquet"
MDPI_BASE = {"molecules": 1995, "md": 2002, "ijms": 1999, "plants": 2011, "metabolites": 2010,
             "antibiotics": 2011, "toxins": 2008, "nu": 2008, "biom": 2010, "ph": 2003,
             "pharmaceuticals": 2007, "catal": 2010, "chemistry": 2018, "ijerph": 2003}


def year_from_doi(doi: str):
    d = doi.replace("_", "/", 1)
    m = re.match(r"10\.1021/[a-z]+\.[a-z]+\.(\d)c\d{5}", d)
    if m:
        return 2020 + int(m.group(1)), "acs-new"
    if re.match(r"10\.1021/[a-z]{2}\d", d):
        return 2000, "acs-old(<2020)"  # pre-2020 style; exact year irrelevant for the 2024 cut
    m = re.match(r"10\.1039/([a-d])(\d)", d)
    if m:
        letter, dig = m.group(1), int(m.group(2))
        base = {"b": 2000, "c": 2010, "d": 2020}.get(letter)
        if base is not None:
            return base + dig, "rsc"
    m = re.match(r"10\.1002/[a-z]+\.(20\d\d)\d+", d)
    if m:
        return int(m.group(1)), "wiley"
    m = re.match(r"10\.1016/j\.[a-z]+\.(20\d\d)\.", d)
    if m:
        return int(m.group(1)), "elsevier"
    m = re.match(r"10\.1016/[sS]\d{4}-\d{3}[\dxX]\((\d\d)\)", d)
    if m:
        y = int(m.group(1))
        return (1900 + y if y > 50 else 2000 + y), "elsevier-pii"
    m = re.match(r"10\.3390/([a-z]+)(\d{2})\d+", d)
    if m and m.group(1) in MDPI_BASE:
        return MDPI_BASE[m.group(1)] + int(m.group(2)), "mdpi"
    m = re.match(r"10\.3762/bjoc\.(\d+)\.", d)
    if m:
        return 2004 + int(m.group(1)), "beilstein"
    return None, None


def crossref_year(doi: str):
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi.replace("_", "/", 1))
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                msg = json.load(r)["message"]
            for key in ("published-print", "published-online", "published", "issued", "created"):
                parts = msg.get(key, {}).get("date-parts", [[None]])
                if parts and parts[0] and parts[0][0]:
                    return int(parts[0][0]), "crossref:" + key
            return None, "crossref:nodate"
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None, "crossref:404"
            time.sleep(3 * (attempt + 1))
        except Exception:  # noqa: BLE001
            time.sleep(3 * (attempt + 1))
    return None, "crossref:error"


def main():
    os.makedirs(f"{PRIV}/sealed", exist_ok=True)
    t = pq.read_table(PARQ, columns=["Filename", "NMR_type"])
    fn = t.column("Filename").to_pylist()
    ty = t.column("NMR_type").to_pylist()
    rows13 = [i for i, x in enumerate(ty) if x and "13C" in x]
    dois = sorted({fn[i] for i in rows13 if fn[i]})
    cache_path = f"{PRIV}/sealed/nmrexp_doi_years.tsv"
    years = {}
    if os.path.exists(cache_path):
        for line in open(cache_path):
            d, y, m = line.rstrip("\n").split("\t")
            years[d] = (int(y) if y else None, m)
    todo = []
    for d in dois:
        if d in years:
            continue
        y, m = year_from_doi(d)
        if y is not None:
            years[d] = (y, m)
        else:
            todo.append(d)
    print("13C rows", len(rows13), "DOIs", len(dois), "pattern-dated", len(years), "crossref", len(todo), flush=True)
    with open(cache_path, "w") as out:
        for d, (y, m) in years.items():
            out.write(f"{d}\t{y if y else ''}\t{m}\n")
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(8) as pool:
            for k, (d, (y, m)) in enumerate(zip(todo, pool.map(crossref_year, todo))):
                years[d] = (y, m)
                out.write(f"{d}\t{y if y else ''}\t{m}\n")
                out.flush()
                if k % 500 == 0:
                    print("crossref", k, len(todo), flush=True)
    sealed, undated = [], []
    for i in rows13:
        y = years.get(fn[i], (None, None))[0]
        if y is None:
            undated.append(i)
        elif y >= 2024:
            sealed.append(i)
    open(f"{PRIV}/sealed/nmrexp_sealed_rows.txt", "w").write("\n".join(map(str, sealed)) + "\n")
    open(f"{PRIV}/sealed/nmrexp_undated_rows.txt", "w").write("\n".join(map(str, undated)) + "\n")
    parq_sha = open(f"{PRIV}/raw/nmrexp/NMRexp.sha256").read().split()[0]
    h = hashlib.sha256(("\n".join(map(str, sealed)) + "\n" + parq_sha).encode()).hexdigest()
    open(f"{PRIV}/sealed/nmrexp_sealed.sha256", "w").write(h + "\n")
    meth = collections.Counter(m.split(":")[0] if m else None for _, m in years.values())
    print(json.dumps({"rows13C": len(rows13), "sealed_rows": len(sealed), "undated_rows": len(undated),
                      "sealed_dois": len({fn[i] for i in sealed}), "methods": meth, "commitment": h}))


if __name__ == "__main__":
    main()
