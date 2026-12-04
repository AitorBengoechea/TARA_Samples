"""Compare two NJOY exports by sample identity, provenance and exact ENDF bytes."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import BadZipFile, ZipFile


def _index(archive):
    names = archive.namelist()
    if len(names) != len(set(names)):
        raise ValueError("Duplicate ZIP member names.")
    manifest = json.loads(archive.read('manifest.json'))
    if manifest['engine'] != 'njoy':
        raise ValueError("Only native NJOY bundles are supported.")
    samples = manifest['samples']
    indexed = {record['sample_id']: record for record in samples}
    if not samples or len(indexed) != len(samples) or any(
            type(i) is not int or i <= 0 for i in indexed):
        raise ValueError("Invalid or duplicate stochastic sample IDs.")
    for record in samples:
        if (record['role'] != 'stochastic' or record['backend'] != 'njoy' or
                record['writer'] != 'native' or
                record['file'] != f"sample_{record['sample_id']:06d}.endf"):
            raise ValueError("Invalid native NJOY sample record.")
    if set(names) != {'manifest.json', *(record['file'] for record in samples)}:
        raise ValueError("Unexpected or missing ZIP members.")
    if manifest['ace_validation']['sample_id'] != min(indexed):
        raise ValueError("ACE validation sample differs from the first selected ID.")
    return manifest, indexed


def _digest(archive, name):
    digest = hashlib.sha256()
    with archive.open(name) as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def compare(first, second):
    with ZipFile(first) as a, ZipFile(second) as b:
        ma, sa = _index(a)
        mb, sb = _index(b)
        # Compare all common scientific provenance, including the ACE digest.
        pa = {k: v for k, v in ma.items() if k != 'samples'}
        pb = {k: v for k, v in mb.items() if k != 'samples'}
        provenance = sorted(k for k in pa.keys() | pb.keys()
                            if k not in pa or k not in pb or pa[k] != pb[k])
        common = sorted(sa.keys() & sb.keys())
        records = [i for i in common if sa[i] != sb[i]]
        different = []
        for i in common:
            if _digest(a, sa[i]['file']) != _digest(b, sb[i]['file']):
                different.append(i)
        result = {"first": str(first), "second": str(second),
                  "sample_count_first": len(sa), "sample_count_second": len(sb),
                  "identical_endf_count": len(common) - len(different),
                  "only_first_ids": sorted(sa.keys() - sb.keys()),
                  "only_second_ids": sorted(sb.keys() - sa.keys()),
                  "different_sample_records": records, "different_endf_ids": different,
                  "different_provenance_fields": provenance,
                  "same_sample_order": list(sa) == list(sb)}
        result['exact_match'] = (result['same_sample_order'] and not any(
            result[k] for k in ('only_first_ids', 'only_second_ids', 'different_sample_records',
                                'different_endf_ids', 'different_provenance_fields')))
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first', type=Path)
    parser.add_argument('second', type=Path)
    args = parser.parse_args()
    try:
        result = compare(args.first, args.second)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, BadZipFile) as error:
        parser.exit(2, f"error: {error}\n")
    print(json.dumps(result, indent=2))
    return 0 if result['exact_match'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
