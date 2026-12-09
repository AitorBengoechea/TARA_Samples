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
    sequential = 'reference' in manifest
    report_layout = sequential and manifest['reference']['file'] == 'samples/sample_0.endf'
    prefix = 'samples/' if report_layout else ''
    for index, record in enumerate(samples, start=1):
        expected_file = (f"{prefix}sample_{index}.endf" if sequential
                         else f"sample_{record['sample_id']:06d}.endf")
        if (record['role'] != 'stochastic' or record['backend'] != 'njoy' or
                record['writer'] != 'native' or record['file'] != expected_file or
                (record.get('export_index') != index if sequential else 'export_index' in record)):
            raise ValueError("Invalid native NJOY sample record.")
    ace = manifest['ace_validation']
    if ace['sample_id'] != min(indexed):
        raise ValueError("ACE validation sample differs from the first selected ID.")
    if sequential:
        reference = manifest['reference']
        if (list(indexed) != sorted(indexed) or ace.get('export_index') != 1 or
                reference['sample_id'] != 0 or reference['export_index'] != 0 or
                reference['file'] != prefix + 'sample_0.endf' or reference['role'] != 'reference' or
                reference['backend'] != 'njoy' or reference['writer'] != 'native'):
            raise ValueError("Invalid native NJOY reference or export order.")
        indexed = {0: reference, **indexed}
    expected = {'manifest.json', *(record['file'] for record in indexed.values())}
    if report_layout:
        expected.add('report.html')
    if 'ensemble' in manifest:
        ensemble = manifest['ensemble']
        if (not report_layout or ensemble['file'] != 'ensemble.h5'
                or 'ensemble.h5' not in names
                or _digest(archive, 'ensemble.h5') != ensemble['sha256']):
            raise ValueError("Portable ensemble member checksum or layout mismatch.")
        expected.add('ensemble.h5')
        script = ensemble.get('export_script')
        if script is not None:
            if (script.get('file') != 'export_ensemble' or 'export_ensemble' not in names
                    or _digest(archive, 'export_ensemble') != script.get('sha256')):
                raise ValueError("Portable export script checksum or layout mismatch.")
            expected.add('export_ensemble')
    if set(names) != expected:
        raise ValueError("Unexpected or missing ZIP members.")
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
        # Compare ENDF scientific provenance; optional ensemble bytes are
        # independently checked by _index, not treated as ENDF differences.
        pa = {k: v for k, v in ma.items() if k not in ('samples', 'reference', 'ensemble')}
        pb = {k: v for k, v in mb.items() if k not in ('samples', 'reference', 'ensemble')}
        provenance = sorted(k for k in pa.keys() | pb.keys()
                            if k not in pa or k not in pb or pa[k] != pb[k])
        common = sorted(sa.keys() & sb.keys())
        # Layout-only paths and the human-readable report are not scientific differences.
        def scientific_record(record):
            return {**record, 'file': Path(record['file']).name}

        records = [i for i in common if scientific_record(sa[i]) != scientific_record(sb[i])]
        different = []
        for i in common:
            if _digest(a, sa[i]['file']) != _digest(b, sb[i]['file']):
                different.append(i)
        result = {"first": str(first), "second": str(second),
                  "sample_count_first": len(sa) - (0 in sa), "sample_count_second": len(sb) - (0 in sb),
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
