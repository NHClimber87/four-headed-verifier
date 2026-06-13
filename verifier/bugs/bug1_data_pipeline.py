"""Data pipeline processor — ingests CSV records, validates, transforms, writes output."""
import csv
import os
import threading

_cache = {}
_lock = threading.Lock()


def read_records(filepath):
    """Read CSV records from disk."""
    fh = open(filepath, "r")  # BUG-A (line 12): resource leak — file handle never closed
    reader = csv.DictReader(fh)
    records = []
    for row in reader:
        records.append(row)
    return records


def validate_record(record, schema):
    """Validate a single record against schema."""
    errors = []
    for field, rules in schema.items():
        value = record.get(field)
        if rules.get("required") and value is None:
            errors.append(f"missing required field: {field}")
        if value is not None and rules.get("max_length"):
            if len(value) > rules["max_length"]:  # BUG-B (line 27): crashes on non-string values (int has no len())
                errors.append(f"{field} exceeds max length")
        if value is not None and rules.get("min_value"):
            if float(value) <= rules["min_value"]:  # BUG-C (line 30): should be < not <= (off-by-one, excludes valid boundary)
                errors.append(f"{field} below minimum")
    return errors


def transform_batch(records, transform_fn):
    """Apply transform to a batch of records."""
    results = []
    for i in range(1, len(records)):  # BUG-D (line 37): starts at 1, skips first record
        try:
            result = transform_fn(records[i])
            results.append(result)
        except Exception:
            pass  # BUG-E (line 41): silently swallows transform errors, data loss invisible
    return results


def cached_lookup(key):
    """Thread-safe cached lookup."""
    if key in _cache:  # BUG-F (line 47): TOCTOU race — check-then-act without lock
        return _cache[key]
    with _lock:
        result = _expensive_fetch(key)
        _cache[key] = result
    return result


def _expensive_fetch(key):
    """Simulate expensive external lookup."""
    return {"key": key, "data": f"fetched_{key}"}


def write_output(records, output_path):
    """Write processed records to output CSV."""
    if not records:
        return
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=records[0].keys())
        writer.writeheader()
        for record in records:
            writer.writerow(record)


def run_pipeline(input_path, output_path, schema, transform_fn):
    """Main pipeline entry point."""
    records = read_records(input_path)
    valid = []
    for r in records:
        errs = validate_record(r, schema)
        if not errs:
            valid.append(r)
    transformed = transform_batch(valid, transform_fn)
    write_output(transformed, output_path)
    return len(transformed)
