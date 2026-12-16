"""Schema reconciliation shared by the daily extract and the historical backfill.

Both write into the same parquet folder, so a field must get the same type from both.
Deriving that type here — rather than letting each path infer its own — is what keeps
them identical: pandas degrades a nulled int64 to double, Arrow does not.
"""

# pyarrow gives the type and schema objects used below.
import pyarrow as pa


def merge_types(left: pa.DataType, right: pa.DataType) -> pa.DataType:
    """Reconcile one field's type across two log files.
    Arrow infers timestamp only when every value in a file is offset-free, so the same
    field arrives typed differently; anything irreconcilable falls back to string."""
    # Same type on both sides: nothing to change.
    if left.equals(right):
        return left
    # A null type means the field had only nulls. Use the type of the other side.
    if pa.types.is_null(left):
        return right
    if pa.types.is_null(right):
        return left
    # Both are structs (nested records): merge their fields one by one.
    if pa.types.is_struct(left) and pa.types.is_struct(right):
        # Start with the left fields, by name.
        merged = {field.name: field.type for field in left}
        # Merge a field that is on both sides. Add a field that is only on the right.
        for field in right:
            merged[field.name] = (merge_types(merged[field.name], field.type)
                                  if field.name in merged else field.type)
        # Build the merged struct from the merged fields.
        return pa.struct([pa.field(name, dtype) for name, dtype in merged.items()])
    # Both are lists: merge the type of the list items.
    if pa.types.is_list(left) and pa.types.is_list(right):
        return pa.list_(merge_types(left.value_type, right.value_type))
    # Two integer types of any size: use int64.
    if pa.types.is_integer(left) and pa.types.is_integer(right):
        return pa.int64()
    # An integer mixed with a float: use float64, which holds both.
    if ((pa.types.is_integer(left) or pa.types.is_floating(left))
            and (pa.types.is_integer(right) or pa.types.is_floating(right))):
        return pa.float64()
    # Any other mix, e.g. timestamp and string: fall back to string.
    return pa.string()


def as_text(dtype: pa.DataType) -> pa.DataType:
    """Turn every timestamp/date into string, recursing through structs and lists.
    Both paths store these as strings, and parquet folders are read as one set."""
    # Timestamps and dates become string.
    if pa.types.is_timestamp(dtype) or pa.types.is_date(dtype):
        return pa.string()
    # Structs: convert the type of each field the same way.
    if pa.types.is_struct(dtype):
        return pa.struct([pa.field(f.name, as_text(f.type)) for f in dtype])
    # Lists: convert the type of the list items.
    if pa.types.is_list(dtype):
        return pa.list_(as_text(dtype.value_type))
    # Other types stay as they are.
    return dtype


def unify_schemas(schemas: list[pa.Schema]) -> pa.Schema:
    """Merge every log file's schema into one that all of them can be read into."""
    # Map of field name -> merged type, in the order the fields are first seen.
    merged: dict[str, pa.DataType] = {}
    # Go through every field of every schema.
    for schema in schemas:
        for field in schema:
            # Merge with the type seen before, or keep the new type if the field is new.
            merged[field.name] = (merge_types(merged[field.name], field.type)
                                  if field.name in merged else field.type)
    # Build the final schema. Timestamps and dates become string.
    return pa.schema([pa.field(name, as_text(dtype)) for name, dtype in merged.items()])


def flatten_schema(schema: pa.Schema) -> pa.Schema:
    """The dotted, struct-free schema that flattening a table with this schema produces."""
    # Make an empty table with this schema. It has no rows, so this is cheap.
    table = pa.Table.from_pylist([], schema=schema)
    # Flatten one struct level at a time until no struct columns remain.
    # Flatten = nested fields become separate 'parent.child' columns.
    while any(pa.types.is_struct(field.type) for field in table.schema):
        table = table.flatten()
    # Return the schema of the flat table.
    return table.schema


def storage_schema(schema: pa.Schema) -> pa.Schema:
    """What _sanitise_df yields: numbers and booleans keep their type, the rest becomes text.
    Booleans must survive — the transform does ~df[...] and clean compares == False."""
    # keep() is True for integer, float and boolean types.
    def keep(dtype: pa.DataType) -> bool:
        return pa.types.is_integer(dtype) or pa.types.is_floating(dtype) or pa.types.is_boolean(dtype)

    # Keep the type of number and boolean fields. Change every other field to string.
    return pa.schema([
        pa.field(field.name, field.type if keep(field.type) else pa.string())
        for field in schema
    ])


def conform(table: pa.Table, schema: pa.Schema) -> pa.Table:
    """Reshape a table to the unified schema, filling absent columns with nulls."""
    # Collect one column for each field of the target schema.
    columns = []
    for field in schema:
        # The table has this column: cast it when its type differs from the target type.
        if field.name in table.column_names:
            column = table.column(field.name)
            columns.append(column if column.type == field.type else column.cast(field.type))
        # The table does not have this column: add a column of nulls with the target type.
        else:
            columns.append(pa.chunked_array([pa.nulls(table.num_rows, field.type)]))
    # Build the new table with the column order and types of the target schema.
    return pa.Table.from_arrays(columns, schema=schema)
