"""Neutral teaching World. Never registered in the production seed manifest."""
from generation.core import Tool
from generation.world import World


def world():
    return World("demo", 1, [
        {"name": "records", "columns": [{"name": "record_id", "type": "TEXT"},
             {"name": "name", "type": "TEXT"}, {"name": "value", "type": "INTEGER"},
             {"name": "location", "type": "TEXT"}],
         "rows": [{"record_id": "R-1", "name": "sample", "value": 3, "location": "center"}]},
        {"name": "locations", "columns": [{"name": "name", "type": "TEXT"}],
         "rows": [{"name": "center"}, {"name": "east"}, {"name": "west"}]},
    ], [
        Tool("list_records", {}, 'def run(conn):\n    return [dict(r) for r in conn.execute("SELECT * FROM records")]', "List records and their current values and locations."),
        Tool("list_locations", {}, 'def run(conn):\n    return [r[0] for r in conn.execute("SELECT name FROM locations")]', "List all usable locations."),
        Tool("set_value", {"properties": {"record_id": {"type": "string"}, "value": {"type": "integer"}}, "required": ["record_id", "value"]},
             'def run(conn, record_id, value):\n    if not conn.execute("SELECT 1 FROM records WHERE record_id=?", (record_id,)).fetchone():\n        return {"error": "Unknown record"}\n    conn.execute("UPDATE records SET value=? WHERE record_id=?", (value,record_id))\n    return {"value": value}', "Set a record value.", writes=True),
        Tool("move_record", {"properties": {"record_id": {"type": "string"}, "location": {"type": "string"}}, "required": ["record_id", "location"]},
             'def run(conn, record_id, location):\n    if not conn.execute("SELECT 1 FROM records WHERE record_id=?",(record_id,)).fetchone() or not conn.execute("SELECT 1 FROM locations WHERE name=?",(location,)).fetchone():\n        return {"error": "Unknown record or location"}\n    conn.execute("UPDATE records SET location=? WHERE record_id=?", (location,record_id))\n    return {"location": location}', "Move a record to an existing location.", writes=True),
    ], seed_table="records")
