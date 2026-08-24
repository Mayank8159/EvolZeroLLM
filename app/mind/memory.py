from __future__ import annotations

import json
import os
import sqlite3
import time
import uuid


class LocalMemory:
    def __init__(self, path: str):
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT NOT NULL)"
        )
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS events ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT,"
            "ts TEXT NOT NULL, kind TEXT NOT NULL, payload TEXT NOT NULL)"
        )
        self._conn.commit()

    def get_state(self, key: str, default=None):
        row = self._conn.execute("SELECT v FROM kv WHERE k=?", (f"ST#{key}",)).fetchone()
        if row is None:
            return default
        try:
            return json.loads(row[0])
        except json.JSONDecodeError:
            return default

    def set_state(self, key: str, value) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO kv (k, v) VALUES (?, ?)",
            (f"ST#{key}", json.dumps(value)),
        )
        self._conn.commit()

    def add_event(self, kind: str, payload: dict) -> None:
        ts = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())
        self._conn.execute(
            "INSERT INTO events (ts, kind, payload) VALUES (?, ?, ?)",
            (ts, kind, json.dumps(payload)),
        )
        self._conn.commit()

    def recent_events(self, limit: int = 10) -> list[dict]:
        rows = self._conn.execute(
            "SELECT ts, kind, payload FROM events ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        out = []
        for ts, kind, payload in reversed(rows):
            rec = json.loads(payload)
            rec.setdefault("ts", ts)
            rec.setdefault("kind", kind)
            out.append(rec)
        return out

    def set_fact(self, key: str, value: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO kv (k, v) VALUES (?, ?)",
            (f"FACT#{key}", value),
        )
        self._conn.commit()

    def get_facts(self) -> dict[str, str]:
        rows = self._conn.execute(
            "SELECT k, v FROM kv WHERE k LIKE 'FACT#%'"
        ).fetchall()
        return {k[5:]: v for k, v in rows}

    def reset(self) -> None:
        self._conn.execute("DELETE FROM kv")
        self._conn.execute("DELETE FROM events")
        self._conn.commit()


class DynamoMemory:
    STATE_SK = "ST#core"

    def __init__(self, table_name: str, region: str | None = None):
        import boto3

        self._table = boto3.resource("dynamodb", region_name=region).Table(table_name)
        self._pk = "agent:default"

    def _put(self, sk: str, item: dict, ttl_days: int | None = None) -> None:
        rec = {"pk": self._pk, "sk": sk, **item}
        if ttl_days:
            rec["expires"] = int(time.time()) + ttl_days * 86400
        self._table.put_item(Item=rec)

    def get_state(self, key: str, default=None):
        resp = self._table.get_item(Key={"pk": self._pk, "sk": f"ST#{key}"})
        item = resp.get("Item")
        return json.loads(item["data"]) if item and "data" in item else default

    def set_state(self, key: str, value) -> None:
        self._put(f"ST#{key}", {"data": json.dumps(value)})

    def add_event(self, kind: str, payload: dict) -> None:
        ts = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())
        sk = f"EV#{ts}#{uuid.uuid4().hex[:8]}"
        payload = {**payload, "ts": ts, "kind": kind}
        self._put(sk, {k: (v if isinstance(v, (str, int, float)) else json.dumps(v)) for k, v in payload.items()}, ttl_days=30)

    def recent_events(self, limit: int = 10) -> list[dict]:
        from boto3.dynamodb.conditions import Key

        resp = self._table.query(
            KeyConditionExpression=Key("pk").eq(self._pk) & Key("sk").begins_with("EV#"),
            ScanIndexForward=False,
            Limit=limit,
        )
        items = list(reversed(resp.get("Items", [])))
        out = []
        for it in items:
            rec = {}
            for k, v in it.items():
                if k in ("pk", "sk", "expires"):
                    continue
                if isinstance(v, str) and v[:1] in "{[":
                    try:
                        v = json.loads(v)
                    except json.JSONDecodeError:
                        pass
                rec[k] = v
            out.append(rec)
        return out

    def set_fact(self, key: str, value: str) -> None:
        self._put(f"FACT#{key}", {"value": value})

    def get_facts(self) -> dict[str, str]:
        from boto3.dynamodb.conditions import Key

        resp = self._table.query(
            KeyConditionExpression=Key("pk").eq(self._pk) & Key("sk").begins_with("FACT#"),
        )
        return {
            it["sk"][5:]: it.get("value", "")
            for it in resp.get("Items", [])
        }

    def reset(self) -> None:
        from boto3.dynamodb.conditions import Key

        while True:
            resp = self._table.scan(FilterExpression=Key("pk").eq(self._pk), Limit=200)
            items = resp.get("Items", [])
            if not items:
                break
            with self._table.batch_writer() as bw:
                for it in items:
                    bw.delete_item(Key={"pk": it["pk"], "sk": it["sk"]})
            if len(items) < 200:
                break


def make_memory(settings):
    if settings.state_backend == "dynamodb":
        if not settings.table_name:
            raise ValueError("TABLE_NAME required when STATE_BACKEND=dynamodb")
        return DynamoMemory(settings.table_name, settings.region)
    return LocalMemory(settings.state_path)
