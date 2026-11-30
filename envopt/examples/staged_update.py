"""Wrap a write, add a tool and check actual committed effects, not one route."""
from generation.core import Result, Tool
from generation.scene import Scene


class StagedUpdate(Scene):
    WHY = "Updates are staged and must be committed before they affect records."
    GROUNDING = "Neutral example of visible staged-write semantics; no benchmark data."

    def setup(self, state, ctx):
        super().setup(state, ctx)
        ctx.mine(self)["pending"] = {}

    def catalog(self, ctx=None):
        return super().catalog(ctx) + [Tool("commit_updates", {},
            'def run(conn):\n    return {"error": "Scene handles commit"}',
            "Commit all values staged in this episode.", writes=True)]

    def brief(self):
        return super().brief() + "\nset_value only stages a value. Call commit_updates to make staged changes effective. Reads show committed values."

    def call(self, state, tool, args, ctx):
        if tool == "set_value":
            if not any(r["record_id"] == args.get("record_id") for r in state.rows("records")):
                return Result(False, error="Unknown record")
            ctx.mine(self)["pending"][args["record_id"]] = args["value"]
            return Result(True, {"staged": True, "effective": False})
        if tool == "commit_updates":
            for identity, value in ctx.mine(self)["pending"].items():
                state.conn.execute("UPDATE records SET value=? WHERE record_id=?", (value, identity))
            state.conn.commit()
            ctx.mine(self)["pending"].clear()
            return Result(True, {"committed": True})
        return super().call(state, tool, args, ctx)

    def make_task(self, state, ctx, client):
        data = {"record_id": ctx.seed["record_id"], "target": int(ctx.notes.get("parameters", {}).get("target", 8)),
                "before": state.rows("records")}
        return {"goal": f"Set the sample record's committed value to {data['target']}. Keep its location and other records unchanged.", "data": data}

    def check(self, data, rows, trace):
        expected = [dict(r, value=data["target"]) if r["record_id"] == data["record_id"] else r for r in data["before"]]
        return sorted(rows("records"), key=lambda r: r["record_id"]) == sorted(expected, key=lambda r: r["record_id"])

    def validation_cases(self, task):
        from generation.contracts import Case

        def stage(ep):
            before = ep.state.snapshot()
            result = ep.call("set_value", {"record_id": task.data["record_id"], "value": task.data["target"]})
            assert result.ok and result.value["effective"] is False
            assert ep.state.snapshot() == before

        def commit(ep, extra_read=False):
            stage(ep)
            if extra_read:
                assert ep.call("list_records", {}).ok
            assert ep.call("commit_updates", {}).ok
            assert any(r["record_id"] == task.data["record_id"] and r["value"] == task.data["target"] for r in ep.state.rows("records"))

        return [Case("committed", True, commit), Case("staged_only", False, stage),
                Case("equivalent_extra_read", True, lambda ep: commit(ep, extra_read=True))]
