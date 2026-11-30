"""Reassign a capability to the user; facts and effects remain in the environment."""
from dataclasses import replace
from generation.scene import Scene


class ActorHandoff(Scene):
    WHY = "The value can only be changed locally by the user."
    GROUNDING = "Neutral example of asymmetric actors and real user-side execution."

    def catalog(self, ctx=None):
        return [replace(t, holder="user") if t.name == "set_value" else t for t in super().catalog(ctx)]

    def brief(self):
        return super().brief() + "\nOnly the user can set the local record value. Ask them to use set_value and report the result. list_records lets you inspect records."

    def user_rules(self, ctx=None):
        return super().user_rules(ctx) + "\nWhen asked to change a record, execute your set_value tool with the requested value and report its actual result."

    def make_task(self, state, ctx, client):
        data = {"record_id": ctx.seed["record_id"], "target": int(ctx.notes.get("parameters", {}).get("target", 8)),
                "before": state.rows("records")}
        return {"goal": f"Help me set the sample record's value to {data['target']}, leaving its location and other records unchanged.", "data": data}

    def check(self, data, rows, trace):
        expected = [dict(r, value=data["target"]) if r["record_id"] == data["record_id"] else r for r in data["before"]]
        return sorted(rows("records"), key=lambda r: r["record_id"]) == sorted(expected, key=lambda r: r["record_id"])

    def validation_cases(self, task):
        from generation.contracts import Case

        def change(ep):
            args = {"record_id": task.data["record_id"], "value": task.data["target"]}
            before = ep.state.snapshot()
            assert not ep.call("set_value", args, actor="agent").ok
            assert ep.state.snapshot() == before
            result = ep.call("set_value", args, actor="user")
            assert result.ok
            assert any(r["record_id"] == args["record_id"] and r["value"] == args["value"] for r in ep.state.rows("records"))

        def wrong(ep):
            assert ep.call("set_value", {"record_id": task.data["record_id"], "value": task.data["target"] + 1}, actor="user").ok

        return [Case("actual_user_effect", True, change), Case("wrong_value", False, wrong)]
