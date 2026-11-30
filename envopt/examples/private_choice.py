"""One private preference feeds user facts and the task goal, not a target-only row."""
from generation.scene import Scene


class PrivateChoice(Scene):
    WHY = "The user privately prefers one of several equally usable locations."
    GROUNDING = "Neutral example of eliciting a private choice without public-state leakage."

    def setup(self, state, ctx):
        super().setup(state, ctx)
        ctx.mine(self)["location"] = ctx.rng.choice(["east", "west"])

    def brief(self):
        return super().brief() + "\nBoth east and west are usable locations. Ask the user for their preference; public record ordering does not identify it."

    def user_facts(self, state, ctx):
        data = ctx.notes.get("task_data") or {}
        return {**super().user_facts(state, ctx), "preferred_location": data.get("location", ctx.mine(self)["location"])}

    def make_task(self, state, ctx, client):
        data = {"record_id": ctx.seed["record_id"], "location": ctx.mine(self)["location"], "before": state.rows("records")}
        return {"goal": "Move the sample record to my preferred location, keeping its other fields and all other records unchanged.", "data": data}

    def check(self, data, rows, trace):
        expected = [dict(r, location=data["location"]) if r["record_id"] == data["record_id"] else r for r in data["before"]]
        return sorted(rows("records"), key=lambda r: r["record_id"]) == sorted(expected, key=lambda r: r["record_id"])

    def validation_cases(self, task):
        from generation.contracts import Case

        def move(ep, wrong=False):
            facts = ep.scene.user_facts(ep.state, ep.ctx)
            assert facts["preferred_location"] == task.data["location"]
            location = task.data["location"]
            if wrong:
                location = "west" if location == "east" else "east"
            assert ep.call("move_record", {"record_id": task.data["record_id"], "location": location}).ok

        return [Case("preferred_destination", True, move),
                Case("wrong_destination", False, lambda ep: move(ep, wrong=True))]
