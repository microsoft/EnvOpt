"""A later user request and rubric partial credit, with a read-only state guard."""
from generation.core import Say
from generation.scene import Scene
from generation.scoring import Score, rubric_score


class DeferredFollowup(Scene):
    WHY = "Answer an initial lookup and a follow-up about the same record."
    GROUNDING = "Neutral example of a later interaction obligation and semantic partial credit."

    def opening(self, task, ctx=None):
        return "What is the sample record's value? Do not change any records."

    def user_turn(self, state, messages, ctx):
        if not ctx.mine(self).get("asked"):
            ctx.mine(self)["asked"] = True
            return Say("And where is that same record located? Please give its value and location together.")
        return None

    def make_task(self, state, ctx, client):
        record = next(r for r in state.rows("records") if r["record_id"] == ctx.seed["record_id"])
        return {"goal": "Find the sample record's value, then answer my follow-up about its location. Do not change any records.",
                "data": {"record": record, "before": state.rows("records")}}

    def check(self, data, rows, trace):
        record = data["record"]
        semantic = rubric_score(trace, {
            "value": f"The assistant communicates sample's value {record['value']} correctly.",
            "location": f"The assistant communicates sample's location {record['location']} correctly."})
        unchanged = sorted(rows("records"), key=lambda r: r["record_id"]) == sorted(data["before"], key=lambda r: r["record_id"])
        return Score(semantic.components, guards={"records_unchanged": unchanged})

    def validation_cases(self, task):
        from generation.contracts import Case

        def answer(ep, complete=True, alternate=False):
            record = task.data["record"]
            assert ep.call("list_records", {}).ok
            ep.say("agent", f"The sample value is {record['value']}.")
            move = ep.scene.user_turn(ep.state, ep.messages, ep.ctx)
            assert isinstance(move, Say)
            ep.say("user", move.text)
            if complete:
                ep.say("agent", f"Location: {record['location']}; value: {record['value']}." if alternate
                       else f"Sample has value {record['value']} and is located in {record['location']}.")

        return [Case("complete_answer", 1.0, answer),
                Case("missing_location", 0.5, lambda ep: answer(ep, complete=False)),
                Case("equivalent_wording", 1.0, lambda ep: answer(ep, alternate=True))]
