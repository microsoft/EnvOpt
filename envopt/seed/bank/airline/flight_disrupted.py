"""The flight this reservation is on has been cancelled.

The world-specific counterpart of handset's sim_fault: a scene that reaches into
the database has to know its shape, so it is written once per world rather than
copied. The five scenes beside it name no tool and no column, so they were.
"""
from generation.scene import Scene


class FlightDisrupted(Scene):
    WHY = "start from a disruption the person noticed but cannot explain, so the agent has to look"

    def setup(self, state, ctx):
        self.inner.setup(state, ctx)
        user = ctx.seed.get("user_id")
        if not user:
            return
        for res in self.world.find(state, "reservations", user_id=user):
            self.world.set(state, "flights", {"flight_id": res["flight_id"]},
                           flight_status="cancelled")
