"""Review a proposed change before rollout, then measure it. No model or API key needed."""

import json

import relock_memory as relock

with relock.Memory(":memory:", policy=relock.WritePolicy(require_review=True)) as mem:
    mem.add("Fetch orders", ["Pass dates as MM/DD/YYYY."], key="orders.fetch", tools=["get_orders"])

    # Three calls worked before the API changed. Then three failed on the old date format.
    for attempt in range(6):
        with mem.episode("fetch orders") as ep:
            ep.use("orders.fetch")
            if attempt < 3:
                ep.tool_result("get_orders", [])
            else:
                ep.tool_result("get_orders", error=relock.ToolError(
                    "expected ISO", correction="Pass dates as YYYY-MM-DD."))

    review, = mem.reviews()
    print(json.dumps(review["data"]["changes"], indent=2))
    assert mem.get("orders.fetch").version == 1

    # Simulate the operator's decision. In production use relock reviews, then approve
    # or reject the specific id from a separate operator process on the same database.
    mem.approve(review["id"], actor="demo-reviewer", reason="Checked the new API contract")
    for _ in range(6):
        with mem.episode("fetch orders") as ep:
            assert "YYYY-MM-DD" in ep.use("orders.fetch").text
            ep.tool_result("get_orders", [])

    comparison, = mem.impact()["items"]
    assert comparison["status"] == "better"
    print(json.dumps(comparison, indent=2))
