# A request to pick the named items from the shelf and place them on the delivery table.
# Published on /order.
string order_id      # optional; the orchestrator generates one if empty
string[] items       # item names, e.g. ["red_cube", "green_can"]
