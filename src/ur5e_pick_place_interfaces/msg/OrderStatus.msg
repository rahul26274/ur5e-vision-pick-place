# Progress report for an order. Published on /order_status.
string order_id
string state            # QUEUED | RUNNING | DONE | PARTIAL | FAILED
string current_item     # item being handled right now (empty if none)
string message
string[] picked         # items successfully placed
string[] failed         # items that could not be fulfilled
