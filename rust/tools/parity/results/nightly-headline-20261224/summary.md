# The nightly headline, before and after (2026-12-24)

Same tree, same binary, live servers, port 8101, no lock taken.

| measure | value | was it the headline? |
| --- | --- | --- |
| PARITY, port vs python's in-process generator (stock arm) | **3/3 identical** | no -- buried in prose |
| ROUTE, port served vs python served (all arms) | 0/6 agree | **yes, as "overall N of M agree"** |
| unexplained_pairs | 0 | appended |
| arms_that_collapsed | 0 | in the record only |

Attribution per arm: {"paired": {"python_lane_only": 2, "python_served_runtime": 1}, "stock": {"python_served_runtime": 3}}

The two rows disagree by construction: each side's server adds its own request handling, so served-vs-served
is a third program per side. Acting on the old headline means chasing a defect that the parity row says does
not exist -- which is what happened on the morning of 2026-12-24 at 01:00.

Recorded here because the fix changes what a reader of the 01:00 log sees, and that should be checkable
without re-running two servers.
