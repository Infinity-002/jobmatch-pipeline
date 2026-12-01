# Labelling guide (Part B hidden fields)

For each listing (one JSON object per line: job_id, title, description) decide these fields
from the listing text only. Do not guess from the job title or industry stereotypes.

| field | values | "yes" / positive means |
|---|---|---|
| people_management | ic, manages_people, unknown | the role itself has direct reports / manages, supervises or leads a team of people. Leading projects or mentoring alone is NOT manages_people. A plainly individual-contributor role with no hint of reports is `ic`. |
| on_call | yes, no, unknown | the role requires on-call / pager / after-hours emergency availability rotation. Shift work or weekend shifts alone are not on_call. `no` only if explicitly stated; otherwise `unknown`. |
| travel_required | yes, no, unknown | the job requires travel (any stated %, "frequent travel", "travel to client sites"). "Local travel between nearby sites" counts as yes. `no` only if explicitly stated (e.g. "no travel"). |
| relocation_required | yes, no, unknown | the candidate must relocate / be willing to relocate. Relocation *assistance offered* alone means unknown unless relocation is required. `no` only if explicitly stated. |
| customer_facing | yes, no, unknown | the role regularly interacts directly with customers, clients or patients. |

Rules:
- Every non-`unknown` value needs `evidence`: an exact substring copied from the description (max 200 chars)
  that supports it. If you cannot quote evidence, use `unknown` (except `ic`, which may use evidence "" when
  nothing indicates managing people and the role is clearly an individual position).
- Output: one JSON line per listing, same order as input, nothing else:
  {"job_id": "...", "people_management": {"value": "...", "evidence": "..."}, "on_call": {...},
   "travel_required": {...}, "relocation_required": {...}, "customer_facing": {...}}
