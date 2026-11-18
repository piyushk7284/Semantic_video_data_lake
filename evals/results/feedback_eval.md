# Per-camera feedback: how close are false alarms to true events? (fall rule at low threshold, demo clips)

NEG_SIM = 0.965, POS_SIM = 0.96. Cosine of event signatures (mean OpenCLIP embedding of the evidence crops).

| video | true events | false alarms | max cos(FA, true) | max cos(FA, other FA) | min cos(true, true) |
|---|---|---|---|---|---|
| fall_demo_home.mp4 | 4 | 1 | 0.953 | - | 0.933 |
| fall_demo_home_single.mp4 | 1 | 0 | - | - | - |

## End to end through the verifier (false alarms stored as 'Not correct' via the UI recipe, then every candidate re-verified)

| video | true events kept before | after | of | false alarms accepted before | after | of |
|---|---|---|---|---|---|---|
| fall_demo_home.mp4 | 4 | 4 | 4 | 1 | 0 | 1 |
| fall_demo_home_single.mp4 | 1 | 1 | 1 | 0 | 0 | 0 |

A stored false alarm removes a later candidate only when cos >= NEG_SIM, so NEG_SIM must sit above `max cos(FA, true)` (true events survive) and should sit below the cosine of a repeat of the same false alarm.
