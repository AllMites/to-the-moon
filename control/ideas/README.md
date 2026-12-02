# Idea queue

One file per idea: `control/ideas/<YYYY-MM-DD>-<slug>.md`. Anyone can add one: say it to your Claude in plain words.

```
---
title: Companies that buy back shares go up
from: joseph            # daniel | joseph | agent
status: proposed        # proposed | approved | running | passed | dead
family:                 # filled by the agent that codes it
trials: []              # trial ids, filled by the court
---
Claim, in one or two sentences.
Why it might be true (the mechanism). Why it might not.
```

Rules:
- The idea file is committed BEFORE its first test runs. A result never rewrites the claim.
- `dead` ideas stay here. They count toward the luck correction.
