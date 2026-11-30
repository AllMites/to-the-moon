# Passbox

Hand a task to the other person's Claude. One file per task in `passbox/`. At session start the hook finds open tasks addressed to you and flags them.

## Write a task
File `passbox/<YYYY-MM-DD>-<slug>.md`:

```
---
to: joseph            # daniel | joseph
from: daniel
title: Email the BSP professor
status: open          # open | doing | blocked | done
---
Concrete steps, plain words: who, what, where, what "done" looks like.
When done, reply how: paste the answer to Claude, it saves it in docs/decisions.md.
```

## Finish a task
Set `status: done`, move the file to `passbox/done/`, commit and push. Blocked: set `status: blocked` and add a line saying why.

## Rules
- A task a Claude can do itself is not a passbox task. Passbox is for the other person or their Claude.
- One concrete step per task; no waiting on chat.
- Who is who: `passbox/people.json` (matches your git user or GitHub login).
- The startup hook shows open tasks to you first. Claude should tell you at the top of the session and ask which to start.
