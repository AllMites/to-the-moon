# Joseph: start here

You do only the things a person must do. Claude handles the code and git for you. Your Claude will read this repo on startup.

## Setup (once, about 15 minutes)
1. Accept the GitHub invitation (email, or https://github.com/AllMites/to-the-moon/invitations while logged in as josephasis235).
2. Install: Git (git-scm.com), Node.js (nodejs.org), the Claude desktop app signed in to your own account.
3. In the Claude app, open the Code tab. If you have no copy yet, say: "Clone https://github.com/AllMites/to-the-moon.git into my Documents folder and open it." Sign in to GitHub if asked.
4. Start a session in that folder. A startup message should show recent commits, lane status and your tasks. If not, say: "Run the startup sync."
5. Say: "Make a branch called joseph/setup and do all git for me." Never work on `main`.

## Your tasks (live list: passbox/, shown by the startup message)
1. **Email your BSP professor.** Draft: `roadmap/drafts/prof-email.md`. Fill in both surnames and send it. When they reply, paste the answer to Claude and say: "Save this in docs/decisions.md. Put the PSE fee numbers in config/fees.toml."
2. **Choose where to submit paper 1.** Compare the BSP Review, the Philippine Review of Economics and one behavioral-finance conference. For each find the deadline and page limit. Tell Claude your top two and say: "Save this in docs/decisions.md."

Daniel handles the rest (Jev waitlist, PSE EDGE terms).

## The research factory (track 2)
- See it: say "Pull main and open the portal." Claude opens `portal/index.html` in your browser. It is a page on your own computer, nothing to log in to.
- Change it: say a sentence, for example "Submit an idea: companies that buy back shares go up." The portal shows the exact sentence for each control. Claude edits `control/` on your branch and pushes it; Daniel merges.
- Some changes need Daniel's yes: putting a strategy into the portfolio, opening the sealed data, anything with real money. Your Claude will not make those changes; it writes Daniel a passbox task instead.

## End of every session
Say: "Commit and push my branch." Then message Daniel so he can merge. If the session warns about unsaved or unpushed work, do that first.

## If you are stuck
Tell Claude what you see on screen and ask it to fix it. Do not delete files or force anything.
