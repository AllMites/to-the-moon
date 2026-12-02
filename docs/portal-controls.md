# Portal buttons

Every place on the portal that says "Tell your Claude" now also has a **Do it** button.

**What a button does.** It opens a page on GitHub with a short form, already filled in for
that change (for example "Pause or resume: pause"). Check it, then press **Submit new issue**.
Nothing changes until you press Submit. If you change your mind, close the tab.

**What happens next.** A GitHub job reads the form, checks who sent it, makes the change in
`control/`, saves it as a commit with your name in the message, rebuilds the portal, writes a
one-line reply on the issue and closes it. This takes **about a minute**. Reload the portal
after that to see the change. If the job refuses (wrong person, or a value it cannot accept),
the reply says why and the issue is closed as "not planned"; nothing was changed.

**Who can do what.**

| Button | Joseph | Daniel |
|---|---|---|
| Pause or resume the daily run | yes | yes |
| Submit an idea, approve, start or reject an idea | yes | yes |
| Stop everything (kill switch ON) | yes | yes |
| Kill switch OFF, change a safety limit | no | yes |
| Add or remove a strategy in the book | no | yes |
| Open the sealed data (once, ever) | no | yes |

Buttons marked **Daniel: do it** only work when Daniel submits them. Anyone else, including
people who are not Daniel or Joseph, is refused.

The sentence for Claude still works: tell your Claude the sentence next to the button and it
makes the same change by hand.

## For Daniel (setup, once)

- The labels must exist or GitHub drops them from the issue and the job never starts:
  `control:pause`, `control:submit-idea`, `control:idea-status`, `control:book`,
  `control:safety`, `control:vault` (`gh label create control:pause`, and so on).
- Forms: `.github/ISSUE_TEMPLATE/`. Job: `.github/workflows/control.yml`. Logic and the
  who-may-do-what table: `src/ttm/research/issueops.py`.
- Only text fields can be prefilled from a link, so the forms use text inputs and the job
  checks every value.
- GitHub keeps at most one waiting run per concurrency group: if three control issues are
  opened within the same minute, the middle one can be cancelled before it runs. Its issue
  then stays open; remove and re-add its `control:` label to run it again.
