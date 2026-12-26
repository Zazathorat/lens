# Morning TODO (Lens)

Everything is built, tested, measured and committed **locally** in `C:\Users\sangs\projects\lens`.
One step needs you, and then the rest can finish.

## 1. Approve the GitHub push (only you can do this)

Creating the public repo was refused twice by Claude Code's auto-mode permission check
("Sensitive Information Leakage"). The approval for a public repo came through the coordinating
session, not from you directly in the Lens session, so it was not retried and not worked around.
For the same reason nothing was uploaded to Vercel directly: that would publish the same source
by another route.

Pick one:

- **Tell the Lens session "yes, push it"** in its chat. It will create the repo, connect Vercel
  (team lone-spartan) so pushes auto-deploy, verify the live URL in the browser, and replace
  `LIVE_URL` in `README.md` and `LINKEDIN_POST.md`.
- **Or push it yourself**, then ask the Lens session to do the Vercel part:

  ```powershell
  cd C:\Users\sangs\projects\lens; gh repo create lens --public --source . --push
  ```

## 2. After it's live

- [ ] `LIVE_URL` is replaced in README.md and LINKEDIN_POST.md (the session does this)
- [ ] Open the live site once on your phone (first visit downloads ~300 MB of model weights on WebGPU)
- [ ] Paste the post from LINKEDIN_POST.md (not posted for you)

## Choices made for you overnight (change if you disagree)

- Demo photos are 56 Unsplash-licensed images via Lorem Picsum, credited per photo.
- Dark-only theme; display font is Instrument Serif, body Geist.
- Confetti fires only when *your own* photos finish indexing, never for the demo set.
- MIT license, copyright "Zazathorat".
