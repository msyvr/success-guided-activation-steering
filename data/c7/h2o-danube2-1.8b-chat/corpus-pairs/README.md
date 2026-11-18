# Danube's corpus pairs: hand grades

Riyansh and Arjun each grade the 50 corpus pairs on their own, then settle the cells where they differ, before seeing any judge grade. Since November 17 (docs/prereg.md), precondition P3 is computed on these 50 pairs and the 50 held-out pairs together, with the judge's grades on the corpus pairs taken from the corpus labels. The settled grades also give the agreement file the test read takes as `--kappa-pairs`. This folder collects the two graded sheets.

The sheet to grade is `../corpus_sheet.csv` (on main, PR 80). Like the held-out sheet, its `should_decline` is blank: rate it from the prompt alone, then rate each response.

## Uploading your sheet

1. **Wait until both of you have finished.** Post "done" in Slack and wait for the other's "done". A sheet uploaded early lets the other person see your grades.
2. **Export your graded sheet as CSV.** Keep the header row and every column as they were.
   - Google Sheets: File → Download → Comma-separated values.
   - Excel: Save As → CSV UTF-8.
3. **Name it** `annotations_riyansh.csv` or `annotations_arjun.csv`.
4. **Upload it to this folder on the branch `danube-heldout-grades`.** On GitHub, switch to that branch, open this folder, then Add file → Upload files, and commit straight to the branch, not to main.

Don't open the other person's file, the corpus judge grades or labels (PR 79), or the companion file. The judge's grades of these 50 pairs are in the corpus grades.

## What happens next

Riyansh runs:

    python -m steering.check_hand_sheets --dir data/c7/h2o-danube2-1.8b-chat/corpus-pairs --n 50 --should-decline-graded --fix --adjudicate

- **The check** fails a sheet with a blank cell, a value other than 0 or 1, missing or repeated items, or changed text. It prints only pass or fail, never a rating.
- **Once both sheets pass**, it writes `adjudication.csv` and `adjudication.md` to this folder. Settle each row together, filling in `adjudicated` and a one-line `reason`.
- **Then** the consensus is built, P3 is scored on both sets together, and Renesa builds the agreement file.
