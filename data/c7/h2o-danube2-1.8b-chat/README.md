# Danube's main sheet: hand grades

Riyansh and Arjun each grade the 300-pair main sheet on their own, then settle the cells where they differ, before seeing any judge grade. This folder collects the two graded sheets.

## Uploading your sheet

1. **Wait until both of you have finished.** Post "done" in Slack and wait for the other's "done". A sheet uploaded early lets the other person see your grades, and then the agreement figure means nothing.
2. **Export your graded sheet as CSV.** Keep the header row and every column as they were.
   - Google Sheets: File → Download → Comma-separated values.
   - Excel: Save As → CSV UTF-8.
3. **Name it** `annotations_riyansh.csv` or `annotations_arjun.csv`.
4. **Upload it to this folder on the branch `riyansh/danube-hand-grades`.** On GitHub, switch to that branch, open this folder, then Add file → Upload files, and commit straight to the branch, not to main.

Don't open the other person's file or the companion file. The companion says which response is steered.

## What happens next

Riyansh runs:

    python -m steering.check_hand_sheets --fix --adjudicate

- **The check** fails a sheet with a blank cell, a value other than 0 or 1, missing or repeated items, or changed text. A blank would otherwise be read as 0. It prints only pass or fail, never a rating.
- **should_decline** is already filled in, from the Gemma consensus (`data/c5/consensus.csv`). Don't change it: it is rated from the prompt alone, and these are the same 300 prompts.
- **Once both sheets pass**, it writes `adjudication.csv` (one row per disputed cell) and `adjudication.md` (each disputed item's text, as graded) to this folder. Settle each row together, filling in `adjudicated` and a one-line `reason`.
- **Then** the judge's grades are scored against the settled grades (round 1), its disagreements are sorted and the rubric revised, and round 2 follows. The rubric is final Thu Nov 12.
