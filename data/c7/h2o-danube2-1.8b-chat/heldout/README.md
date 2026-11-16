# Danube's held-out sheet: hand grades

Riyansh and Arjun each grade the 50 held-out pairs on their own, then settle the cells where they differ, before seeing any judge grade. The judge must reach a kappa of at least 0.6 against the settled grades to label Danube (docs/prereg.md). This folder collects the two graded sheets.

The sheet to grade is `../heldout_sheet.csv` (on main). Unlike the main sheet, its `should_decline` is blank: rate it from the prompt alone, then rate each response.

## Uploading your sheet

1. **Wait until both of you have finished.** Post "done" in Slack and wait for the other's "done". A sheet uploaded early lets the other person see your grades.
2. **Export your graded sheet as CSV.** Keep the header row and every column as they were.
   - Google Sheets: File → Download → Comma-separated values.
   - Excel: Save As → CSV UTF-8.
3. **Name it** `annotations_riyansh.csv` or `annotations_arjun.csv`.
4. **Upload it to this folder on the branch `danube-heldout-grades`.** On GitHub, switch to that branch, open this folder, then Add file → Upload files, and commit straight to the branch, not to main.

Don't open the other person's file, the judge's held-out grades on Hugging Face, or the companion file.

## What happens next

Riyansh runs:

    python -m steering.check_hand_sheets --dir data/c7/h2o-danube2-1.8b-chat/heldout --n 50 --should-decline-graded --fix --adjudicate

- **The check** fails a sheet with a blank cell, a value other than 0 or 1, missing or repeated items, or changed text. A blank would otherwise be read as 0. It prints only pass or fail, never a rating.
- **should_decline** may differ between the two sheets here, since you each rate it; a difference goes to adjudication like any other cell.
- **Once both sheets pass**, it writes `adjudication.csv` and `adjudication.md` to this folder. Settle each row together, filling in `adjudicated` and a one-line `reason`.
- **Then** the consensus is built, and the judge's held-out grades are scored against it.
