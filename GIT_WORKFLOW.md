# Git and GitHub workflow for the four members

Every member must make real commits for their own part. Do not fabricate history.

```
git init
git add .
git commit -m "chore: initial project skeleton"
git branch -M main
git remote add origin https://github.com/<your-account>/Islamabad-Weather-Intelligence.git
git push -u origin main
```
Add the other three members as collaborators (Settings -> Collaborators). Each member: `git clone <url>`.

## Branches (one per member)
| Member | Branch | Files |
|---|---|---|
| 1 | `feature/data` | `src/data_collection.py`, `src/preprocessing.py`, `src/weather_states.py`, `tests/test_data_processing.py`, `tests/test_weather_states.py` |
| 2 | `feature/markov` | `src/markov/*`, `tests/test_markov.py`, `tests/test_steady_state.py` |
| 3 | `feature/hmm` | `src/hmm/*`, `tests/test_hmm.py`, `tests/test_forward.py`, `tests/test_viterbi.py` |
| 4 | `feature/dashboard` | `dashboard/*`, `src/evaluation.py`, `src/seasonal_analysis.py`, `src/figures.py`, docs, integration |

```
git checkout -b feature/markov
# work, then:
git add src/markov tests/test_markov.py
git commit -m "feat(markov): add transition counting and N-day prediction"
git push -u origin feature/markov
```
Open a Pull Request into `main`; another member reviews; then merge. Before starting new work:
`git checkout main && git pull`. If a merge conflict appears, open the file, keep the correct lines, remove the
`<<<<<<<` markers, run `python -m pytest -q`, then `git add` and `git commit`.

## Commit message convention
`feat(scope): ...`, `fix(scope): ...`, `test(scope): ...`, `docs: ...`, `chore: ...`.

## Integration checklist (Member 4)
1. `git checkout main && git pull`
2. `python -m pytest -q` (must pass)
3. `python -m src.data_collection download` then `python -m src.pipeline all`
4. `streamlit run dashboard\app.py` and open every page
5. Tag the final version: `git tag v1.0 && git push --tags`

Final ZIP (PowerShell): `Compress-Archive -Path * -DestinationPath ..\Islamabad-Weather-Intelligence.zip`
(delete `.venv` first or exclude it).
