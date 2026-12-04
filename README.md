# NBA Edge

Automated NBA player projections built with Streamlit and the existing trained machine-learning models.

## Features

- Automatically reads the NBA schedule and team rosters from ESPN's public data feed.
- Generates points, rebounds, assists and dedicated three-pointers-made projections, with optional extensions for steals, blocks and turnovers.
- Displays roster-feed availability labels and recent last-five versus last-ten player form.
- Shows expanded player leaderboards across the supported markets.
- Shows top 10 projected players for each market, with recent average minutes for context.
- Compares model projections with current NBA points, rebounds and assists prop lines from Stat Pick's public API.
- Displays projection gaps and model-estimated over/under probabilities; source bookmaker names and prices are discarded.
- Archives daily slates and compares them with completed ESPN box scores.
- Tracks mean absolute error by market and by date.
- Refreshes projections and settles completed games through GitHub Actions.
- Retrains points with a dedicated minutes forecast multiplied by a separately learned scoring-rate forecast; rebounds and assists retain their existing model architecture. A dedicated three-pointers-made model uses lagged 3PA, 3P%, minutes, role and opponent 3-point defense features. Candidates are promoted only when they beat the incumbent on the same chronological holdout.

## Recent prop hit rates

The dashboard includes separate Last 5 Games and Last 10 Games hit-rate views for common points, rebounds, assists and threes milestones. It uses each player's most recent completed appearances with minutes played, displays game-by-game stat values, and calculates exact threshold hit counts. The weekly historical-data workflow builds and commits `data/recent_player_game_logs.csv` from the canonical game-log archive. These are descriptive historical rates, not forecasts.

## No bookmaker data

NBA Edge does not display bookmaker odds, prices or expected value. It retrieves player prop line numbers only, then discards bookmaker prices and source bookmaker details.

## Model files

The repository must contain `NBA_Trained_Models.zip` with:

- `models/points_model.joblib`
- `models/rebounds_model.joblib`
- `models/assists_model.joblib`
- `models/latest_player_features.csv`

## Automation

GitHub Actions runs at 10:00, 16:00, 20:00 and 23:00 UTC. It archives the previous slate, settles yesterday's completed games from ESPN box scores, generates today's projections and commits the CSV history. Runs can be delayed by GitHub.

## Limitations

The original bundle covers points, rebounds and assists. Additional markets appear after the weekly retraining workflow successfully builds and validates their first models. Availability is based on ESPN roster data and is not a substitute for confirmed team injury reports. Team-level score, matchup-adjusted defense, first-quarter and calibrated probability models are future development items. Historical minutes are context, not a forecast of actual playing time. ESPN roster status and box-score feeds can be delayed or incomplete. Accuracy statistics only include players matched to final box scores; DNPs and unmatched names may be excluded. Model estimates are not guarantees.

## Run locally

```bash
pip install -r requirements.txt
python auto_daily.py
python settle_results.py
streamlit run app.py
```


## First basket scorer

NBA Edge includes a separate first made-field-goal scorer ranking. A weekly GitHub Actions job collects ESPN completed-game play-by-play and starting-lineup records, then builds smoothed player/team history. The daily workflow ranks players on the slate using historical starting frequency and first-basket rates. These are experimental model estimates, not calibrated probabilities; the section stays unavailable until the historical sample has been collected successfully. First basket means the first made field goal (2- or 3-point shot), not a free throw.


## Retrain points from the app

The Streamlit sidebar includes a **Retrain points model** action. It dispatches the existing weekly GitHub Actions workflow in points-only mode; the scheduled weekly run still trains all three core markets.

To enable the in-app action, configure an app deployment secret named `NBA_EDGE_GITHUB_TOKEN` with a fine-grained GitHub personal access token scoped to this repository and **Actions: Read and write** permission. The app sends the token only to GitHub's workflow-dispatch API and never displays it. Without this secret, the button explains that setup is required.

The points-only run collects the latest player game logs, trains separate minutes and points-per-minute estimators, combines them into a points forecast, and compares that candidate with the incumbent on the same chronological holdout. It only replaces the points model when holdout MAE is lower. The report also records minutes MAE/RMSE. Rebounds and assists models are left untouched. The daily dashboard shows forecast minutes and a heuristic points-confidence tier; the tier is not a calibrated probability. The workflow packages accepted models and the report into `NBA_Trained_Models.zip`.


## Same-player NBA Bet Builders

The daily dashboard includes experimental two-leg same-player milestone combinations (for example, 10+ points plus 5+ rebounds). The module estimates the joint probability with a bivariate simulation using model projections and holdout residual spread. It does not multiply standalone leg probabilities. Fair decimal odds are a mathematical conversion of that model estimate, not a sportsbook quote. Correlation assumptions and residual-based distributions are provisional and require backtesting against archived results before use as a betting edge. No bookmaker odds or prices are scraped, stored or displayed.


## Three-pointers-made model

The three-pointers-made model is trained separately with `python train_threes.py`. It uses a chronological holdout and must beat a last-five/season-average baseline before saving `models/threes_model.joblib`. The model is loaded automatically by `auto_daily.py` when present, displayed in the daily projections and Top 10 sections, and settled against ESPN's FG3M box-score statistic. To train and package it on the live app, run the GitHub Actions workflow **Weekly NBA Edge model improvement** on `main` with market **threes**. Rebounds and assists model files are not changed by this process.


## Daily accuracy reports and email

The **NBA Edge daily accuracy report** workflow runs at 13:15 UTC every day, settles the previous US Eastern NBA slate against ESPN, writes `data/accuracy_report.json` for the dashboard, and emails a daily summary when SMTP secrets are configured.

Configure these repository Actions secrets:

- `NBA_EDGE_REPORT_EMAIL`: destination email address.
- `NBA_EDGE_FROM_EMAIL`: sender address accepted by your SMTP provider.
- `SMTP_USERNAME`: SMTP login (for Gmail, the full Gmail address).
- `SMTP_PASSWORD`: SMTP password or provider app password. For Gmail, use a Google App Password, not your normal account password.
- `SMTP_HOST`: optional; defaults to `smtp.gmail.com`.
- `SMTP_PORT`: optional; defaults to `465`.
- `SMTP_SECURITY`: optional; `ssl` (default) or `starttls`.

The email contains daily MAE by market, sample counts, the percentage of projections within three stats, archived prop-pick W-L-P and hit rate, plus 7-day and 30-day trends. Pushes are excluded from prop hit rate. If email secrets are not configured, the workflow still updates the dashboard JSON and logs that email was skipped.

You can run the workflow manually from GitHub Actions and optionally provide a report date in YYYY-MM-DD format (US Eastern).


## UFC Edge

UFC Edge is available as a set of Streamlit pages within the same app:

- **UFC Edge**: upcoming event dashboard, strongest available picks, odds snapshots, live prediction tracking and model validation.
- **UFC Fight Centre**: side-by-side fighter profiles, records, physical measurements, striking and grappling rates, recent five-fight form and historical fight-stat comparisons.
- **UFC Predictions**: full-card winner probabilities, method-of-victory estimates and Over/Under 1.5 and 2.5 round forecasts.
- **UFC Model Performance**: live prediction ledger, accuracy by market and event, and flat-stake profit/yield where real pre-fight prices were saved.

Fight Centre profile and bout statistics are descriptive historical data. The winner model remains separate from post-fight statistics to prevent leakage. Method and round forecasts retain their benchmark warnings; a displayed probability is not automatically a betting edge.
