# NBA Game Prediction Web App

A web app that predicts the winner of NBA games using a machine learning model. It's built with Streamlit and a Logistic Regression model trained on NBA team stats. The app fetches today's NBA schedule and displays a prediction for each matchup.

![NBA Predictor app screenshot](images/nbaPredication.png)

## How to run the app

Requires Python 3.11+.

```bash
# 1. Create and activate a virtual environment
python -m venv venv

# Windows (PowerShell)
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

## Features Used

The model predicts games using 10-game rolling averages for both the home and away teams:

- **Offense:** Average points scored, field goal % (FG%), assists
- **Defense:** Average points allowed
- **Rebounding:** Average rebounds per game

## Data Source

- Training data: NBA Database on Kaggle (Wyatt Walsh).
- Live game schedules: fetched dynamically with the `nba_api` library.
- Team stats: `latest_team_stats.csv` is a static snapshot from 2022-23 season, so predictions reflect team form at that point, not current form.

## Limitations

- **Injuries and rosters:** The model uses only team-level statistics. It doesn't know if a player is injured or resting.
- **Early season:** Predictions may be less accurate at the start of a season.
- **Static stats:** Team averages come from a saved snapshot, not live data.
- **API dependency:** The schedule comes from the NBA's live API, which can change or block requests.

## Notes on Versions

The model and scaler were saved with scikit-learn 1.6.1. Use the pinned versions in `requirements.txt` to avoid version warnings when loading them.

## Project Structure

- `app.py`: Streamlit web interface
- `nba_predication_model.pkl`: Trained Logistic Regression model
- `nba_predication_scaler.pkl`: Scaler used to normalize input data
- `latest_team_stats.csv`: Snapshot of each team's 10-game rolling averages (2022-23 season)
- `requirements.txt`: Python libraries needed to run the project
- `images/nbaPredication.png`: Screenshot of the running app
