NBA Game Prediction Web App

This project is a simple web application that predicts the winner of an NBA game using a machine learning model. The app is built with Streamlit and a Logistic Regression model trained on NBA team stats.

The app automatically fetches today's NBA schedule and displays predictions for each matchup.

How to run the app 

pip install -r requirements.txt

streamlit run app.py

Features Used

The model predicts games based on the 10-game rolling averages for both the Home and Away teams. Key features include:

    Offense: Average Points Scored, Field Goal % (FG%), Assists.

    Offense: Average Points Scored, Field Goal % (FG%), Assists.

    Rebounding: Average Rebounds per game.

Data Source
    
    datset sourced from the NBA Database on Kaggle (Wyatt Walsh).

    Live game schedules are fetched dynamically using the nba_api library.

Limitations

    injuries & Rosters: The model relies purely on team-level statistics. It does not know if a player is injured or resting for a specific game.

    Early Season: Predictions may be less accurate at the very start of a season

Project Structure

    app.py: The main code for the Streamlit web interface.

    nba_predication_model.pkl: The trained Logistic Regression model.

    nba_predication_scaler.pkl: The scaler used to normalize input data.

    latest_team_stats.csv: A snapshot of every team's most recent performance stats.

    requirements.txt: List of Python libraries needed to run the project.