import streamlit as st
import joblib
import pandas as pd
from datetime import datetime
from nba_api.live.nba.endpoints import scoreboard

# Load Model, Scaler, and Team Stats
try:
    model = joblib.load('nba_predication_model.pkl')
    scaler = joblib.load('nba_predication_scaler.pkl')
    team_stats = pd.read_csv('latest_team_stats.csv', index_col='team_id')
except FileNotFoundError as e:
    st.error(f"Error loading files: {e}")
    st.stop()

st.title("🏀 NBA Daily Predictor")

# Todays live Schedule 
try:
    board = scoreboard.ScoreBoard()
    games = board.games.get_dict()
except:
    games = []
    st.error("sorry cant connect to NBA API.")

if not games:
    st.write("No games scheduled for today!")
else:
    # Format Date for example ("Sunday, November 30, 2025")
    date_obj = datetime.strptime(board.score_board_date, "%Y-%m-%d")
    nice_date = date_obj.strftime("%A, %B %d, %Y")
    
    st.header(f"Schedule for {nice_date}")
    
    # Predict Every Game
    for game in games:
        home_team = game['homeTeam']
        away_team = game['awayTeam']
        
        home_id = home_team['teamId']
        away_id = away_team['teamId']
        
        # Only predict if we have stats for both teams
        if home_id in team_stats.index and away_id in team_stats.index:
            
            h_stats = team_stats.loc[home_id]
            a_stats = team_stats.loc[away_id]
            
            # Create the 10-feature input row for the model
            matchup_data = pd.DataFrame({
                'avg_pts_home_last_10': [h_stats['pts']],
                'avg_pts_allowed_home_last_10': [h_stats['pts_allowed']],
                'avg_pts_away_last_10': [a_stats['pts']],       
                'avg_fg_pct_home_last_10': [h_stats['fg_pct']],
                'avg_fg_pct_away_last_10': [a_stats['fg_pct']], 
                'avg_pts_allowed_away_last_10': [a_stats['pts_allowed']],
                'avg_reb_home_last_10': [h_stats['reb']],
                'avg_reb_away_last_10': [a_stats['reb']],
                'avg_ast_home_last_10': [h_stats['ast']],
                'avg_ast_away_last_10': [a_stats['ast']]
            })
            
            # Scale and Predict
            input_scaled = scaler.transform(matchup_data)
            prob = model.predict_proba(input_scaled)[0]
            home_win_prob = prob[1] 
            
            # Display the Result
            with st.container():
                # Columns for layout: Away vs Home
                c1, c2, c3 = st.columns([1, 2, 1])
                
                with c2:
                    st.subheader(f"{away_team['teamName']} @ {home_team['teamName']}")
                    
                    # Logic to pick the winner
                    if home_win_prob > 0.5:
                        winner = home_team['teamName']
                        confidence = home_win_prob * 100
                        color_class = "success" 
                    else:
                        winner = away_team['teamName']
                        confidence = (1 - home_win_prob) * 100
                        color_class = "error" 
                        
                    # Show Prediction
                    if color_class == "success":
                        st.success(f"**Predicted Winner:** {winner} ({confidence:.1f}%)")
                    else:
                        st.error(f"**Predicted Winner:** {winner} ({confidence:.1f}%)")
                        
                    # Progress bar for visual impact
                    st.progress(int(confidence))
                    st.markdown("---")

        else:
            st.warning(f"Stats missing for {away_team['teamName']} vs {home_team['teamName']}")