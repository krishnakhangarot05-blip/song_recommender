from flask import Flask, render_template, request
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

df = pd.read_csv(r'C:\Users\HP\Desktop\gitprojects\spotify-recommender\spotify-tracks-dataset.csv')

#preprocessing the data same as notebook
df['track_name'] = df['track_name'].str.lower()

features = ['danceability', 'energy', 'loudness', 'valence', 'tempo','acousticness']
X =df[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

#recommendation function
def recommend(song_name):
    if song_name is None:
        return []
        
    song_name = song_name.lower()

    matches = df[df['track_name'].str.contains(song_name, na=False)]

    if len(matches) == 0:
        return []

    index = matches.index[0]

    sim = cosine_similarity(X_scaled[index:index+1], X_scaled)

    similar_scores = list(enumerate(sim[0]))
    similar_scores = sorted(similar_scores, key=lambda x: x[1], reverse=True)

    top_songs = similar_scores[1:6]

    result = []
    seen = set()

    for i in top_songs:
        song = df.iloc[i[0]]['track_name']
        artist = df.iloc[i[0]]['artists']

        if song not in seen:
            result.append({
                "song": song,
                "artist": artist
            })
            seen.add(song)

    return result
       
#routes
@app.route("/", methods=['GET', 'POST'])
def home():
    results = []
    if request.method == 'POST':
        song_name = request.form.get('song')
        results = recommend(song_name)
        return render_template('index.html', results=results)
    
    return render_template('index.html', results=results)



if __name__ == '__main__':
    app.run(debug=True)
