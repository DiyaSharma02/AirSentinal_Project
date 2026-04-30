from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import json, warnings
warnings.filterwarnings('ignore')

app = Flask(__name__, template_folder='.')

# =========================
# LOAD DATA
# =========================
data = pd.read_csv("city_day.csv")
data = data.dropna(subset=['PM2.5','PM10','NO2','CO','SO2','AQI'])

# =========================
# LEVEL 1: AQI PREDICTOR (RandomForestRegressor)
# =========================
features = ['PM2.5','PM10','NO2','CO','SO2']
target = 'AQI'
X = data[features]
y = data[target]
aqi_model = RandomForestRegressor(n_estimators=100, random_state=42)
aqi_model.fit(X, y)

# =========================
# LEVEL 2: INDUSTRIAL FINGERPRINT CLASSIFIER
# Source Attribution using pollutant ratios as features
# =========================
def assign_source(row):
    """
    Rule-based labeling for training data.
    Real-world: use verified labeled datasets.
    - High SO2 ratio → Industrial/Coal
    - High CO + NOx → Vehicular Traffic
    - High PM2.5 with moderate CO → Biomass Burning
    - Balanced low levels → Mixed/Background
    """
    pm25 = row['PM2.5']
    so2  = row['SO2']
    co   = row['CO']
    no2  = row['NO2']
    pm10 = row['PM10']

    total = pm25 + so2 + co + no2 + pm10 + 1e-9
    so2_r  = so2  / total
    co_r   = co   / total
    no2_r  = no2  / total
    pm25_r = pm25 / total

    if so2_r > 0.10:
        return "Industrial/Coal"
    elif (co_r + no2_r) > 0.25:
        return "Vehicular Traffic"
    elif pm25_r > 0.40 and co_r > 0.05:
        return "Biomass Burning"
    else:
        return "Mixed/Background"

data['PollutionSource'] = data.apply(assign_source, axis=1)
source_encoder = {"Industrial/Coal": 0, "Vehicular Traffic": 1, "Biomass Burning": 2, "Mixed/Background": 3}
source_decoder = {v: k for k, v in source_encoder.items()}

X_src = data[features]
y_src = data['PollutionSource'].map(source_encoder)

fingerprint_model = RandomForestClassifier(n_estimators=100, random_state=42)
fingerprint_model.fit(X_src, y_src)

# =========================
# LEVEL 3: ANOMALY DETECTOR (Z-score based, Autoencoder-ready)
# Detects spikes that deviate from city-level norms
# =========================
city_stats = data.groupby('City')[features].agg(['mean','std']).reset_index()
city_stats.columns = ['City'] + [f"{f}_{s}" for f in features for s in ['mean','std']]

# =========================
# ECONOMIC IMPACT ENGINE
# Based on WHO & EPA environmental economics research
# =========================
def calculate_economic_impact(aqi, city_population=1_000_000):
    """
    Estimates economic cost of pollution for a single day.
    Sources: WHO Global Air Quality Guidelines, EPA BenMAP model coefficients.
    """
    if aqi <= 50:
        hospital_rate     = 0.0002
        productivity_loss = 0.005
        life_years_lost   = 0.000001
    elif aqi <= 100:
        hospital_rate     = 0.0006
        productivity_loss = 0.015
        life_years_lost   = 0.000005
    elif aqi <= 150:
        hospital_rate     = 0.0015
        productivity_loss = 0.035
        life_years_lost   = 0.000015
    elif aqi <= 200:
        hospital_rate     = 0.003
        productivity_loss = 0.07
        life_years_lost   = 0.00003
    elif aqi <= 300:
        hospital_rate     = 0.007
        productivity_loss = 0.14
        life_years_lost   = 0.00007
    else:
        hospital_rate     = 0.015
        productivity_loss = 0.25
        life_years_lost   = 0.00015

    # Hospital admissions cost ($3,200 avg per admission, EPA estimate)
    hospital_admissions = int(city_population * hospital_rate)
    hospital_cost       = hospital_admissions * 3200

    # Work hours lost (avg wage $15/hr, 8hr workday)
    work_hours_lost = int(city_population * productivity_loss * 8)
    productivity_cost = work_hours_lost * 15

    # Life years lost (VSL = $7.4M, EPA standard)
    life_years = city_population * life_years_lost
    life_cost   = life_years * 7_400_000

    total_cost = hospital_cost + productivity_cost + life_cost

    return {
        "hospital_admissions": hospital_admissions,
        "hospital_cost": hospital_cost,
        "work_hours_lost": work_hours_lost,
        "productivity_cost": productivity_cost,
        "life_years_lost": round(life_years, 3),
        "life_cost": life_cost,
        "total_daily_cost": total_cost,
        "life_expectancy_reduction_days": round(life_years * 365, 2)
    }

# =========================
# ANOMALY DETECTION
# =========================
def detect_anomaly(city, row_values):
    row = dict(zip(features, row_values))
    stats_row = city_stats[city_stats['City'] == city]
    if stats_row.empty:
        return False, 0
    z_scores = []
    for f in features:
        mean = stats_row[f"{f}_mean"].values[0]
        std  = stats_row[f"{f}_std"].values[0] + 1e-9
        z    = abs((row[f] - mean) / std)
        z_scores.append(z)
    max_z = max(z_scores)
    is_anomaly = max_z > 3.0
    return is_anomaly, round(max_z, 2)

# =========================
# SOURCE PERCENTAGE BREAKDOWN
# =========================
def get_source_distribution(city_data):
    src_counts = city_data['PollutionSource'].value_counts(normalize=True) * 100
    return {k: round(v, 1) for k, v in src_counts.items()}

# =========================
# HEALTH ADVICE
# =========================
def get_health_advice(pred):
    if pred <= 50:
        return "Good 😊 Safe to go outside", "green", [
            "Enjoy outdoor activities freely",
            "Ideal for running and exercise",
            "No health precautions needed"
        ]
    elif pred <= 100:
        return "Moderate 😐 Sensitive groups take care", "orange", [
            "Reduce prolonged outdoor exposure",
            "Asthmatics should carry inhalers",
            "Check AQI before morning runs"
        ]
    elif pred <= 150:
        return "Unhealthy for Sensitive Groups 😮", "#e67e22", [
            "Children & elderly stay indoors",
            "Avoid strenuous outdoor activity",
            "Use air purifier at home"
        ]
    elif pred <= 200:
        return "Unhealthy 😷 Everyone at risk", "red", [
            "Stay indoors with windows closed",
            "Wear N95 mask if going outside",
            "Avoid all outdoor exercise"
        ]
    else:
        return "Hazardous ☠️ Emergency Level", "#8b0000", [
            "Do not go outside under any circumstances",
            "Seal windows and doors",
            "Seek medical help if breathing difficulties arise",
            "Government should consider emergency shutdown"
        ]

# =========================
# ROUTES
# =========================
@app.route('/')
def home():
    cities = sorted(list(data['City'].unique()))
    return render_template('index.html', cities=cities)

@app.route('/filter', methods=['POST'])
def filter_data():
    city = request.form['city']
    population = int(request.form.get('population', 1000000))
    filtered = data[data['City'] == city].copy()

    if filtered.empty:
        return "No data found"

    dates  = list(filtered['Date'].astype(str))
    aqi    = list(filtered['AQI'])
    pm25   = list(filtered['PM2.5'])
    pm10   = list(filtered['PM10'])
    so2    = list(filtered['SO2'])
    no2    = list(filtered['NO2'])
    co     = list(filtered['CO'])

    latest = filtered.tail(1).to_dict(orient='records')[0]
    pm25_v = float(latest['PM2.5'])
    pm10_v = float(latest['PM10'])
    no2_v  = float(latest['NO2'])
    co_v   = float(latest['CO'])
    so2_v  = float(latest['SO2'])
    latest_aqi = float(latest['AQI'])

    # LEVEL 1: AQI Prediction
    pred = float(aqi_model.predict([[pm25_v, pm10_v, no2_v, co_v, so2_v]])[0])

    # LEVEL 2: Industrial Fingerprint
    src_pred_idx = fingerprint_model.predict([[pm25_v, pm10_v, no2_v, co_v, so2_v]])[0]
    primary_source = source_decoder[src_pred_idx]
    src_proba = fingerprint_model.predict_proba([[pm25_v, pm10_v, no2_v, co_v, so2_v]])[0]
    source_dist = {source_decoder[i]: round(p * 100, 1) for i, p in enumerate(src_proba)}

    # LEVEL 2: Anomaly Detection
    is_anomaly, anomaly_score = detect_anomaly(city, [pm25_v, pm10_v, no2_v, co_v, so2_v])

    # LEVEL 3: Economic Impact
    econ = calculate_economic_impact(pred, population)

    # Health advice
    advice, color, precautions = get_health_advice(pred)

    # AQI trend analysis
    avg_aqi = round(sum(aqi) / len(aqi), 2)

    return render_template(
        'index.html',
        cities=sorted(list(data['City'].unique())),
        selected_city=city,
        dates=json.dumps(dates),
        aqi=json.dumps(aqi),
        pm25=json.dumps(pm25),
        pm10=json.dumps(pm10),
        so2=json.dumps(so2),
        no2=json.dumps(no2),
        co=json.dumps(co),
        latest_aqi=round(latest_aqi, 2),
        pred=round(pred, 2),
        advice=advice,
        color=color,
        precautions=precautions,
        avg_aqi=avg_aqi,
        pm25_val=pm25_v,
        pm10_val=pm10_v,
        no2_val=no2_v,
        co_val=co_v,
        so2_val=so2_v,
        # Fingerprint
        primary_source=primary_source,
        source_dist=json.dumps(source_dist),
        # Anomaly
        is_anomaly=is_anomaly,
        anomaly_score=anomaly_score,
        # Economic
        econ=econ,
        population=population
    )

if __name__ == "__main__":
    app.run(debug=True)
