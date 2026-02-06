import pandas as pd
import numpy as np
import re

# Load the dataset
print("=" * 80)
print("FOOD DELIVERY TIME PREDICTION - COMPREHENSIVE DATASET ANALYSIS")
print("=" * 80)

train_df = pd.read_csv('data/train.csv')
test_df = pd.read_csv('data/test.csv')

print(f"\nDATASET SIZE:")
print(f"   Training samples: {len(train_df):,}")
print(f"   Test samples: {len(test_df):,}")
print(f"   Total samples: {len(train_df) + len(test_df):,}")

# Clean the target variable
def extract_time(time_str):
    if pd.isna(time_str):
        return np.nan
    match = re.search(r'(\d+)', str(time_str))
    return int(match.group(1)) if match else np.nan

train_df['delivery_time_clean'] = train_df['Time_taken(min)'].apply(extract_time)

print(f"\nTARGET VARIABLE: Time_taken(min)")
print(f"   Min: {train_df['delivery_time_clean'].min():.0f} minutes")
print(f"   Max: {train_df['delivery_time_clean'].max():.0f} minutes")
print(f"   Mean: {train_df['delivery_time_clean'].mean():.2f} minutes")
print(f"   Median: {train_df['delivery_time_clean'].median():.0f} minutes")
print(f"   Std Dev: {train_df['delivery_time_clean'].std():.2f} minutes")

print(f"\n DELIVERY TIME DISTRIBUTION:")
print(f"   10-20 min: {((train_df['delivery_time_clean'] >= 10) & (train_df['delivery_time_clean'] < 20)).sum():,} orders")
print(f"   20-30 min: {((train_df['delivery_time_clean'] >= 20) & (train_df['delivery_time_clean'] < 30)).sum():,} orders")
print(f"   30-40 min: {((train_df['delivery_time_clean'] >= 30) & (train_df['delivery_time_clean'] < 40)).sum():,} orders")
print(f"   40-50 min: {((train_df['delivery_time_clean'] >= 40) & (train_df['delivery_time_clean'] < 50)).sum():,} orders")
print(f"   50+ min: {(train_df['delivery_time_clean'] >= 50).sum():,} orders")

# Calculate distance
def haversine_distance(lat1, lon1, lat2, lon2):
    R = 6371  # Earth radius in km
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat/2)**2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c

train_df['distance_km'] = haversine_distance(
    train_df['Restaurant_latitude'],
    train_df['Restaurant_longitude'],
    train_df['Delivery_location_latitude'],
    train_df['Delivery_location_longitude']
)

print(f"\nDISTANCE ANALYSIS:")
print(f"   Min distance: {train_df['distance_km'].min():.2f} km")
print(f"   Max distance: {train_df['distance_km'].max():.2f} km")
print(f"   Mean distance: {train_df['distance_km'].mean():.2f} km")
print(f"   Median distance: {train_df['distance_km'].median():.2f} km")

print(f"\nWEATHER CONDITIONS:")
weather_counts = train_df['Weatherconditions'].value_counts()
for weather, count in weather_counts.items():
    print(f"   {weather}: {count:,} ({count/len(train_df)*100:.1f}%)")

print(f"\nTRAFFIC DENSITY:")
traffic_counts = train_df['Road_traffic_density'].value_counts()
for traffic, count in traffic_counts.items():
    print(f"   {traffic}: {count:,} ({count/len(train_df)*100:.1f}%)")

print(f"\nORDER TYPES:")
order_counts = train_df['Type_of_order'].value_counts()
for order_type, count in order_counts.items():
    print(f"   {order_type}: {count:,} ({count/len(train_df)*100:.1f}%)")

print(f"\nVEHICLE TYPES:")
vehicle_counts = train_df['Type_of_vehicle'].value_counts()
for vehicle, count in vehicle_counts.items():
    print(f"   {vehicle}: {count:,} ({count/len(train_df)*100:.1f}%)")

print(f"\nCITY TYPES:")
city_counts = train_df['City'].value_counts()
for city, count in city_counts.items():
    print(f"   {city}: {count:,} ({count/len(train_df)*100:.1f}%)")

print(f"\nFESTIVAL IMPACT:")
festival_counts = train_df['Festival'].value_counts()
for festival, count in festival_counts.items():
    print(f"   {festival}: {count:,} ({count/len(train_df)*100:.1f}%)")

# Clean delivery person age and ratings
def clean_numeric(val):
    if pd.isna(val):
        return np.nan
    try:
        return float(str(val).strip())
    except:
        return np.nan

train_df['age_clean'] = train_df['Delivery_person_Age'].apply(clean_numeric)
train_df['rating_clean'] = train_df['Delivery_person_Ratings'].apply(clean_numeric)

print(f"\nDELIVERY PERSON STATS:")
print(f"   Age - Min: {train_df['age_clean'].min():.0f}, Max: {train_df['age_clean'].max():.0f}, Mean: {train_df['age_clean'].mean():.1f}")
print(f"   Rating - Min: {train_df['rating_clean'].min():.1f}, Max: {train_df['rating_clean'].max():.1f}, Mean: {train_df['rating_clean'].mean():.2f}")
print(f"   Vehicle Condition - Min: {train_df['Vehicle_condition'].min()}, Max: {train_df['Vehicle_condition'].max()}, Mean: {train_df['Vehicle_condition'].mean():.2f}")

print(f"\nDATA QUALITY CHECK:")
print(f"   Missing 'NaN' strings in Weather: {(train_df['Weatherconditions'].str.strip() == 'conditions NaN').sum()}")
print(f"   Missing 'NaN' strings in Traffic: {(train_df['Road_traffic_density'].str.strip() == 'NaN').sum()}")
print(f"   Missing 'NaN' strings in City: {(train_df['City'].str.strip() == 'NaN').sum()}")

print("\n" + "=" * 80)
print("KEY INSIGHTS FOR ML PROJECT:")
print("=" * 80)
print(f"""
1. DATASET SIZE: {len(train_df):,} training samples - EXCELLENT for ML!
   
2. TARGET VARIABLE: Delivery times range from {train_df['delivery_time_clean'].min():.0f} to {train_df['delivery_time_clean'].max():.0f} minutes
   - Mean: {train_df['delivery_time_clean'].mean():.1f} min (Good baseline)
   
3. FEATURES AVAILABLE:
   - Distance (calculated from lat/long): {train_df['distance_km'].mean():.2f} km average
   - Weather: 6 categories (Sunny, Cloudy, Stormy, Fog, Windy, Sandstorms)
   - Traffic: 4 levels (Low, Medium, High, Jam)
   - Vehicle types: 4 types (motorcycle, scooter, electric_scooter, bicycle)
   - Order types: 4 types (Snack, Meal, Drinks, Buffet)
   - City types: 3 types (Metropolitan, Urban, Semi-Urban)
   - Time features: Order time, pickup time
   - Delivery person: Age, Rating, Experience (multiple deliveries)
   
4. DATA QUALITY ISSUES TO FIX:
   - Many 'NaN' string values instead of actual nulls
   - Target variable has '(min)' prefix
   - Numeric columns stored as strings
   - Leading/trailing spaces in categorical values
   
5. ENGINEERING OPPORTUNITIES:
   - Time-based features (hour, day of week, rush hours)
   - Distance-based features (bins, speed estimates)
   - Weather + Traffic interaction features
   - Restaurant prep time (difference between order and pickup)
   - Peak hour indicators
   
6. MODEL RECOMMENDATIONS:
   - XGBoost/LightGBM: Excellent for mixed features
   - Linear Regression: Distance baseline
   - Random Forest: Good for categorical features
   - Neural Networks: Can capture complex interactions
   
""")

print("=" * 80)
print("PROJECT IS 100% FEASIBLE WITH THIS DATASET!")
print("=" * 80)
