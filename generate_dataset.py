import os
import random
import pandas as pd

def generate_data(num_rows=5500):
    dataset_dir = "dataset"
    if not os.path.exists(dataset_dir):
        os.makedirs(dataset_dir)
        
    data = []
    
    for _ in range(num_rows):
        hour = random.randint(0, 23)
        day_of_week = random.randint(0, 6)
        traffic_volume = random.randint(100, 2000)
        temperature = round(random.uniform(5.0, 42.0), 1)
        rain = random.randint(0, 1)
        
        is_weekend = 1 if day_of_week >= 5 else 0
        is_rush_hour = 1 if hour in [7, 8, 9, 17, 18, 19] else 0
        
        base_speed = 80 - (traffic_volume / 40)
        if rain: 
            base_speed -= 10
        if is_rush_hour: 
            base_speed -= 8
            
        speed = base_speed + random.uniform(-5, 5)
        
        # Clip logically
        speed = max(10.0, min(90.0, speed))
        
        data.append({
            'hour': hour,
            'day_of_week': day_of_week,
            'traffic_volume': traffic_volume,
            'temperature': temperature,
            'rain': rain,
            'is_weekend': is_weekend,
            'is_rush_hour': is_rush_hour,
            'speed': round(speed, 2)
        })
        
    df = pd.DataFrame(data)
    out_path = os.path.join(dataset_dir, "traffic_dataset.csv")
    df.to_csv(out_path, index=False)
    print(f"Generated {num_rows} rows of data. Saved to {out_path}.")

if __name__ == "__main__":
    generate_data()
