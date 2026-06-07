def get_features_and_target():
    """Returns the ordered list of features and the target variable name."""
    features = [
        'hour', 
        'day_of_week', 
        'traffic_volume', 
        'temperature', 
        'rain', 
        'is_weekend', 
        'is_rush_hour'
    ]
    target = 'speed'
    return features, target
