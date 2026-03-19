import requests
import pandas as pd

def get_full_weather_data(start_date, end_date, latitude, longitude):
    base_url = "https://archive-api.open-meteo.com/v1/archive"
    
    hourly_params = [
        "temperature_2m", 
        "relative_humidity_2m", 
        "apparent_temperature",
        "precipitation",       
        "rain", 
        "snowfall", 
        "weather_code",       
        "pressure_msl",    
        "surface_pressure",    
        "cloud_cover",         
        "wind_speed_10m",     
        "wind_direction_10m", 
        "wind_gusts_10m"        
    ]
    
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": hourly_params
    }
    
    try:
        response = requests.get(base_url, params=params)
        response.raise_for_status() 
        
        data = response.json()
        df_weather = pd.DataFrame(data['hourly'])
        
        new_column_names = {
            'time': 'fldTime',
            'temperature_2m': 'temperature',
            'relative_humidity_2m': 'humidity',
            'apparent_temperature': 'apparent_temperature',
            'precipitation': 'precipitation',
            'rain': 'rain',
            'snowfall': 'snowfall',
            'weather_code': 'weather_code',
            'pressure_msl': 'pressure_msl',
            'surface_pressure': 'surface_pressure',
            'cloud_cover': 'cloud_cover',
            'wind_speed_10m': 'wind_speed',
            'wind_direction_10m': 'wind_direction',
            'wind_gusts_10m': 'wind_gusts'
        }
        df_weather.rename(columns=new_column_names, inplace=True)
        
        df_weather['fldTime'] = pd.to_datetime(df_weather['fldTime'])
        return df_weather

    except requests.exceptions.RequestException as e:
        print(f"Ошибка при запросе к API: {e}")
        return None

start = '2022-10-14'
end = '2025-02-25'

lat = 56.112504
lon = 47.256715

df_weather_full = get_full_weather_data(start, end, lat, lon)

if df_weather_full is not None:
    file_name = 'weather_data_full.csv'
    df_weather_full.to_csv(file_name, index=False)
    
    print(f"Данные о погоде успешно получены и сохранены в файл '{file_name}'.")
    print("\nПервые 5 строк полученных данных:")
    print(df_weather_full.head())
else:
    print("Не удалось получить данные о погоде.")

