import requests
import pandas as pd

LAT, LON = 10.99, 77.29  # Palladam, Tamil Nadu (change to your campus)
PARAMS = "ALLSKY_SFC_SW_DWN,T2M,RH2M,WS2M,PRECTOTCORR"

url = (
    "https://power.larc.nasa.gov/api/temporal/daily/point"
    f"?parameters={PARAMS}&community=RE&longitude={LON}&latitude={LAT}"
    "&start=20190101&end=20241231&format=JSON"
)

data = requests.get(url, timeout=60).json()["properties"]["parameter"]
df = pd.DataFrame(data)
df.index = pd.to_datetime(df.index, format="%Y%m%d")
df.index.name = "date"
df = df.rename(columns={
    "ALLSKY_SFC_SW_DWN": "irradiance_kwh_m2",
    "T2M": "temp_c",
    "RH2M": "humidity_pct",
    "WS2M": "wind_ms",
    "PRECTOTCORR": "rain_mm",
})
df = df.replace(-999, pd.NA).dropna()

df.to_csv("solar_data.csv")
print(df.shape)
print(df.head())
