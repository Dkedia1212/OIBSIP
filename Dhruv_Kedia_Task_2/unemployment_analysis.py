
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

pd.set_option("display.width", 120)

df1 = pd.read_csv("Unemployment in India.csv")
df2 = pd.read_csv("Unemployment_Rate_upto_11_2020.csv")

df1.columns = df1.columns.str.strip()
df2.columns = df2.columns.str.strip()

df1 = df1.dropna()

df2 = df2.rename(columns={"Region.1": "Zone"})

df1["Date"] = pd.to_datetime(df1["Date"].str.strip(), format="%d-%m-%Y")
df2["Date"] = pd.to_datetime(df2["Date"].str.strip(), format="%d-%m-%Y")

df1 = df1.rename(columns={
    "Estimated Unemployment Rate (%)": "UnemploymentRate",
    "Estimated Employed": "Employed",
    "Estimated Labour Participation Rate (%)": "LabourParticipationRate",
})
df2 = df2.rename(columns={
    "Estimated Unemployment Rate (%)": "UnemploymentRate",
    "Estimated Employed": "Employed",
    "Estimated Labour Participation Rate (%)": "LabourParticipationRate",
})

zone_lookup = df2[["Region", "Zone"]].drop_duplicates().set_index("Region")["Zone"]
df1["Zone"] = df1["Region"].map(zone_lookup)

print("=" * 70)
print("DATA OVERVIEW")
print("=" * 70)
print(f"File 1 (Unemployment in India): {df1.shape[0]} rows, "
      f"{df1['Date'].min().date()} to {df1['Date'].max().date()}")
print(f"File 2 (Rate up to 11/2020):    {df2.shape[0]} rows, "
      f"{df2['Date'].min().date()} to {df2['Date'].max().date()}")
print(f"States/Regions covered: {df1['Region'].nunique()}")
print(f"States with no Zone match (check naming mismatch): "
      f"{df1[df1['Zone'].isna()]['Region'].unique().tolist()}")

monthly_avg = df1.groupby("Date")["UnemploymentRate"].mean()

plt.figure(figsize=(10, 5))
plt.plot(monthly_avg.index, monthly_avg.values, marker="o", color="tab:blue")
plt.title("Average Unemployment Rate in India Over Time")
plt.xlabel("Date")
plt.ylabel("Unemployment Rate (%)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("unemployment_trend.png", dpi=120)
plt.close()

print("\n" + "=" * 70)
print("NATIONAL TREND")
print("=" * 70)
peak_date = monthly_avg.idxmax()
print(f"Peak average unemployment rate: {monthly_avg.max():.2f}% on {peak_date.date()}")
print("(Saved chart: unemployment_trend.png)")

state_avg = df1.groupby("Region")["UnemploymentRate"].mean().sort_values(ascending=False)

print("\n" + "=" * 70)
print("TOP 5 STATES BY AVERAGE UNEMPLOYMENT RATE")
print("=" * 70)
print(state_avg.head(5).round(2))

print("\n" + "=" * 70)
print("BOTTOM 5 STATES BY AVERAGE UNEMPLOYMENT RATE")
print("=" * 70)
print(state_avg.tail(5).round(2))

plt.figure(figsize=(10, 8))
state_avg.sort_values().plot(kind="barh", color="tab:orange")
plt.title("Average Unemployment Rate by State")
plt.xlabel("Unemployment Rate (%)")
plt.tight_layout()
plt.savefig("unemployment_by_state.png", dpi=120)
plt.close()
print("(Saved chart: unemployment_by_state.png)")

area_avg = df1.groupby("Area")["UnemploymentRate"].mean()

print("\n" + "=" * 70)
print("RURAL VS URBAN AVERAGE UNEMPLOYMENT RATE")
print("=" * 70)
print(area_avg.round(2))

area_monthly = df1.groupby(["Date", "Area"])["UnemploymentRate"].mean().unstack()
plt.figure(figsize=(10, 5))
for area in area_monthly.columns:
    plt.plot(area_monthly.index, area_monthly[area], marker="o", label=area)
plt.title("Unemployment Rate: Rural vs Urban Over Time")
plt.xlabel("Date")
plt.ylabel("Unemployment Rate (%)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("unemployment_rural_vs_urban.png", dpi=120)
plt.close()
print("(Saved chart: unemployment_rural_vs_urban.png)")

zone_avg = df1.dropna(subset=["Zone"]).groupby("Zone")["UnemploymentRate"].mean().sort_values(ascending=False)

print("\n" + "=" * 70)
print("AVERAGE UNEMPLOYMENT RATE BY GEOGRAPHIC ZONE")
print("=" * 70)
print(zone_avg.round(2))

plt.figure(figsize=(8, 5))
zone_avg.plot(kind="bar", color="tab:green")
plt.title("Average Unemployment Rate by Zone")
plt.ylabel("Unemployment Rate (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("unemployment_by_zone.png", dpi=120)
plt.close()
print("(Saved chart: unemployment_by_zone.png)")

correlation = df1["UnemploymentRate"].corr(df1["LabourParticipationRate"])

print("\n" + "=" * 70)
print("UNEMPLOYMENT RATE vs LABOUR PARTICIPATION RATE")
print("=" * 70)
print(f"Correlation coefficient: {correlation:.3f}")
if correlation < -0.1:
    print("-> Weak/moderate negative relationship: as participation rises, "
          "unemployment tends to fall slightly.")
elif correlation > 0.1:
    print("-> Weak/moderate positive relationship (counterintuitive -- "
          "worth double-checking by state).")
else:
    print("-> Little to no linear relationship between the two in this data.")

print("\nDone. All charts saved as PNG files in the current folder.")
