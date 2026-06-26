import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv("car data.csv")
df['Car_Age'] = 2024 - df['Year']

le = LabelEncoder()
df['Fuel_Type_enc']    = le.fit_transform(df['Fuel_Type'])
df['Selling_type_enc'] = le.fit_transform(df['Selling_type'])
df['Transmission_enc'] = le.fit_transform(df['Transmission'])

features = ['Car_Age', 'Present_Price', 'Driven_kms',
            'Fuel_Type_enc', 'Selling_type_enc', 'Transmission_enc', 'Owner']

X = df[features]
y = df['Selling_Price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
r2  = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print(f"R² Score : {r2:.3f}")
print(f"MAE      : {mae:.2f} Lakhs")

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
fig.patch.set_facecolor('white')
fig.suptitle('Car Price Prediction', fontsize=15, fontweight='bold', color='#1a1a1a', y=0.99)

ACCENT = '#2563EB'
SOFT   = '#93C5FD'
RED    = '#EF4444'
GRAY   = '#6B7280'
LGRAY  = '#F3F4F6'

for ax in axes.flat:
    ax.set_facecolor('white')
    for spine in ax.spines.values():
        spine.set_color('#E5E7EB')
    ax.tick_params(colors='#374151', labelsize=8)
    ax.grid(color='#F3F4F6', linewidth=0.8)

ax1 = axes[0, 0]
ax1.scatter(y_test, y_pred, color=ACCENT, alpha=0.6, s=40, edgecolors='none')
mx = max(y_test.max(), y_pred.max()) + 1
ax1.plot([0, mx], [0, mx], color=RED, linestyle='--', lw=1.5)
ax1.set_xlabel('Actual Price (Lakhs)', color=GRAY, fontsize=9)
ax1.set_ylabel('Predicted Price (Lakhs)', color=GRAY, fontsize=9)
ax1.set_title(f'Actual vs Predicted  (R² = {r2:.3f})', fontsize=10, fontweight='semibold', color='#111827', pad=10)

ax2 = axes[0, 1]
importances = pd.Series(model.feature_importances_, index=features).sort_values()
colors = [ACCENT if v == importances.max() else SOFT for v in importances.values]
ax2.barh(importances.index, importances.values, color=colors, edgecolor='none', height=0.6)
ax2.set_xlabel('Importance', color=GRAY, fontsize=9)
ax2.set_title('Feature Importance', fontsize=10, fontweight='semibold', color='#111827', pad=10)
ax2.tick_params(axis='y', colors='#374151', labelsize=8)

ax3 = axes[1, 0]
ax3.hist(df['Selling_Price'], bins=28, color=SOFT, edgecolor='white', linewidth=0.5)
ax3.axvline(df['Selling_Price'].median(), color=RED, lw=1.8, linestyle='--',
            label=f'Median  ₹{df["Selling_Price"].median():.1f}L')
ax3.set_xlabel('Selling Price (Lakhs)', color=GRAY, fontsize=9)
ax3.set_ylabel('Count', color=GRAY, fontsize=9)
ax3.set_title('Price Distribution', fontsize=10, fontweight='semibold', color='#111827', pad=10)
ax3.legend(fontsize=8, framealpha=0.6, edgecolor='#E5E7EB')

ax4 = axes[1, 1]
sc = ax4.scatter(df['Car_Age'], df['Selling_Price'],
                 c=df['Present_Price'], cmap='Blues', alpha=0.65, s=30, edgecolors='none')
ax4.set_xlabel('Car Age (Years)', color=GRAY, fontsize=9)
ax4.set_ylabel('Selling Price (Lakhs)', color=GRAY, fontsize=9)
ax4.set_title('Age vs Selling Price', fontsize=10, fontweight='semibold', color='#111827', pad=10)
cbar = plt.colorbar(sc, ax=ax4)
cbar.set_label('Showroom Price', color=GRAY, fontsize=8)
cbar.ax.tick_params(labelsize=7, colors=GRAY)
cbar.outline.set_edgecolor('#E5E7EB')

plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig('car_price_results.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()
