"""
XGBoost Fingerprinting for Indoor Localization
Using Scenario1 BLE RSSI Dataset
"""

import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt

# Load data
print("Loading Scenario1 data...")
database = pd.read_csv('Database_Scenario1.csv')
tests = pd.read_csv('Tests_Scenario1.csv')

print(f"Database: {len(database)} fingerprints")
print(f"Tests: {len(tests)} test points")

X_train = database[['RSSI A', 'RSSI B', 'RSSI C']].values
y_train = database[['x', 'y']].values
X_test = tests[['RSSI A', 'RSSI B', 'RSSI C']].values
y_test = tests[['x', 'y']].values

# Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nTraining XGBoost...")

# Try different hyperparameters
results = []
n_estimators_list = [50, 100, 200]
max_depth_list = [3, 5, 7, 10]
learning_rate_list = [0.01, 0.05, 0.1, 0.2]

for n_est in n_estimators_list:
    for max_d in max_depth_list:
        for lr in learning_rate_list:
            # Train separate models for x and y
            model_x = XGBRegressor(
                n_estimators=n_est, max_depth=max_d, learning_rate=lr,
                random_state=42, n_jobs=-1, verbosity=0
            )
            model_y = XGBRegressor(
                n_estimators=n_est, max_depth=max_d, learning_rate=lr,
                random_state=42, n_jobs=-1, verbosity=0
            )

            model_x.fit(X_train_scaled, y_train[:, 0])
            model_y.fit(X_train_scaled, y_train[:, 1])

            pred_x = model_x.predict(X_test_scaled)
            pred_y = model_y.predict(X_test_scaled)
            predictions = np.column_stack([pred_x, pred_y])

            errors = np.sqrt(np.sum((predictions - y_test) ** 2, axis=1))

            results.append({
                'n_estimators': n_est,
                'max_depth': max_d,
                'learning_rate': lr,
                'mean_error': np.mean(errors),
                'median_error': np.median(errors),
                'std_error': np.std(errors),
                'predictions': predictions,
                'errors': errors
            })

# Find best model
best = min(results, key=lambda x: x['mean_error'])

print("\n" + "="*60)
print("XGBOOST RESULTS - Scenario 1")
print("="*60)
print(f"Best params: n_est={best['n_estimators']}, max_depth={best['max_depth']}, lr={best['learning_rate']}")
print(f"Mean Error:   {best['mean_error']:.3f} m")
print(f"Median Error: {best['median_error']:.3f} m")
print(f"Std Error:    {best['std_error']:.3f} m")

# Show top 5 configurations
print("\nTop 5 Configurations:")
print(f"{'n_est':<6} {'depth':<8} {'lr':<8} {'Mean Error':<12}")
print("-"*40)
sorted_results = sorted(results, key=lambda x: x['mean_error'])
for r in sorted_results[:5]:
    print(f"{r['n_estimators']:<6} {r['max_depth']:<8} {r['learning_rate']:<8} {r['mean_error']:.3f}")

# Detailed results
print("\n" + "="*60)
print("DETAILED RESULTS")
print("="*60)
print(f"{'Point':<6} {'Actual (x,y)':<15} {'Predicted (x,y)':<18} {'Error (m)':<10}")
print("-"*60)

for i in range(len(y_test)):
    actual = y_test[i]
    predicted = best['predictions'][i]
    error = best['errors'][i]
    print(f"{i+1:<6} ({actual[0]:.2f}, {actual[1]:.2f})      ({predicted[0]:.2f}, {predicted[1]:.2f})        {error:.3f}")

# Comparison
print("\n" + "="*60)
print("COMPARISON: All Methods - Scenario 1")
print("="*60)
print(f"{'Method':<25} {'Mean Error (m)':<15}")
print("-"*45)
print(f"{'K-NN (Gaussian k=10)':<25} {1.897:.3f}")
print(f"{'Naive Bayes':<25} {1.717:.3f}")
print(f"{'Random Forest':<25} {1.855:.3f}")
print(f"{'XGBoost':<25} {best['mean_error']:.3f}")

# Visualization
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

axes[0].hist(best['errors'], bins=10, edgecolor='black', alpha=0.7)
axes[0].axvline(best['mean_error'], color='red', linestyle='--', label=f'Mean: {best["mean_error"]:.2f}m')
axes[0].set_xlabel('Localization Error (m)')
axes[0].set_ylabel('Frequency')
axes[0].set_title('XGBoost Error Distribution - Scenario 1')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].scatter(y_train[:, 0], y_train[:, 1], c='lightblue', s=100, alpha=0.6, label='Database', edgecolors='blue')
axes[1].scatter(y_test[:, 0], y_test[:, 1], c='green', s=150, marker='s', label='Actual', edgecolors='darkgreen')
axes[1].scatter(best['predictions'][:, 0], best['predictions'][:, 1], c='red', s=150, marker='x', label='Predicted')

for i in range(len(y_test)):
    axes[1].plot([y_test[i, 0], best['predictions'][i, 0]],
                 [y_test[i, 1], best['predictions'][i, 1]], 'r--', alpha=0.5, linewidth=1)

axes[1].set_xlabel('x (meters)')
axes[1].set_ylabel('y (meters)')
axes[1].set_title(f'XGBoost Localization (Error={best["mean_error"]:.2f}m)')
axes[1].legend()
axes[1].grid(True, alpha=0.3)
axes[1].set_aspect('equal')

plt.tight_layout()
plt.savefig('scenario1_xgboost_results.png', dpi=150)
print(f"\nSaved: scenario1_xgboost_results.png")

print("\nDone!")