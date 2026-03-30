"""
Naive Bayes Fingerprinting for Indoor Localization
Using Scenario1 BLE RSSI Dataset with Raw RSSI Distributions
"""

import os
import numpy as np
import pandas as pd
from scipy.stats import norm
import matplotlib.pyplot as plt

def parse_rssi_file(filepath):
    """
    Parse RSSI file and extract readings for each node
    """
    rssi_data = {'A': [], 'B': [], 'C': []}

    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if 'Node A:' in line:
                value = int(line.split('Node A:')[1].strip())
                rssi_data['A'].append(value)
            elif 'Node B:' in line:
                value = int(line.split('Node B:')[1].strip())
                rssi_data['B'].append(value)
            elif 'Node C:' in line:
                value = int(line.split('Node C:')[1].strip())
                rssi_data['C'].append(value)

    return rssi_data

def get_mean_rssi_from_file(filepath):
    """
    Get mean RSSI values from a raw RSSI file
    """
    rssi_data = parse_rssi_file(filepath)
    means = []
    for node in ['A', 'B', 'C']:
        if len(rssi_data[node]) > 0:
            means.append(np.mean(rssi_data[node]))
        else:
            means.append(0)
    return means

def estimate_distributions(rssi_data):
    """
    Estimate Gaussian parameters (mean, std) for each node
    """
    distributions = {}
    for node, values in rssi_data.items():
        if len(values) > 0:
            distributions[node] = {
                'mean': np.mean(values),
                'std': np.std(values) if np.std(values) > 0 else 1.0
            }
    return distributions

class NaiveBayesLocalizer:
    def __init__(self):
        self.locations = {}

    def fit(self, database_coords, database_folder):
        print("Training Naive Bayes model...")
        for idx, row in database_coords.iterrows():
            point = int(row['Point']) if 'Point' in row else idx + 1
            x, y = row['x'], row['y']
            rssi_file = os.path.join(database_folder, f"{point}.txt")
            if os.path.exists(rssi_file):
                rssi_data = parse_rssi_file(rssi_file)
                distributions = estimate_distributions(rssi_data)
                self.locations[point] = {
                    'coords': (x, y),
                    'distributions': distributions
                }
        print(f"Trained on {len(self.locations)} locations")

    def predict(self, test_rssi):
        best_location = None
        best_prob = float('-inf')

        for loc_id, loc_data in self.locations.items():
            log_prob = 0
            for node, rssi_value in [('A', test_rssi[0]), ('B', test_rssi[1]), ('C', test_rssi[2])]:
                if node in loc_data['distributions']:
                    mean = loc_data['distributions'][node]['mean']
                    std = loc_data['distributions'][node]['std']
                    prob = norm.pdf(rssi_value, mean, std)
                    if prob > 0:
                        log_prob += np.log(prob)
                    else:
                        log_prob += -1e10

            if log_prob > best_prob:
                best_prob = log_prob
                best_location = loc_id

        return self.locations[best_location]['coords'], best_location, best_prob

    def evaluate(self, test_data, test_folder=None):
        errors = []
        predictions = []

        for idx, row in test_data.iterrows():
            actual_coords = np.array([row['x'], row['y']])
            if test_folder:
                test_file = os.path.join(test_folder, f"T{idx+1}.txt")
                if os.path.exists(test_file):
                    rssi = get_mean_rssi_from_file(test_file)
                else:
                    rssi = [-row['RSSI A'], -row['RSSI B'], -row['RSSI C']]
            else:
                rssi = [-row['RSSI A'], -row['RSSI B'], -row['RSSI C']]

            pred_coords, loc_id, prob = self.predict(rssi)
            pred_coords = np.array(pred_coords)
            error = np.sqrt(np.sum((pred_coords - actual_coords) ** 2))
            errors.append(error)
            predictions.append({
                'actual': actual_coords,
                'predicted': pred_coords,
                'location_id': loc_id,
                'error': error
            })

        return errors, predictions

# Load data
print("Loading Scenario1 data...")
database = pd.read_csv('Database_Scenario1.csv')
tests = pd.read_csv('Tests_Scenario1.csv')
print(f"Database: {len(database)} fingerprints")
print(f"Tests: {len(tests)} test points")

# Check if BLE folder exists
ble_db_folder = 'Pathloss/BLE' if os.path.exists('Pathloss/BLE') else None

# Initialize and train
nb = NaiveBayesLocalizer()
if ble_db_folder:
    nb.fit(database, ble_db_folder)
else:
    print("Warning: BLE folder not found")

# Evaluate
print("\nEvaluating on test points...")
errors, predictions = nb.evaluate(tests)

# Results
print("\n" + "="*60)
print("NAIVE BAYES RESULTS - Scenario 1")
print("="*60)
print(f"Mean Error:   {np.mean(errors):.3f} m")
print(f"Median Error: {np.median(errors):.3f} m")
print(f"Std Error:    {np.std(errors):.3f} m")
print(f"Max Error:    {np.max(errors):.3f} m")
print(f"Min Error:    {np.min(errors):.3f} m")

print("\n" + "="*60)
print("COMPARISON: Naive Bayes vs K-NN (Scenario 1)")
print("="*60)
print(f"{'Method':<20} {'Mean Error (m)':<15} {'Median (m)':<12}")
print("-"*50)
print(f"{'Naive Bayes':<20} {np.mean(errors):<15.3f} {np.median(errors):<12.3f}")
print(f"{'K-NN (Gaussian k=10)':<20} {1.897:<15.3f} {1.919:<12.3f}")

# Visualization
fig, ax = plt.subplots(figsize=(10, 6))
db_coords = database[['x', 'y']].values
test_coords = tests[['x', 'y']].values
pred_coords = np.array([p['predicted'] for p in predictions])

ax.scatter(db_coords[:, 0], db_coords[:, 1], c='lightblue', s=100, alpha=0.6, label='Database', edgecolors='blue')
ax.scatter(test_coords[:, 0], test_coords[:, 1], c='green', s=150, marker='s', label='Actual', edgecolors='darkgreen')
ax.scatter(pred_coords[:, 0], pred_coords[:, 1], c='red', s=150, marker='x', label='Predicted')

for i in range(len(test_coords)):
    ax.plot([test_coords[i, 0], pred_coords[i, 0]],
            [test_coords[i, 1], pred_coords[i, 1]], 'r--', alpha=0.5, linewidth=1)

ax.set_xlabel('x (meters)')
ax.set_ylabel('y (meters)')
ax.set_title(f'Naive Bayes Localization - Scenario 1 (Mean Error={np.mean(errors):.2f}m)')
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_aspect('equal')

plt.tight_layout()
plt.savefig('scenario1_naive_bayes_results.png', dpi=150)
print(f"\nVisualization saved to: scenario1_naive_bayes_results.png")

print("\nDone!")