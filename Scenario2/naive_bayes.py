"""
Naive Bayes Fingerprinting for Indoor Localization
Using Scenario2 BLE RSSI Dataset with Raw RSSI Distributions
"""

import os
import numpy as np
import pandas as pd
from scipy.stats import norm
import matplotlib.pyplot as plt

def parse_rssi_file(filepath):
    """
    Parse RSSI file and extract readings for each node
    Returns dict with 'A', 'B', 'C' keys containing RSSI values
    Note: Raw files have negative RSSI values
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
    Returns [mean_A, mean_B, mean_C] (negative values)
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
                'std': np.std(values) if np.std(values) > 0 else 1.0  # Avoid zero std
            }
    return distributions

class NaiveBayesLocalizer:
    """
    Naive Bayes classifier for indoor localization
    Assumes RSSI values follow Gaussian distribution at each location
    """

    def __init__(self):
        self.locations = {}  # location_id -> {coords: (x,y), distributions: {A: {mean, std}, B: {...}, C: {...}}}

    def fit(self, database_coords, database_folder):
        """
        Train the model using database coordinates and raw RSSI files
        """
        print("Training Naive Bayes model...")

        for idx, row in database_coords.iterrows():
            point = int(row['Point']) if 'Point' in row else idx + 1
            x, y = row['x'], row['y']

            # Load raw RSSI data for this location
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
        """
        Predict location given RSSI values [RSSI_A, RSSI_B, RSSI_C]
        Returns predicted (x, y) coordinates
        """
        # Convert to negative RSSI if positive (dataset uses positive values in CSV)
        rssi_a, rssi_b, rssi_c = test_rssi

        best_location = None
        best_prob = float('-inf')

        for loc_id, loc_data in self.locations.items():
            # Calculate log probability (Naive Bayes assumption: independence)
            log_prob = 0

            for node, rssi_value in [('A', rssi_a), ('B', rssi_b), ('C', rssi_c)]:
                if node in loc_data['distributions']:
                    mean = loc_data['distributions'][node]['mean']
                    std = loc_data['distributions'][node]['std']

                    # Gaussian probability
                    prob = norm.pdf(rssi_value, mean, std)
                    if prob > 0:
                        log_prob += np.log(prob)
                    else:
                        log_prob += -1e10  # Very low probability

            if log_prob > best_prob:
                best_prob = log_prob
                best_location = loc_id

        return self.locations[best_location]['coords'], best_location, best_prob

    def evaluate(self, test_data, test_folder=None):
        """
        Evaluate on test data
        If test_folder is provided, use raw RSSI files for testing
        """
        errors = []
        predictions = []

        for idx, row in test_data.iterrows():
            actual_coords = np.array([row['x'], row['y']])

            # Use raw test files if available, otherwise use CSV values (convert to negative)
            if test_folder:
                test_file = os.path.join(test_folder, f"T{idx+1}.txt")
                if os.path.exists(test_file):
                    rssi = get_mean_rssi_from_file(test_file)
                else:
                    # Fallback to CSV values (convert positive to negative)
                    rssi = [-row['RSSI A'], -row['RSSI B'], -row['RSSI C']]
            else:
                # Convert CSV positive values to negative
                rssi = [-row['RSSI A'], -row['RSSI B'], -row['RSSI C']]

            pred_coords, loc_id, prob = self.predict(rssi)
            pred_coords = np.array(pred_coords)

            error = np.sqrt(np.sum((pred_coords - actual_coords) ** 2))
            errors.append(error)
            predictions.append({
                'actual': actual_coords,
                'predicted': pred_coords,
                'location_id': loc_id,
                'error': error,
                'probability': prob
            })

        return errors, predictions

# Load coordinate data
print("Loading Scenario2 data...")
database = pd.read_csv('Database_Scenario2.csv')
tests = pd.read_csv('Tests_Scenario2.csv')

print(f"Database: {len(database)} fingerprints")
print(f"Tests: {len(tests)} test points")

# Initialize and train
nb = NaiveBayesLocalizer()
nb.fit(database, 'BLE/Database')

# Evaluate
print("\nEvaluating on test points...")
print("Using raw RSSI test files from BLE/Tests/")
errors, predictions = nb.evaluate(tests, test_folder='BLE/Tests')

# Results
print("\n" + "="*60)
print("NAIVE BAYES RESULTS - Scenario 2")
print("="*60)
print(f"Mean Error:   {np.mean(errors):.3f} m")
print(f"Median Error: {np.median(errors):.3f} m")
print(f"Std Error:    {np.std(errors):.3f} m")
print(f"Max Error:    {np.max(errors):.3f} m")
print(f"Min Error:    {np.min(errors):.3f} m")

# Detailed results
print("\n" + "="*60)
print("DETAILED RESULTS")
print("="*60)
print(f"{'Point':<6} {'Actual (x,y)':<15} {'Predicted (x,y)':<18} {'Loc':<5} {'Error (m)':<10}")
print("-"*60)

for i, pred in enumerate(predictions):
    actual = pred['actual']
    predicted = pred['predicted']
    print(f"{i+1:<6} ({actual[0]:.2f}, {actual[1]:.2f})      ({predicted[0]:.2f}, {predicted[1]:.2f})        {pred['location_id']:<5} {pred['error']:.3f}")

# Compare with K-NN
print("\n" + "="*60)
print("COMPARISON: Naive Bayes vs K-NN (Scenario 2)")
print("="*60)
print(f"{'Method':<20} {'Mean Error (m)':<15} {'Median (m)':<12}")
print("-"*50)
print(f"{'Naive Bayes':<20} {np.mean(errors):<15.3f} {np.median(errors):<12.3f}")
print(f"{'K-NN (Gaussian k=2)':<20} {1.308:<15.3f} {1.162:<12.3f}")

# Visualization
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Plot 1: Error distribution
axes[0].hist(errors, bins=10, edgecolor='black', alpha=0.7)
axes[0].axvline(np.mean(errors), color='red', linestyle='--', label=f'Mean: {np.mean(errors):.2f}m')
axes[0].set_xlabel('Localization Error (m)')
axes[0].set_ylabel('Frequency')
axes[0].set_title('Naive Bayes Error Distribution')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Plot 2: Actual vs Predicted
db_coords = database[['x', 'y']].values
test_coords = tests[['x', 'y']].values
pred_coords = np.array([p['predicted'] for p in predictions])

axes[1].scatter(db_coords[:, 0], db_coords[:, 1], c='lightblue', s=100, alpha=0.6, label='Database', edgecolors='blue')
axes[1].scatter(test_coords[:, 0], test_coords[:, 1], c='green', s=150, marker='s', label='Actual', edgecolors='darkgreen')
axes[1].scatter(pred_coords[:, 0], pred_coords[:, 1], c='red', s=150, marker='x', label='Predicted')

for i in range(len(test_coords)):
    axes[1].plot([test_coords[i, 0], pred_coords[i, 0]],
                 [test_coords[i, 1], pred_coords[i, 1]], 'r--', alpha=0.5, linewidth=1)

axes[1].set_xlabel('x (meters)')
axes[1].set_ylabel('y (meters)')
axes[1].set_title(f'Naive Bayes Localization (Mean Error={np.mean(errors):.2f}m)')
axes[1].legend()
axes[1].grid(True, alpha=0.3)
axes[1].set_aspect('equal')

plt.tight_layout()
plt.savefig('scenario2_naive_bayes_results.png', dpi=150)
print(f"\nVisualization saved to: scenario2_naive_bayes_results.png")

print("\nDone!")