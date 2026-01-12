import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import timedelta

df = pd.read_csv('/Users/ivk/Downloads/Honduras_Elections_GDELT_2025_RAW_DATA_2000_FULL_FEATURES (1).csv')
if df['DATE'].dtype in ['int64', 'float64']:
    df['DATE'] = pd.to_datetime(df['DATE'].astype(str), format='%Y%m%d%H%M%S', errors='coerce')
else:
    df['DATE'] = pd.to_datetime(df['DATE'], format='%Y%m%d%H%M%S', errors='coerce')

initial_count = len(df)
df = df.dropna(subset=['DATE'])
dropped = initial_count - len(df)
if dropped > 0:
    print(f"Warning: Dropped {dropped} rows with invalid dates")
if len(df) == 0:
    raise ValueError("No valid dates found in the dataset! Check DATE column format.")
df['DATE'] = df['DATE'].dt.normalize() 

# DAILY AGGREGATION & FEATURE ENGINEERING

def create_daily_features(df):
    """Aggregate article-level data to daily features"""
    
    daily = df.groupby('DATE').agg({
        'DocumentIdentifier': 'count','article_tone_score': ['mean', 'std', 'min', 'max'],'is_protest_article': 'sum','is_violence_article': 'sum','is_election_article': 'sum','is_corruption_article': 'sum','is_hr_article': 'sum','is_death_article': 'sum','is_foreign_source': 'sum','total_mentions': 'sum','word_count': 'mean'
    }).reset_index()
    
    daily.columns = ['date', 'num_articles', 'avg_tone', 'tone_std', 'tone_min', 'tone_max', 'num_protests', 'num_violence', 'num_election','num_corruption', 'num_hr', 'num_deaths', 'num_foreign','total_mentions', 'avg_word_count']
    daily['tone_std'] = daily['tone_std'].fillna(0)
    
    # Calculate proportions
    daily['pct_protest'] = daily['num_protests'] / daily['num_articles'].replace(0, np.nan)
    daily['pct_protest'] = daily['pct_protest'].fillna(0)
    daily['pct_violence'] = daily['num_violence'] / daily['num_articles']
    daily['pct_election'] = daily['num_election'] / daily['num_articles']
    daily['pct_corruption'] = daily['num_corruption'] / daily['num_articles']
    daily['pct_hr'] = daily['num_hr'] / daily['num_articles']
    daily['pct_deaths'] = daily['num_deaths'] / daily['num_articles']
    daily['pct_foreign'] = daily['num_foreign'] / daily['num_articles']
    
    # Rolling features (3-day windows)
    daily['tone_volatility'] = daily['avg_tone'].rolling(window=3, min_periods=3).std()
    daily['articles_trend'] = daily['num_articles'].rolling(window=3, min_periods=1).mean()
    daily['violence_trend'] = daily['num_violence'].rolling(window=3, min_periods=1).mean()
    
    # Lagged features for early warning (7 days)
    for lag in [1, 3, 7]:
        daily[f'tone_lag{lag}'] = daily['avg_tone'].shift(lag)
        daily[f'violence_lag{lag}'] = daily['num_violence'].shift(lag)
        daily[f'protest_lag{lag}'] = daily['num_protests'].shift(lag)
    
    return daily
daily_df = create_daily_features(df)
print(f"\nDaily aggregation complete: {len(daily_df)} days")

def create_escalation_labels(daily_df):
    """Create escalation/Tension/Calm labels using SIMPLIFIED, violence-focused rules"""
    
    # Calculate percentiles
    violence_p75 = daily_df['num_violence'].quantile(0.75)
    violence_p90 = daily_df['num_violence'].quantile(0.90)
    violence_p95 = daily_df['num_violence'].quantile(0.95)
    tone_p25 = daily_df['avg_tone'].quantile(0.25)
    tone_p10 = daily_df['avg_tone'].quantile(0.10)
    protest_p75 = daily_df['num_protests'].quantile(0.75)
    protest_p90 = daily_df['num_protests'].quantile(0.90)
    
    print("\n" + "="*50)
    print("DATA DISTRIBUTION (for threshold calibration)")
    print("="*50)
    print(f"Violence articles - 75th: {violence_p75:.1f}, 90th: {violence_p90:.1f}, 95th: {violence_p95:.1f}")
    print(f"Avg tone - 25th: {tone_p25:.2f}, 10th: {tone_p10:.2f}")
    print(f"Protest articles - 75th: {protest_p75:.1f}, 90th: {protest_p90:.1f}")
    
    def classify_day(row):
        is_escalation = (
            # Very high violence (95th percentile)
            row['num_violence'] >= violence_p95 or
            # High violence + very negative tone
            (row['num_violence'] >= violence_p90 and row['avg_tone'] < tone_p10) or
            # Mass protests + violence
            (row['num_protests'] >= protest_p90 and row['num_violence'] >= violence_p75) or
            # Any deaths + high violence
            (row['num_deaths'] >= 1 and row['num_violence'] >= violence_p90) or
            # Multiple deaths (rare but definite escalation)
            row['num_deaths'] >= 2 or
            # Extreme negative tone + high coverage
            (row['avg_tone'] < tone_p10 and row['num_violence'] >= violence_p90)
        )
        
        if is_escalation:
            return 'escalation'
        
        is_tension = (
            # Elevated violence (75-90th percentile)
            (row['num_violence'] >= violence_p75) or
            # High protests
            (row['num_protests'] >= protest_p75) or
            # Negative tone + moderate violence
            (row['avg_tone'] < tone_p25 and row['num_violence'] >= violence_p75 * 0.7) or
            # Any death
            (row['num_deaths'] >= 1) or
            # High violence proportion
            (row['pct_violence'] > 0.35 and row['num_articles'] >= 20)
        )
        if is_tension:
            return 'Tension'
        return 'Calm'
    daily_df['escalation_label'] = daily_df.apply(classify_day, axis=1)
    
    # Show distribution
    distribution = daily_df['escalation_label'].value_counts(normalize=True) * 100
    print("\n" + "="*50)
    print("UPDATED LABEL DISTRIBUTION")
    print("="*50)
    for label in ['escalation', 'Tension', 'Calm']:
        count = (daily_df['escalation_label'] == label).sum()
        pct = distribution.get(label, 0)
        print(f"{label}: {count} days ({pct:.1f}%)")
    
    return daily_df


daily_df = create_escalation_labels(daily_df)
# STEP 3: PREPARE FEATURES FOR CLASSIFICATION

# Feature columns for model
feature_cols = [
    'num_articles', 'avg_tone', 'tone_std', 'tone_min', 'tone_max','num_protests', 'num_violence', 'num_election', 'num_corruption','num_hr', 'num_deaths', 'num_foreign', 'total_mentions',
    'pct_protest', 'pct_violence', 'pct_election', 'pct_corruption',
    'pct_hr', 'pct_deaths', 'pct_foreign',
    'tone_volatility', 'articles_trend', 'violence_trend'
]

# Remove rows with NaN (from rolling/lagging)
model_df = daily_df.dropna(subset=feature_cols + ['escalation_label']).copy()

X = model_df[feature_cols]
y = model_df['escalation_label']

print(f"\nModel dataset: {len(model_df)} days with complete features")

#TRAIN CLASSIFICATION MODELS
split_idx = int(len(model_df) * 0.6)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
dates_test = model_df['date'].iloc[split_idx:]
print("\nTrain label distribution:")
print(y_train.value_counts())

print("\nTest label distribution:")
print(y_test.value_counts())


print(f"\nTrain set: {len(X_train)} days")
print(f"Test set: {len(X_test)} days")

# Standardize features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
# MODEL 1: RANDOM FOREST

print("\n" + "="*50)
print("RANDOM FOREST CLASSIFIER")
print("="*50)

rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_split=5,
    class_weight='balanced',
    random_state=42
)

rf_model.fit(X_train_scaled, y_train)

y_pred_rf = rf_model.predict(X_test_scaled)
y_proba_rf = rf_model.predict_proba(X_test_scaled)

confidence_rf = np.max(y_proba_rf, axis=1)

print("\nRandom Forest Performance:")
print(classification_report(y_test, y_pred_rf))

cv_scores = cross_val_score(rf_model, X_train_scaled, y_train, cv=5)
print(f"Cross-validation accuracy: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")

# MODEL 2: LOGISTIC REGRESSION

print("\n" + "="*50)
print("LOGISTIC REGRESSION")
print("="*50)

lr_model = LogisticRegression(
    multi_class='multinomial',
    class_weight='balanced',
    max_iter=1000,
    random_state=42
)

lr_model.fit(X_train_scaled, y_train)

y_pred_lr = lr_model.predict(X_test_scaled)
y_proba_lr = lr_model.predict_proba(X_test_scaled)
confidence_lr = np.max(y_proba_lr, axis=1)

print("\nLogistic Regression Performance:")
print(classification_report(y_test, y_pred_lr))

print("\n" + "="*50)
print("SAMPLE PREDICTIONS WITH CONFIDENCE")
print("="*50)

# Create results dataframe
results_df = pd.DataFrame({
    'date': dates_test.values,
    'true_label': y_test.values,
    'rf_prediction': y_pred_rf,
    'rf_confidence': confidence_rf,
    'lr_prediction': y_pred_lr,
    'lr_confidence': confidence_lr
})

# Show predictions for each class (RF vs LR)
for label in ['escalation', 'Tension', 'Calm']:
    subset = results_df[results_df['true_label'] == label]

    if subset.empty:
        print(f"\n{label} predictions: (no {label} days in the test period)")
        continue

    print(f"\n{label} predictions:")
    for _, row in subset.head(3).iterrows():
        date_str = row['date'].strftime('%b %d, %Y')
        print(
            f"  {date_str}: "
            f"RF → {row['rf_prediction']} ({row['rf_confidence']*100:.1f}%), "
            f"LR → {row['lr_prediction']} ({row['lr_confidence']*100:.1f}%)"
        )


#  EARLY WARNING SYSTEM (t+7 prediction)
print("\n" + "="*50)
print("EARLY WARNING SYSTEM (7-DAY AHEAD PREDICTION)")
print("="*50)

# Prepare lagged features for early warning
early_warning_features =  ['tone_lag1', 'tone_lag3', 'tone_lag7',
                                          'violence_lag1', 'violence_lag3', 'violence_lag7',
                                          'protest_lag1', 'protest_lag3', 'protest_lag7']

# Create target: escalation label 7 days ahead
ew_df = daily_df.copy()
ew_df['escalation_label_future'] = ew_df['escalation_label'].shift(-7)

# Remove NaN
ew_df = ew_df.dropna(subset=early_warning_features + ['escalation_label_future'])

X_ew = ew_df[early_warning_features]
y_ew = ew_df['escalation_label_future']

# Split
split_ew = int(len(ew_df) * 0.8)
X_ew_train, X_ew_test = X_ew.iloc[:split_ew], X_ew.iloc[split_ew:]
y_ew_train, y_ew_test = y_ew.iloc[:split_ew], y_ew.iloc[split_ew:]
dates_ew_test = ew_df['date'].iloc[split_ew:]
print("\nEarly-warning train label distribution:")
print(y_ew_train.value_counts())

print("\nEarly-warning test label distribution:")
print(y_ew_test.value_counts())


# Scale
scaler_ew = StandardScaler()
X_ew_train_scaled = scaler_ew.fit_transform(X_ew_train)
X_ew_test_scaled = scaler_ew.transform(X_ew_test)

# Train early warning model
rf_ew_model = RandomForestClassifier(
    n_estimators=150,
    max_depth=12,
    class_weight='balanced',
    random_state=42
)

rf_ew_model.fit(X_ew_train_scaled, y_ew_train)

y_ew_pred = rf_ew_model.predict(X_ew_test_scaled)
y_ew_proba = rf_ew_model.predict_proba(X_ew_test_scaled)

print("\nEarly Warning Model (7-day ahead) Performance:")
print(classification_report(y_ew_test, y_ew_pred))

# Show early warning examples
print("\nEarly Warning Examples:")
ew_results = pd.DataFrame({
    'current_date': dates_ew_test.values,
    'predicted_7days_ahead': y_ew_pred,
    'actual_7days_ahead': y_ew_test.values,
    'confidence': np.max(y_ew_proba, axis=1)
})

escalation_warnings = ew_results[ew_results['predicted_7days_ahead'] == 'escalation'].head(5)
for _, row in escalation_warnings.iterrows():
    future_date = row['current_date'] + timedelta(days=7)
    print(f"  Warning on {row['current_date'].strftime('%b %d')}: "
          f"{future_date.strftime('%b %d')} predicted as {row['predicted_7days_ahead']} "
          f"({row['confidence']*100:.1f}% confidence)")

#  FEATURE IMPORTANCE

print("\n" + "="*50)
print("TOP 10 MOST IMPORTANT FEATURES")
print("="*50)

ew_feature_importance = pd.DataFrame({
    'feature': early_warning_features,
    'importance': rf_ew_model.feature_importances_
})

# ============================================
# 1. escalation TIMELINE - Most Important View
# ============================================
timeline_df = results_df.copy()
timeline_df['label_numeric'] = timeline_df['true_label'].map({'Calm': 0, 'Tension': 1, 'escalation': 2})
timeline_df['pred_numeric'] = timeline_df['lr_prediction'].map({'Calm': 0, 'Tension': 1, 'escalation': 2})

# Use actual dates from model_df for context
full_timeline = model_df.copy()
full_timeline['label_numeric'] = full_timeline['escalation_label'].map({'Calm': 0, 'Tension': 1, 'escalation': 2})

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.facecolor'] = 'white'

# Create focused 2x2 grid
fig, axes = plt.subplots(2, 2, figsize=(16, 10))
axes[0, 0].fill_between(full_timeline['date'], 0, full_timeline['label_numeric'], 
                        alpha=0.3, label='Historical', step='mid', color='gray')
axes[0, 0].plot(timeline_df['date'], timeline_df['label_numeric'], 'o-', 
               label='Actual (Test)', alpha=0.8, linewidth=2, markersize=6, color='#2E86AB')
axes[0, 0].plot(timeline_df['date'], timeline_df['pred_numeric'], 's--', 
               label='Predicted', alpha=0.8, linewidth=2, markersize=5, color='#A23B72')

# Highlight misclassifications
misclass = timeline_df[timeline_df['true_label'] != timeline_df['lr_prediction']]
axes[0, 0].scatter(misclass['date'], misclass['label_numeric'], 
                   color='red', s=100, marker='x', linewidths=3, 
                   label='Misclassified', zorder=5)

axes[0, 0].set_yticks([0, 1, 2])
axes[0, 0].set_yticklabels(['Calm', 'Watch', 'Escalation'])
axes[0, 0].set_xlabel('Date', fontsize=11, fontweight='bold')
axes[0, 0].set_ylabel('Escalation Level', fontsize=11, fontweight='bold')
axes[0, 0].set_title('Escalation Timeline: Predictions vs Reality', fontsize=13, fontweight='bold')
axes[0, 0].legend(loc='upper left', framealpha=0.9)
axes[0, 0].grid(True, alpha=0.3)
axes[0, 0].tick_params(axis='x', rotation=45)

# ============================================
# 3. TOP PREDICTIVE FEATURES - What Matters
# ============================================
top_n = 8
top_features = ew_feature_importance.head(top_n)

colors = plt.cm.viridis(np.linspace(0.3, 0.9, top_n))
bars = axes[1, 0].barh(range(top_n), top_features['importance'].values, color=colors, edgecolor='black')

axes[1, 0].set_yticks(range(top_n))
axes[1, 0].set_yticklabels(top_features['feature'].values)
axes[1, 0].set_xlabel('Feature Importance', fontsize=11, fontweight='bold')
axes[1, 0].set_title('Top 8 Escalation Predictors', fontsize=13, fontweight='bold')
axes[1, 0].invert_yaxis()
axes[1, 0].grid(True, alpha=0.3, axis='x')

# Add percentage labels
for i, (bar, imp) in enumerate(zip(bars, top_features['importance'].values)):
    axes[1, 0].text(imp + 0.002, i, f'{imp:.3f}', 
                   va='center', fontsize=9, fontweight='bold')


# ============================================
# Final Touches
# ============================================
plt.tight_layout()
plt.show()

# ============================================
# BONUS: Single escalation Focus Chart
# ============================================
fig2, ax = plt.subplots(1, 1, figsize=(14, 6))

# Get all escalation days
all_escalation = daily_df[daily_df['escalation_label'] == 'escalation'].copy()

# Plot key indicators
ax2 = ax.twinx()

# Violence and protests on left axis
ax.bar(all_escalation['date'], all_escalation['num_violence'], alpha=0.6, color='#D62828', 
       label='Violence Articles', width=0.8)
ax.bar(all_escalation['date'], all_escalation['num_protests'], alpha=0.4, color='#F77F00', 
       label='Protest Articles', width=0.8, bottom=all_escalation['num_violence'])

# Tone on right axis
ax2.plot(all_escalation['date'], all_escalation['avg_tone'], 'o-', color='#003049', 
        linewidth=2.5, markersize=8, label='Avg Tone', alpha=0.8)
ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.5, linewidth=1)

ax.set_xlabel('Escalation Day', fontsize=12, fontweight='bold')
ax.set_ylabel('Article Count', fontsize=12, fontweight='bold', color='#D62828')
ax2.set_ylabel('Tone Score', fontsize=12, fontweight='bold', color='#003049')
ax.set_title('Escalation Days: Violence, Protests & Sentiment', fontsize=14, fontweight='bold', pad=20)

ax.tick_params(axis='x', rotation=45)
ax.tick_params(axis='y', labelcolor='#D62828')
ax2.tick_params(axis='y', labelcolor='#003049')

# Combine legends
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left', framealpha=0.9)

ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.show()


# ============================================
# SUMMARY OUTPUT
# ============================================

print("\n" + "="*70)
print("escalation DAY CLASSIFICATION - SUMMARY")
print("="*70)

print(f"""
Dataset Overview:
  • Total articles: {len(df):,}
  • Date range: {df['DATE'].min().strftime('%Y-%m-%d')} to {df['DATE'].max().strftime('%Y-%m-%d')}
  • Daily observations: {len(daily_df)}
  
Label Distribution:
  • escalation days: {(daily_df['escalation_label'] == 'escalation').sum()} ({(daily_df['escalation_label'] == 'escalation').sum()/len(daily_df)*100:.1f}%)
  • Tension days: {(daily_df['escalation_label'] == 'Tension').sum()} ({(daily_df['escalation_label'] == 'Tension').sum()/len(daily_df)*100:.1f}%)
  • Calm days: {(daily_df['escalation_label'] == 'Calm').sum()} ({(daily_df['escalation_label'] == 'Calm').sum()/len(daily_df)*100:.1f}%)

Model Performance (Test Set):
  Random Forest:
    • Overall Accuracy: {(y_pred_rf == y_test).sum() / len(y_test) * 100:.1f}%
    • Average Confidence: {confidence_rf.mean()*100:.1f}%
  
  Logistic Regression:
    • Overall Accuracy: {(y_pred_lr == y_test).sum() / len(y_test) * 100:.1f}%
    • Average Confidence: {confidence_lr.mean()*100:.1f}%

Early Warning System (7-day ahead):
  • Accuracy: {(y_ew_pred == y_ew_test).sum() / len(y_ew_test) * 100:.1f}%
  • escalation warnings issued: {(y_ew_pred == 'escalation').sum()}

Top 3 Predictive Features:
  1. {ew_feature_importance.iloc[0]['feature']}: {ew_feature_importance.iloc[0]['importance']:.3f}
  2. {ew_feature_importance.iloc[1]['feature']}: {ew_feature_importance.iloc[1]['importance']:.3f}
  3. {ew_feature_importance.iloc[2]['feature']}: {ew_feature_importance.iloc[2]['importance']:.3f}
""")

print("="*70)
print("✓ escalation Day Classification Complete!")
print("="*70)

# Save results
results_df.to_csv('escalation_classification_predictions.csv', index=False)
ew_results.to_csv('early_warning_predictions.csv', index=False)
daily_df.to_csv('daily_features_with_labels.csv', index=False)

print("\nFiles saved:")
print("  • escalation_classification_predictions.csv")
print("  • early_warning_predictions.csv")
print("  • daily_features_with_labels.csv")
print("  • escalation_classification_analysis.png")