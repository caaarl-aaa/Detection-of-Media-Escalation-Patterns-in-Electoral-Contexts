import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.decomposition import PCA

csv_path = "/Users/ivk/Downloads/Honduras_Elections_GDELT_2025_RAW_DATA_2000_FULL_FEATURES (1).csv"

df_raw = pd.read_csv(csv_path)
print("Loaded CSV:", df_raw.shape)
print("Columns:", df_raw.columns.tolist())


df_raw["date"] = pd.to_datetime(df_raw["DATE"].astype(str), format="%Y%m%d%H%M%S").dt.floor("D")

binary_cols = [
    "is_protest_article",
    "is_violence_article",
    "is_election_article",
    "is_corruption_article",
    "is_hr_article",
    "is_death_article",
    "is_foreign_source",
]

for col in binary_cols:
    if col in df_raw.columns:
        df_raw[col] = df_raw[col].fillna(0).astype(int)

#Derive extra theme-based flags from V2Themes 
df_raw["is_threat_article"] = df_raw["V2Themes"].str.contains("THREATEN", case=False, na=False).astype(int)
df_raw["is_econ_article"]   = df_raw["V2Themes"].str.contains("ECON", case=False, na=False).astype(int)
df_raw["is_crime_article"]  = df_raw["V2Themes"].str.contains("CRIME", case=False, na=False).astype(int)

# anomaly related theme flags
df_raw["is_vote_fraud"] = df_raw["V2Themes"].str.contains("VOTE_FRAUD|ELECTION_FRAUD|BALLOT_STUFFING|VOTE_IRREGULARITIES", case=False, na=False).astype(int)
df_raw["is_election_dispute"] = df_raw["V2Themes"].str.contains("ELECTION_DISPUTE|DISPUTE_ELECTION|ELECTION_escalation", case=False, na=False).astype(int)
df_raw["is_political_scandal"] = df_raw["V2Themes"].str.contains("SCANDAL|CORRUPTION", case=False, na=False).astype(int)
df_raw["is_intimidation"] = df_raw["V2Themes"].str.contains("INTIMIDATION", case=False, na=False).astype(int)
df_raw["is_coup_related"] = df_raw["V2Themes"].str.contains("COUP_ATTEMPT", case=False, na=False).astype(int)
df_raw["is_international_condemn"] = df_raw["V2Themes"].str.contains("CONDEMN|SANCTIONS|OAS|EU_MONITOR|OBSERVER", case=False, na=False).astype(int)


# Aggregate to daily-level features
daily = (
    df_raw
    .groupby("date", as_index=False)
    .agg(
        num_articles       = ("DocumentIdentifier", "nunique"),
        num_sources        = ("SourceCommonName", "nunique"),
        avg_tone           = ("article_tone_score", "mean"),
        tone_std           = ("article_tone_score", "std"),
        tone_min           = ("article_tone_score", "min"),
        tone_max           = ("article_tone_score", "max"),
        num_protests       = ("is_protest_article", "sum"),
        num_violence       = ("is_violence_article", "sum"),
        num_threats        = ("is_threat_article", "sum"),
        num_econ           = ("is_econ_article", "sum"),
        num_corruption     = ("is_corruption_article", "sum"),
        num_crime          = ("is_crime_article", "sum"),
        num_foreign_sources= ("is_foreign_source", "sum"),
        num_vote_fraud = ("is_vote_fraud", "sum"),
        num_election_dispute = ("is_election_dispute", "sum"),
        num_political_scandal = ("is_political_scandal", "sum"),
        num_intimidation = ("is_intimidation", "sum"),
        num_coup_related = ("is_coup_related", "sum"),
        num_international_condemn = ("is_international_condemn", "sum")
    )
)

# Handle NaNs
daily = daily.fillna(0)

# Sort by date for time-series plots
daily = daily.sort_values("date").reset_index(drop=True)

print("Daily shape:", daily.shape)
print(daily.head())
# MODULE 2: CLUSTERING + REGRESSION ANALYSIS

def find_optimal_k(df, features, k_min=2, k_max=5, random_state=42):
    #Try several values of k and pick the one with best silhouette score.
    X = df[features].copy().fillna(0).values
    X = StandardScaler().fit_transform(X)
    scores = {}
    print("\n>>> Searching for optimal number of clusters (k)")
    for k in range(k_min, k_max + 1):
        kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = kmeans.fit_predict(X)
        score = silhouette_score(X, labels)
        scores[k] = score
        print(f"   k={k}: silhouette={score:.3f}")
    best_k = max(scores, key=scores.get)
    print(f"\n✅ Selected k={best_k} with silhouette={scores[best_k]:.3f}\n")
    return best_k

def run_clustering_analysis(daily, 
                            n_clusters=None, 
                            clustering_features=None,
                            random_state=42):
    
    #Cluster days,automatically choose k by silhouette score.
    
    df = daily.copy()
    df = df.sort_values('date').reset_index(drop=True)
    
    # features 
    if clustering_features is None:
        clustering_features = [
            'num_articles',
            'avg_tone',
            'num_protests',
            'num_violence',
            'num_foreign_sources',
            'num_vote_fraud',
            'num_election_dispute',
            'num_political_scandal',
            'num_intimidation',
            'num_international_condemn'
        ]


    # Keep only features that exist
    clustering_features = [f for f in clustering_features if f in df.columns]

    if not clustering_features:
        raise ValueError(
            "No clustering features found. "
            f"Available columns: {df.columns.tolist()}"
        )
    
    # Handle missing values
    df[clustering_features] = df[clustering_features].fillna(0)
    
    # Auto-select k 
    if n_clusters is None:
        n_clusters = find_optimal_k(df, clustering_features, k_min=2, k_max=5,
                                    random_state=random_state)

    # Standardize + k-means 
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[clustering_features])
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    df['cluster'] = kmeans.fit_predict(X_scaled)
    
    # cluster quality
    silhouette = silhouette_score(X_scaled, df['cluster'])
    davies_bouldin = davies_bouldin_score(X_scaled, df['cluster'])
    
    
    cluster_stats = df.groupby('cluster').agg({
        'date': 'count',
        'num_articles': ['mean', 'std'],
        'avg_tone': ['mean', 'std'],
        'num_protests': 'mean',
        'num_violence': 'mean',
        'num_foreign_sources': 'mean'
    }).round(2)
    
    cluster_stats.columns = ['_'.join(col).strip() for col in cluster_stats.columns.values]
    cluster_stats = cluster_stats.rename(columns={'date_count': 'num_days'})
    
    
    cluster_names = {}
    cluster_descriptions = {}
    
    overall_volume_median = df['num_articles'].median()
    overall_tone_median = df['avg_tone'].median()
    overall_escalation_median = (df['num_protests'] + df['num_violence']).median()
    
    for cluster_id in range(n_clusters):
        cluster_data = df[df['cluster'] == cluster_id]
        
        avg_volume = cluster_data['num_articles'].mean()
        avg_tone = cluster_data['avg_tone'].mean()
        avg_escalation = (cluster_data['num_protests'].mean() + 
                        cluster_data['num_violence'].mean())
        avg_foreign = cluster_data['num_foreign_sources'].mean()
        
        is_low_volume = avg_volume < overall_volume_median * 0.7
        is_high_volume = avg_volume > overall_volume_median * 1.3
        is_negative_tone = avg_tone < -1.0
        is_high_escalation = avg_escalation > overall_escalation_median * 1.5
        is_high_foreign = avg_foreign > df['num_foreign_sources'].median() * 1.5
        
        if is_low_volume and abs(avg_tone) < 1.0:
            name = f"Calm (C{cluster_id})"
            desc = "Low volume, near-neutral tone days"
        
        elif is_high_volume and is_high_escalation and is_negative_tone:
            name = f"escalation (C{cluster_id})"
            desc = "High volume, strongly negative, escalation-focused days"
        
        elif is_high_volume and not is_high_escalation and avg_tone > overall_tone_median:
            name = f"Hype (C{cluster_id})"
            desc = "High volume, more positive / sensational coverage"
        
        elif is_high_foreign and not is_high_escalation:
            name = f"Foreign-Attention (C{cluster_id})"
            desc = "Days with unusually high foreign media coverage"
        
        else:
            name = f"Routine (C{cluster_id})"
            desc = "Normal campaign coverage days"

        cluster_names[cluster_id] = name
        cluster_descriptions[cluster_id] = desc
    
    df['cluster_name'] = df['cluster'].map(cluster_names)
    
    metrics = {
        'silhouette_score': silhouette,
        'davies_bouldin_score': davies_bouldin,
        'n_clusters': n_clusters,
        'cluster_names': cluster_names,
        'cluster_descriptions': cluster_descriptions
    }

    
    return df, kmeans, scaler, cluster_stats, metrics, clustering_features


def run_within_cluster_regression(df_clustered, 
                                   target_col='avg_tone',
                                   predictor_cols=None):
    """
    STEP 2: Run separate regressions within each cluster
    """
    
    if predictor_cols is None:
        predictor_cols = [
            'num_articles', 'num_protests', 'num_violence', 
            'num_threats', 'num_econ', 'num_corruption', 
            'num_foreign_sources'
        ]
    
    predictor_cols = [c for c in predictor_cols if c in df_clustered.columns]
    
    clusters = sorted(df_clustered['cluster'].unique())
    
    models = {}
    coef_tables = {}
    metrics_dict = {}
    
    for cluster_id in clusters:
        cluster_data = df_clustered[df_clustered['cluster'] == cluster_id].copy()
        cluster_name = cluster_data['cluster_name'].iloc[0]
        
        # Skip if too few samples
        if len(cluster_data) < 10:
            print(f"📊 {cluster_name}: Too few samples ({len(cluster_data)}), skipping")
            continue
        
        
        X = cluster_data[predictor_cols].fillna(0).values
        y = cluster_data[target_col].fillna(0).values
        
        # Fit regression
        model = LinearRegression()
        model.fit(X, y)
        
        # Predictions and metrics
        y_pred = model.predict(X)
        mae = mean_absolute_error(y, y_pred)
        rmse = np.sqrt(mean_squared_error(y, y_pred))
        r2 = model.score(X, y)
        
        # Variance 
        variance_explained = r2 * 100
        
        # Store results
        models[cluster_id] = model
        
        # coefficient table
        coef_table = pd.DataFrame({
            'feature': predictor_cols,
            'coefficient': model.coef_,
            'abs_coefficient': np.abs(model.coef_)
        }).sort_values(by='abs_coefficient', ascending=False)
        
        coef_tables[cluster_id] = coef_table.drop('abs_coefficient', axis=1)
        
        metrics_dict[cluster_id] = {
            'n_samples': len(cluster_data),
            'MAE': mae,
            'RMSE': rmse,
            'R2': r2,
            'variance_explained': variance_explained
        }
        
        print(f"\n📈 {cluster_name} (n={len(cluster_data)} days):")
        print(f"   R² = {r2:.3f} ({variance_explained:.1f}% of tone variance explained)")
        
        # Top 3 drivers
        top_drivers = coef_table.head(3)
        print(f"   Top tone drivers:")
        for _, row in top_drivers.iterrows():
            direction = "increases" if row['coefficient'] > 0 else "decreases"
            print(f"     • {row['feature']}: {direction} tone (coef={row['coefficient']:.3f})")
        
        # insight for escalation days
        if 'escalation' in cluster_name:
            violence_coef = coef_table[coef_table['feature'] == 'num_violence']
            if not violence_coef.empty:
                violence_effect = abs(violence_coef['coefficient'].values[0])
                print(f"   💥 Violence coverage drives {variance_explained:.1f}% of tone variance")
        
        # insight for calm days
        if 'Calm' in cluster_name:
            econ_coef = coef_table[coef_table['feature'] == 'num_econ']
            if not econ_coef.empty:
                print(f"   💰 Economic news has stronger effect in calm periods")
    
    return models, coef_tables, metrics_dict


def detect_anomalous_days(
    df_clustered,
    tone_threshold=2.0,
    escalation_threshold=2.0,
    volume_threshold=2.5
):
    """
    STEP 3 (Upgraded): Detect abnormal days using
    - Tone anomalies (within-cluster z-scores)
    - Escalation theme anomalies (global z-scores)
    - Volume anomalies (global z-scores for num_articles)
    """
    df = df_clustered.copy()
    
    # 1) Tone-based anomalies 
    cluster_means = df.groupby('cluster')['avg_tone'].transform('mean')
    cluster_stds  = df.groupby('cluster')['avg_tone'].transform('std')
    
    cluster_stds_safe = cluster_stds.replace(0, 1)
    
    df['tone_zscore'] = (df['avg_tone'] - cluster_means) / cluster_stds_safe
    df['tone_anomaly'] = df['tone_zscore'].abs() > tone_threshold
    
    # 2) escalation-based anomalies 
    escalation_features = [
        'num_vote_fraud',
        'num_election_dispute',
        'num_political_scandal',
        'num_intimidation',
        'num_international_condemn'
    ]
    
    escalation_features = [c for c in escalation_features if c in df.columns]
    
    # Initialize escalation_score
    df['escalation_score'] = 0.0
    
    if escalation_features:
        escalation_z_cols = []
        for feat in escalation_features:
            mean = df[feat].mean()
            std  = df[feat].std()
            if std == 0: # no variation -> no anomalies from this feature
                z_col = f"{feat}_z"
                df[z_col] = 0.0
            else:
                z_col = f"{feat}_z"
                df[z_col] = (df[feat] - mean) / std
            escalation_z_cols.append(z_col)
        # escalation score = max z across all escalation features
        df['escalation_score'] = df[escalation_z_cols].max(axis=1)
    
    df['escalation_anomaly'] = df['escalation_score'] > escalation_threshold
    
    #3) Volume-based anomalies (global z-score on num_articles)
    if 'num_articles' in df.columns:
        vol_mean = df['num_articles'].mean()
        vol_std  = df['num_articles'].std()
        vol_std_safe = vol_std if vol_std != 0 else 1.0
        
        df['volume_zscore'] = (df['num_articles'] - vol_mean) / vol_std_safe
        df['volume_anomaly'] = df['volume_zscore'].abs() > volume_threshold
    else:
        df['volume_zscore'] = 0.0
        df['volume_anomaly'] = False
    
    # Combine anomaly signals
    df['is_anomaly'] = df[['tone_anomaly', 'escalation_anomaly', 'volume_anomaly']].any(axis=1)
    
    def classify_anomaly(row):
        tags = []
        if row['tone_anomaly']:
            tags.append('Tone')
        if row['escalation_anomaly']:
            tags.append('escalation')
        if row['volume_anomaly']:
            tags.append('Volume')
        if not tags:
            return 'None'
        return '+'.join(tags)
    
    df['anomaly_type'] = df.apply(classify_anomaly, axis=1)
    
    anomalies = df[df['is_anomaly']].sort_values(['anomaly_type', 'date'])
    

    print(f"\n🚨 ANOMALOUS DAYS DETECTED: {len(anomalies)}")
    
    if len(anomalies) > 0:
        print("\nAnomaly breakdown by type:")
        print("="*60)
        print(anomalies['anomaly_type'].value_counts())
        
        print("\nMost extreme TONE anomalies:")
        print("="*60)
        tone_anoms = anomalies[anomalies['tone_anomaly']].sort_values('tone_zscore')
        for _, row in tone_anoms.head(5).iterrows():
            print(f"{row['date'].date()} | {row['cluster_name']} | Tone={row['avg_tone']:.2f} "
                  f"(z={row['tone_zscore']:.2f}) | Articles={int(row['num_articles'])}")
            print(f"   Type={row['anomaly_type']}")
            print("-"*40)
        
        print("\nMost extreme escalation anomalies:")
        print("="*60)
        escalation_anoms = anomalies[anomalies['escalation_anomaly']].sort_values('escalation_score', ascending=False)
        for _, row in escalation_anoms.head(5).iterrows():
            print(f"{row['date'].date()} | {row['cluster_name']} | escalationScore={row['escalation_score']:.2f}")
            for feat in escalation_features:
                print(f"   {feat}: {int(row.get(feat, 0))}")
            print(f"   Type={row['anomaly_type']}")
            print("-"*40)
        
        print("\nMost extreme VOLUME anomalies:")
        print("="*60)
        vol_anoms = anomalies[anomalies['volume_anomaly']].sort_values('volume_zscore', ascending=False)
        for _, row in vol_anoms.head(5).iterrows():
            print(f"{row['date'].date()} | {row['cluster_name']} | Articles={int(row['num_articles'])} "
                  f"(z={row['volume_zscore']:.2f})")
            print(f"   Type={row['anomaly_type']}")
            print("-"*40)
    
    return df, anomalies

def visualize_clustering(df_clustered, clustering_features, kmeans_model, scaler):
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    
    for cluster_id in sorted(df_clustered['cluster'].unique()):
        cluster_data = df_clustered[df_clustered['cluster'] == cluster_id]
        axes[0].scatter(cluster_data['date'], cluster_data['num_articles'], 
                       label=cluster_data['cluster_name'].iloc[0], 
                       alpha=0.7, s=50)
    axes[0].set_ylabel('Number of Articles')
    axes[0].set_title('Media Coverage Timeline by Cluster')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    for cluster_id in sorted(df_clustered['cluster'].unique()):
        cluster_data = df_clustered[df_clustered['cluster'] == cluster_id]
        axes[1].scatter(cluster_data['date'], cluster_data['avg_tone'], 
                       label=cluster_data['cluster_name'].iloc[0], 
                       alpha=0.7, s=50)
    axes[1].set_ylabel('Average Tone')
    axes[1].set_xlabel('Date')
    axes[1].set_title('Media Tone Timeline by Cluster')
    axes[1].axhline(y=0, color='black', linestyle='--', alpha=0.3)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Cluster characteristics heatmap
    cluster_profiles = df_clustered.groupby('cluster_name')[clustering_features].mean()

    cluster_profiles_std = (cluster_profiles - df_clustered[clustering_features].mean()) / df_clustered[clustering_features].std()

    plt.figure(figsize=(10, 6))
    sns.heatmap(cluster_profiles_std.T, annot=True, fmt='.2f', cmap='RdYlGn_r', center=0, vmin=-3, vmax=3)
    plt.title('Standardized Media Regime Profiles')
    plt.xlabel('Cluster')
    plt.ylabel('Feature')
    plt.tight_layout()
    plt.show()
    #2D scatter: Tone vs Volume
    plt.figure(figsize=(10, 6))
    for cluster_id in sorted(df_clustered['cluster'].unique()):
        cluster_data = df_clustered[df_clustered['cluster'] == cluster_id]
        plt.scatter(cluster_data['num_articles'], cluster_data['avg_tone'],
                   label=cluster_data['cluster_name'].iloc[0], 
                   alpha=0.6, s=80)
    plt.xlabel('Number of Articles')
    plt.ylabel('Average Tone')
    plt.title('Media Regimes: Volume vs Tone')
    plt.axhline(y=0, color='black', linestyle='--', alpha=0.3)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    # PCA + Segmentation regions
    X = df_clustered[clustering_features].fillna(0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    df_clustered["PC1"] = X_pca[:, 0]
    df_clustered["PC2"] = X_pca[:, 1]

    # Mesh grid
    x_min, x_max = X_pca[:, 0].min() - 1, X_pca[:, 0].max() + 1
    y_min, y_max = X_pca[:, 1].min() - 1, X_pca[:, 1].max() + 1

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 500),
        np.linspace(y_min, y_max, 500)
    )

    # Inverse PCA -> original standardized feature space
    grid_pca = np.c_[xx.ravel(), yy.ravel()]
    grid_original_scaled = pca.inverse_transform(grid_pca)  # already in scaled space

    # Predict using the KMeans model
    Z = kmeans_model.predict(grid_original_scaled).reshape(xx.shape)

    plt.figure(figsize=(10, 6))
    plt.contourf(xx, yy, Z, alpha=0.25, cmap="Set2")

    for name, g in df_clustered.groupby("cluster_name"):
        plt.scatter(g["PC1"], g["PC2"], s=40, alpha=0.8, label=name)

    # Plot centroids
    centroids_scaled = kmeans_model.cluster_centers_          # in scaled feature space
    centroids_pca = pca.transform(centroids_scaled)           # project into PCA space

    plt.scatter(centroids_pca[:, 0], centroids_pca[:, 1],
                marker="X", s=300, c="black", label="Centroids")

    plt.title("Clustering-Based Segmentation of Media Regimes (PCA Space)")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.legend()
    plt.tight_layout()
    plt.show()





# RUN MODULE 2 ANALYSIS
print("="*70)
print("MODULE 2: NARRATIVE MONITORING (CLUSTERING + REGRESSION)")
print("="*70)

# Clustering
print("\n--- STEP 1: Discovering Media Regimes (Clustering) ---")
df_clustered, kmeans_model, scaler, cluster_stats, cluster_metrics, features = \
    run_clustering_analysis(daily, n_clusters=None)   # <-- let it auto-pick k

print("\nCluster Quality Metrics:")
print(f"  Silhouette Score: {cluster_metrics['silhouette_score']:.3f} (higher is better)")
print(f"  Davies-Bouldin Score: {cluster_metrics['davies_bouldin_score']:.3f} (lower is better)")

print("\nCluster Statistics:")
print(cluster_stats)

# Within-cluster regression
print("\n--- STEP 2: Explaining Tone Drivers (Within-Cluster Regression) ---")
models, coef_tables, reg_metrics = run_within_cluster_regression(df_clustered)

# Anomaly detection
print("\n--- STEP 3: Detecting Abnormal Tone Spikes ---")
df_final, anomalies = detect_anomalous_days(
    df_clustered,
    tone_threshold=2.0,
    escalation_threshold=2.0,
    volume_threshold=2.5
)

print("\n--- STEP 4: Visualizing Results ---")
visualize_clustering(df_clustered, features, kmeans_model, scaler)

print("\n" + "="*70)
print("SUMMARY FOR PRESENTATION")
print("="*70)
print(f"\n📊 Identified {cluster_metrics['n_clusters']} distinct media regimes:")
for cluster_id, name in cluster_metrics['cluster_names'].items():
    n_days = len(df_final[df_final['cluster'] == cluster_id])
    print(f"   - {name}: {n_days} days")
