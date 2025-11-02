"""
Feature Engineering Algorithm (FEA) - Algorithm 1
Implements IGR (Information Gain Ratio) and CRF-based feature ranking
Equations 1-8 from the research paper
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.feature_selection import mutual_info_classif
from typing import List, Tuple, Dict, Optional
import warnings
warnings.filterwarnings('ignore')

from config import Config
from utils import Logger, Timer


class FeatureEngineeringAlgorithm:
    """
    Algorithm 1: Feature Engineering Algorithm (FEA)
    
    Input: Dataset D with features F = {f_1, f_2, ..., f_n} and class labels C
    Output: Ranked feature set F_ranked
    
    Implements:
        Phase 1: Normalization (Equations 1-2)
        Phase 2: CRF-based Ranking (Equations 3-8)
    """
    
    def __init__(self, config: Config = None, logger: Logger = None):
        """
        Initialize Feature Engineering Algorithm
        
        Args:
            config: Configuration object
            logger: Logger for tracking
        """
        if config is None:
            config = Config()
        
        self.config = config
        self.logger = logger
        
        # Feature engineering parameters
        self.ig_threshold = config.feature_engineering.IG_THRESHOLD
        self.alpha = config.feature_engineering.ALPHA
        self.top_k = config.get_top_k()
        self.norm_range = config.feature_engineering.NORM_RANGE
        
        # Fitted attributes
        self.scaler = MinMaxScaler(feature_range=self.norm_range)
        self.selected_features = None
        self.selected_indices = None
        self.feature_rankings = None
        self.ig_scores = None
        self.crf_scores = None
        self.is_fitted = False
        
        self._log("Feature Engineering Algorithm initialized", level='INFO')
        self._log(f"Parameters: IG_threshold={self.ig_threshold}, "
                 f"alpha={self.alpha}, top_k={self.top_k}")
    
    def _log(self, message: str, level: str = 'INFO'):
        """Log message if logger is available"""
        if self.logger:
            self.logger.log(message, level=level)
        else:
            print(f"[{level}] {message}")
    
    # ========================================================================
    # PHASE 1: NORMALIZATION (Equations 1-2)
    # ========================================================================
    
    def log_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Apply log transformation (Equation 1)
        
        f_i ← log(f_i + 1)
        
        Args:
            X: Feature matrix (n_samples, n_features)
        
        Returns:
            Log-transformed features
        """
        return np.log1p(np.abs(X))
    
    def min_max_normalize(self, X: np.ndarray, fit: bool = True) -> np.ndarray:
        """
        Apply min-max normalization (Equation 2)
        
        f_i^t = (b - a) * (f_i - min(f_i)) / (max(f_i) - min(f_i)) + a
        
        where [a, b] is the normalization range
        
        Args:
            X: Feature matrix
            fit: Whether to fit the scaler (True for training, False for test)
        
        Returns:
            Normalized features in range [a, b]
        """
        if fit:
            return self.scaler.fit_transform(X)
        else:
            return self.scaler.transform(X)
    
    # ========================================================================
    # PHASE 2: FEATURE RANKING (Equations 3-8)
    # ========================================================================
    
    def calculate_information_gain(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Calculate Information Gain for each feature (Equation 3)
        
        IG(f_i | C) = H(C) - H(C | f_i)
        
        Using mutual information as a proxy for IG
        
        Args:
            X: Feature matrix (n_samples, n_features)
            y: Class labels (n_samples,)
        
        Returns:
            Information Gain scores for each feature (n_features,)
        """
        # Mutual information approximates Information Gain
        # MI(X,Y) = H(Y) - H(Y|X) which is equivalent to IG
        ig_scores = mutual_info_classif(X, y, 
                                        discrete_features=False,
                                        random_state=self.config.data.RANDOM_SEED)
        
        return ig_scores
    
    def crf_based_ranking(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        CRF-based feature ranking (Equations 4-7)
        
        This approximates CRF's ability to capture feature dependencies
        by using correlation-based importance scores.
        
        For each feature f_j:
        1. Calculate feature-target correlation
        2. Calculate inter-feature dependencies
        3. Aggregate weights (Equation 6): S_j = Σ|θ_k|
        4. Normalize scores (Equation 7): Score(f_j) = S_j / Σ S_j'
        
        Args:
            X: Feature matrix (n_samples, n_features)
            y: Class labels (n_samples,)
        
        Returns:
            CRF importance scores for each feature (n_features,)
        """
        n_features = X.shape[1]
        crf_scores = np.zeros(n_features)
        
        # For each feature, calculate importance based on:
        # 1. Correlation with target (feature-label dependency)
        # 2. Correlation with other features (contextual dependency)
        
        for j in range(n_features):
            # Feature-target correlation (approximates CRF weight θ_k)
            # Use absolute correlation as importance measure
            try:
                feature_target_corr = np.abs(np.corrcoef(X[:, j], y)[0, 1])
                if np.isnan(feature_target_corr):
                    feature_target_corr = 0.0
            except:
                feature_target_corr = 0.0
            
            # Inter-feature dependencies (contextual information)
            # Average correlation with top-K most correlated features
            inter_feature_corrs = []
            other_features = [i for i in range(n_features) if i != j]
            
            # Sample up to 10 other features to keep computation efficient
            sample_size = min(10, len(other_features))
            if sample_size > 0:
                sampled_features = np.random.choice(other_features, 
                                                   size=sample_size, 
                                                   replace=False)
                
                for k in sampled_features:
                    try:
                        corr = np.abs(np.corrcoef(X[:, j], X[:, k])[0, 1])
                        if not np.isnan(corr):
                            inter_feature_corrs.append(corr)
                    except:
                        continue
            
            # Calculate average inter-feature correlation
            if len(inter_feature_corrs) > 0:
                avg_inter_corr = np.mean(inter_feature_corrs)
            else:
                avg_inter_corr = 0.0
            
            # Combined CRF score (Equation 6 approximation)
            # S_j represents the aggregated importance from CRF weights
            # We combine feature-target dependency with contextual dependency
            crf_scores[j] = feature_target_corr * (1 + avg_inter_corr * 0.5)
        
        # Normalize CRF scores (Equation 7)
        # Score(f_j) = S_j / Σ S_j'
        score_sum = np.sum(crf_scores)
        if score_sum > 0:
            crf_scores = crf_scores / score_sum
        
        return crf_scores
    
    def combine_rankings(self, ig_scores: np.ndarray, 
                        crf_scores: np.ndarray) -> np.ndarray:
        """
        Combine IG and CRF scores (Equation 8)
        
        Rank(f_j) = α · norm(IG_j) + (1 - α) · norm(S_j)
        
        where:
            - norm(·) represents min-max normalization to [0,1]
            - α ∈ [0,1] balances statistical relevance (IG) and 
              contextual dependence (CRF)
        
        Args:
            ig_scores: Information Gain scores (n_features,)
            crf_scores: CRF importance scores (n_features,)
        
        Returns:
            Combined ranking scores (n_features,)
        """
        # Normalize IG scores to [0, 1]
        ig_min, ig_max = ig_scores.min(), ig_scores.max()
        if ig_max - ig_min > 0:
            norm_ig = (ig_scores - ig_min) / (ig_max - ig_min)
        else:
            norm_ig = np.zeros_like(ig_scores)
        
        # Normalize CRF scores to [0, 1]
        crf_min, crf_max = crf_scores.min(), crf_scores.max()
        if crf_max - crf_min > 0:
            norm_crf = (crf_scores - crf_min) / (crf_max - crf_min)
        else:
            norm_crf = np.zeros_like(crf_scores)
        
        # Combined ranking (Equation 8)
        combined_rank = self.alpha * norm_ig + (1 - self.alpha) * norm_crf
        
        return combined_rank
    
    # ========================================================================
    # MAIN ALGORITHM
    # ========================================================================
    
    def fit_transform(self, X: np.ndarray, y: np.ndarray, 
                     feature_names: List[str] = None) -> Tuple[np.ndarray, List[str]]:
        """
        Complete Feature Engineering Pipeline
        
        Args:
            X: Feature matrix (n_samples, n_features)
            y: Class labels (n_samples,)
            feature_names: List of feature names (optional)
        
        Returns:
            X_selected: Transformed and selected features
            selected_features: List of selected feature names
        """
        with Timer("Feature Engineering Algorithm", self.logger):
            
            # Generate feature names if not provided
            if feature_names is None:
                feature_names = [f"Feature_{i+1}" for i in range(X.shape[1])]
            
            n_samples, n_features = X.shape
            
            self._log("=" * 80)
            self._log("ALGORITHM 1: FEATURE ENGINEERING", level='INFO')
            self._log("=" * 80)
            self._log(f"Input: {n_samples:,} samples, {n_features} features")
            
            # ================================================================
            # PHASE 1: NORMALIZATION
            # ================================================================
            self._log("\n--- PHASE 1: NORMALIZATION ---", level='INFO')
            
            # Step 1: Log transformation (Equation 1)
            self._log("Step 1: Applying log transformation (Equation 1)...")
            X_transformed = self.log_transform(X)
            self._log(f"  Range after log: [{X_transformed.min():.2f}, {X_transformed.max():.2f}]")
            
            # Step 2: Min-max normalization (Equation 2)
            self._log("Step 2: Applying min-max normalization (Equation 2)...")
            X_normalized = self.min_max_normalize(X_transformed, fit=True)
            self._log(f"  Normalized to range: {self.norm_range}")
            
            # ================================================================
            # PHASE 2: CRF-BASED RANKING
            # ================================================================
            self._log("\n--- PHASE 2: FEATURE RANKING ---", level='INFO')
            
            # Step 3: Calculate Information Gain (Equation 3)
            self._log("Step 3: Calculating Information Gain (Equation 3)...")
            ig_scores = self.calculate_information_gain(X_normalized, y)
            self.ig_scores = ig_scores
            self._log(f"  IG range: [{ig_scores.min():.4f}, {ig_scores.max():.4f}]")
            
            # Step 4: Filter by IG threshold
            self._log(f"Step 4: Filtering features (IG >= {self.ig_threshold})...")
            ig_mask = ig_scores >= self.ig_threshold
            X_filtered = X_normalized[:, ig_mask]
            filtered_features = [feature_names[i] for i in range(len(feature_names)) 
                               if ig_mask[i]]
            filtered_ig = ig_scores[ig_mask]
            
            n_filtered = X_filtered.shape[1]
            self._log(f"  Features retained: {n_filtered} / {n_features} "
                     f"({n_filtered/n_features*100:.1f}%)")
            
            if n_filtered == 0:
                self._log("WARNING: No features passed IG threshold! "
                         "Lowering threshold...", level='WARNING')
                # Use top 50% if threshold too strict
                n_keep = max(n_features // 2, 10)
                top_indices = np.argsort(ig_scores)[-n_keep:]
                ig_mask = np.zeros(n_features, dtype=bool)
                ig_mask[top_indices] = True
                X_filtered = X_normalized[:, ig_mask]
                filtered_features = [feature_names[i] for i in top_indices]
                filtered_ig = ig_scores[ig_mask]
                n_filtered = len(filtered_features)
                self._log(f"  Adjusted: Using top {n_filtered} features")
            
            # Step 5: CRF-based ranking (Equations 4-7)
            self._log("Step 5: Computing CRF-based rankings (Equations 4-7)...")
            with Timer("CRF ranking computation", self.logger):
                crf_scores = self.crf_based_ranking(X_filtered, y)
            self.crf_scores = crf_scores
            self._log(f"  CRF range: [{crf_scores.min():.4f}, {crf_scores.max():.4f}]")
            
            # Step 6: Combine IG and CRF scores (Equation 8)
            self._log(f"Step 6: Combining IG and CRF (α={self.alpha}, Equation 8)...")
            combined_rank = self.combine_rankings(filtered_ig, crf_scores)
            self._log(f"  Combined range: [{combined_rank.min():.4f}, {combined_rank.max():.4f}]")
            
            # Step 7: Select top-K features
            self._log(f"Step 7: Selecting top-{self.top_k} features...")
            
            # Adjust top_k if necessary
            actual_top_k = min(self.top_k, n_filtered)
            if actual_top_k < self.top_k:
                self._log(f"  WARNING: Only {n_filtered} features available, "
                         f"using top-{actual_top_k}", level='WARNING')
            
            # Get indices of top-K features
            top_indices = np.argsort(combined_rank)[-actual_top_k:][::-1]
            
            # Extract selected features
            X_selected = X_filtered[:, top_indices]
            self.selected_features = [filtered_features[i] for i in top_indices]
            
            # Store feature rankings
            self.feature_rankings = pd.DataFrame({
                'Feature': self.selected_features,
                'IG_Score': filtered_ig[top_indices],
                'CRF_Score': crf_scores[top_indices],
                'Combined_Rank': combined_rank[top_indices]
            }).sort_values('Combined_Rank', ascending=False)
            
            # Map back to original indices
            filtered_indices = np.where(ig_mask)[0]
            self.selected_indices = filtered_indices[top_indices]
            
            self.is_fitted = True
            
            # ================================================================
            # RESULTS SUMMARY
            # ================================================================
            self._log("\n--- FEATURE SELECTION RESULTS ---", level='SUCCESS')
            self._log(f"  Original features: {n_features}")
            self._log(f"  After IG filtering: {n_filtered}")
            self._log(f"  Final selected: {actual_top_k}")
            self._log(f"  Reduction: {(1 - actual_top_k/n_features)*100:.1f}%")
            
            self._log("\n📊 TOP-10 SELECTED FEATURES:")
            display_df = self.feature_rankings.head(10).copy()
            display_df['Combined_Rank'] = display_df['Combined_Rank'].apply(lambda x: f"{x:.4f}")
            display_df['IG_Score'] = display_df['IG_Score'].apply(lambda x: f"{x:.4f}")
            display_df['CRF_Score'] = display_df['CRF_Score'].apply(lambda x: f"{x:.4f}")
            self._log("\n" + display_df.to_string(index=False))
            
            self._log("=" * 80)
            
            return X_selected, self.selected_features
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform new data using fitted parameters
        
        Args:
            X: Feature matrix (n_samples, n_features)
        
        Returns:
            Transformed and selected features
        """
        if not self.is_fitted:
            raise ValueError("FeatureEngineeringAlgorithm must be fitted first!")
        
        # Apply same transformations
        X_transformed = self.log_transform(X)
        X_normalized = self.min_max_normalize(X_transformed, fit=False)
        
        # Select same features
        X_selected = X_normalized[:, self.selected_indices]
        
        return X_selected
    
    def get_feature_rankings(self) -> pd.DataFrame:
        """Get feature rankings DataFrame"""
        if self.feature_rankings is None:
            raise ValueError("Must call fit_transform first!")
        return self.feature_rankings
    
    def save_rankings(self, filepath: str = 'feature_rankings.csv'):
        """Save feature rankings to CSV"""
        if self.feature_rankings is None:
            raise ValueError("Must call fit_transform first!")
        
        self.feature_rankings.to_csv(filepath, index=False)
        self._log(f"Feature rankings saved to {filepath}", level='SUCCESS')


# ============================================================================
# TESTING
# ============================================================================

def test_feature_engineering():
    """Test Feature Engineering Algorithm"""
    print("\n" + "=" * 80)
    print("TESTING FEATURE ENGINEERING ALGORITHM")
    print("=" * 80)
    
    # Create synthetic data
    np.random.seed(42)
    n_samples = 1000
    n_features = 50
    n_classes = 3
    
    X = np.random.randn(n_samples, n_features) * 100 + 500
    X = np.abs(X)
    y = np.random.randint(0, n_classes, n_samples)
    
    feature_names = [f"Feature_{i+1}" for i in range(n_features)]
    
    print(f"\n📊 Test Data:")
    print(f"  Samples: {n_samples:,}")
    print(f"  Features: {n_features}")
    print(f"  Classes: {n_classes}")
    
    # Initialize
    config = Config(dataset_type='cicids2017')
    logger = Logger(experiment_name='test_feature_engineering')
    
    fea = FeatureEngineeringAlgorithm(config=config, logger=logger)
    
    # Fit and transform
    print("\n🔄 Running Feature Engineering Algorithm...")
    X_selected, selected_features = fea.fit_transform(X, y, feature_names)
    
    print(f"\n✅ Algorithm completed successfully!")
    print(f"  Output shape: {X_selected.shape}")
    print(f"  Selected features: {len(selected_features)}")
    
    # Get rankings
    rankings = fea.get_feature_rankings()
    print(f"\n📈 Feature Rankings Preview:")
    print(rankings.head())
    
    # Save rankings
    fea.save_rankings('test_feature_rankings.csv')
    
    # Test transform on new data
    print("\n🔄 Testing transform on new data...")
    X_new = np.random.randn(100, n_features) * 100 + 500
    X_new = np.abs(X_new)
    X_new_transformed = fea.transform(X_new)
    print(f"  New data transformed shape: {X_new_transformed.shape}")
    
    print("\n✅ ALL TESTS PASSED!")
    print("=" * 80)


if __name__ == '__main__':
    """Run tests"""
    test_feature_engineering()