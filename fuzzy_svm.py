"""
Fuzzy SVM with K-Means Clustering - Algorithm 1a
Implements fuzzy membership-based SVM for intrusion detection
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from scipy.spatial.distance import cdist
from typing import Tuple
import warnings
warnings.filterwarnings('ignore')

from config import Config
from utils import Logger, Timer


class FuzzySVM:
    """
    Algorithm 1a: Fuzzy SVM Integration Process
    
    Combines K-means clustering, fuzzy logic, and SVM for robust classification
    
    Process:
        1. Apply K-means clustering on reduced feature set
        2. Compute fuzzy membership for each sample (Equation 9)
        3. Train weighted SVM using fuzzy memberships (Equation 11)
        4. Use decision tree for interpretable rules
    """
    
    def __init__(self, config: Config = None, logger: Logger = None):
        """
        Initialize Fuzzy SVM
        
        Args:
            config: Configuration object
            logger: Logger for tracking
        """
        if config is None:
            config = Config()
        
        self.config = config
        self.logger = logger
        
        # Fuzzy SVM parameters
        self.n_clusters = config.fuzzy_svm.N_CLUSTERS
        self.svm_c = config.fuzzy_svm.SVM_C
        self.svm_kernel = config.fuzzy_svm.SVM_KERNEL
        self.svm_gamma = config.fuzzy_svm.SVM_GAMMA
        self.tree_max_depth = config.fuzzy_svm.DECISION_TREE_MAX_DEPTH
        
        # Model components
        self.kmeans = None
        self.svm = None
        self.decision_tree = None
        
        # Fitted attributes
        self.centroids = None
        self.cluster_dispersions = None
        self.fuzzy_memberships = None
        self.is_fitted = False
        
        self._log("Fuzzy SVM initialized", level='INFO')
        self._log(f"Parameters: n_clusters={self.n_clusters}, C={self.svm_c}, "
                 f"kernel={self.svm_kernel}")
    
    def _log(self, message: str, level: str = 'INFO'):
        """Log message if logger is available"""
        if self.logger:
            self.logger.log(message, level=level)
        else:
            print(f"[{level}] {message}")
    
    # ========================================================================
    # STEP 1: K-MEANS CLUSTERING
    # ========================================================================
    
    def apply_kmeans_clustering(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply K-means clustering using Euclidean distance
        
        Args:
            X: Feature matrix (n_samples, n_features)
        
        Returns:
            cluster_labels: Cluster assignment for each sample
            centroids: Cluster centroids
        """
        self._log(f"\nStep 1: Applying K-means clustering (K={self.n_clusters})...")
        
        # Initialize K-means
        self.kmeans = KMeans(
            n_clusters=self.n_clusters,
            init=self.config.fuzzy_svm.KMEANS_INIT,
            n_init=self.config.fuzzy_svm.KMEANS_N_INIT,
            max_iter=self.config.fuzzy_svm.KMEANS_MAX_ITER,
            random_state=self.config.data.RANDOM_SEED
        )
        
        # Fit K-means
        cluster_labels = self.kmeans.fit_predict(X)
        self.centroids = self.kmeans.cluster_centers_
        
        # Report cluster distribution
        unique_clusters, counts = np.unique(cluster_labels, return_counts=True)
        self._log("  Cluster distribution:")
        for cluster, count in zip(unique_clusters, counts):
            percentage = (count / len(X)) * 100
            self._log(f"    Cluster {cluster}: {count:,} samples ({percentage:.1f}%)")
        
        return cluster_labels, self.centroids
    
    # ========================================================================
    # STEP 2: FUZZY MEMBERSHIP CALCULATION (Equation 9)
    # ========================================================================
    
    def compute_cluster_dispersion(self, X: np.ndarray, 
                                   cluster_labels: np.ndarray) -> np.ndarray:
        """
        Compute cluster dispersion σ_j (Equation 10)
        
        σ_j = average distance from cluster center
        
        Args:
            X: Feature matrix
            cluster_labels: Cluster assignments
        
        Returns:
            sigmas: Dispersion for each cluster
        """
        sigmas = np.zeros(self.n_clusters)
        
        for k in range(self.n_clusters):
            # Get points in this cluster
            cluster_mask = cluster_labels == k
            cluster_points = X[cluster_mask]
            
            if len(cluster_points) > 0:
                # Calculate average distance from centroid
                distances = np.linalg.norm(cluster_points - self.centroids[k], axis=1)
                sigmas[k] = np.mean(distances)
                
                # Avoid zero dispersion
                if sigmas[k] < 1e-6:
                    sigmas[k] = 1.0
            else:
                sigmas[k] = 1.0
        
        self.cluster_dispersions = sigmas
        return sigmas
    
    def compute_fuzzy_membership(self, X: np.ndarray, 
                                 cluster_labels: np.ndarray) -> np.ndarray:
        """
        Compute fuzzy membership using Gaussian kernel (Equation 9)
        
        u_i = exp(-d_i / σ)
        
        where:
            d_i = distance to cluster centroid
            σ = cluster dispersion
        
        Args:
            X: Feature matrix (n_samples, n_features)
            cluster_labels: Cluster assignments
        
        Returns:
            memberships: Fuzzy membership matrix (n_samples, n_clusters)
        """
        self._log("\nStep 2: Computing fuzzy memberships (Equation 9)...")
        
        # Compute cluster dispersions
        sigmas = self.compute_cluster_dispersion(X, cluster_labels)
        
        self._log("  Cluster dispersions:")
        for k, sigma in enumerate(sigmas):
            self._log(f"    Cluster {k}: σ = {sigma:.4f}")
        
        # Calculate distances to all centroids
        distances = cdist(X, self.centroids, metric='euclidean')
        
        # Compute fuzzy memberships using Gaussian kernel (Equation 9)
        memberships = np.zeros((X.shape[0], self.n_clusters))
        
        for k in range(self.n_clusters):
            # u_ik = exp(-d_ik / σ_k)
            memberships[:, k] = np.exp(-distances[:, k] / (sigmas[k] + 1e-10))
        
        # Normalize memberships so they sum to 1 for each sample
        row_sums = memberships.sum(axis=1, keepdims=True)
        memberships = memberships / (row_sums + 1e-10)
        
        self.fuzzy_memberships = memberships
        
        # Report membership statistics
        max_memberships = np.max(memberships, axis=1)
        self._log(f"  Membership statistics:")
        self._log(f"    Mean max membership: {max_memberships.mean():.4f}")
        self._log(f"    Min max membership: {max_memberships.min():.4f}")
        self._log(f"    Max max membership: {max_memberships.max():.4f}")
        
        return memberships
    
    # ========================================================================
    # STEP 3: WEIGHTED SVM TRAINING (Equation 11)
    # ========================================================================
    
    def train_weighted_svm(self, X: np.ndarray, y: np.ndarray,
                          sample_weights: np.ndarray) -> SVC:
        """
        Train SVM with fuzzy membership weights (Equation 11)
        
        Weighted SVM objective:
            min (1/2)||w||² + C Σ u_i ξ_i
        
        where u_i is the fuzzy membership (confidence in sample)
        
        Args:
            X: Feature matrix
            y: Labels
            sample_weights: Fuzzy membership weights
        
        Returns:
            Trained SVM model
        """
        self._log("\nStep 3: Training weighted SVM (Equation 11)...")
        self._log(f"  Parameters: C={self.svm_c}, kernel={self.svm_kernel}, "
                 f"gamma={self.svm_gamma}")
        
        # Initialize SVM
        self.svm = SVC(
            C=self.svm_c,
            kernel=self.svm_kernel,
            gamma=self.svm_gamma,
            probability=True,
            random_state=self.config.data.RANDOM_SEED
        )
        
        # Train with sample weights
        self.svm.fit(X, y, sample_weight=sample_weights)
        
        # Report support vectors
        n_support = self.svm.n_support_
        total_support = np.sum(n_support)
        self._log(f"  Support vectors: {total_support} / {len(X)} "
                 f"({total_support/len(X)*100:.1f}%)")
        
        return self.svm
    
    # ========================================================================
    # STEP 4: DECISION TREE FOR INTERPRETABILITY
    # ========================================================================
    
    def train_decision_tree(self, X: np.ndarray, y: np.ndarray,
                           svm_scores: np.ndarray) -> DecisionTreeClassifier:
        """
        Train decision tree for interpretable rules
        
        Combines original features with SVM decision scores for transparency
        
        Args:
            X: Feature matrix
            y: Labels
            svm_scores: SVM decision function scores
        
        Returns:
            Trained decision tree
        """
        self._log("\nStep 4: Training decision tree for interpretability...")
        
        # Combine features with SVM scores
        if len(svm_scores.shape) == 1:
            svm_scores = svm_scores.reshape(-1, 1)
        
        X_combined = np.hstack([X, svm_scores])
        
        # Initialize decision tree
        self.decision_tree = DecisionTreeClassifier(
            max_depth=self.tree_max_depth,
            random_state=self.config.data.RANDOM_SEED
        )
        
        # Train
        self.decision_tree.fit(X_combined, y)
        
        # Report tree statistics
        n_leaves = self.decision_tree.get_n_leaves()
        depth = self.decision_tree.get_depth()
        self._log(f"  Tree depth: {depth}")
        self._log(f"  Number of leaves: {n_leaves}")
        
        return self.decision_tree
    
    # ========================================================================
    # MAIN TRAINING PIPELINE
    # ========================================================================
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'FuzzySVM':
        """
        Complete Fuzzy SVM training pipeline
        
        Args:
            X: Feature matrix (n_samples, n_features)
            y: Class labels (n_samples,)
        
        Returns:
            self (fitted model)
        """
        with Timer("Fuzzy SVM Training", self.logger):
            
            self._log("\n" + "=" * 80)
            self._log("ALGORITHM 1a: FUZZY SVM INTEGRATION", level='INFO')
            self._log("=" * 80)
            self._log(f"Input: {X.shape[0]:,} samples, {X.shape[1]} features")
            
            # Adjust n_clusters based on number of classes if needed
            n_classes = len(np.unique(y))
            if self.n_clusters < n_classes:
                self.n_clusters = n_classes * 2
                self._log(f"  Adjusted n_clusters to {self.n_clusters} "
                         f"(2x number of classes)")
            
            # Step 1: K-means clustering
            cluster_labels, centroids = self.apply_kmeans_clustering(X)
            
            # Step 2: Compute fuzzy memberships
            fuzzy_memberships = self.compute_fuzzy_membership(X, cluster_labels)
            
            # Use maximum membership as sample weight
            sample_weights = np.max(fuzzy_memberships, axis=1)
            
            # Step 3: Train weighted SVM
            self.train_weighted_svm(X, y, sample_weights)
            
            # Get SVM decision scores
            svm_scores = self.svm.decision_function(X)
            
            # Step 4: Train decision tree
            self.train_decision_tree(X, y, svm_scores)
            
            # Mark as fitted BEFORE calculating training accuracy
            self.is_fitted = True
            
            # Calculate training accuracy
            y_pred = self.predict(X)
            train_acc = accuracy_score(y, y_pred)
            
            self._log("\n" + "=" * 80)
            self._log(f"Training completed successfully!", level='SUCCESS')
            self._log(f"Training Accuracy: {train_acc:.4f}")
            self._log("=" * 80)
        
        return self
    
    # ========================================================================
    # PREDICTION
    # ========================================================================
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels
        
        Args:
            X: Feature matrix (n_samples, n_features)
        
        Returns:
            Predicted labels
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction!")
        
        # Get SVM decision scores
        svm_scores = self.svm.decision_function(X)
        if len(svm_scores.shape) == 1:
            svm_scores = svm_scores.reshape(-1, 1)
        
        # Combine with features
        X_combined = np.hstack([X, svm_scores])
        
        # Predict using decision tree
        return self.decision_tree.predict(X_combined)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities
        
        Args:
            X: Feature matrix
        
        Returns:
            Class probabilities
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction!")
        
        # Get SVM decision scores
        svm_scores = self.svm.decision_function(X)
        if len(svm_scores.shape) == 1:
            svm_scores = svm_scores.reshape(-1, 1)
        
        # Combine with features
        X_combined = np.hstack([X, svm_scores])
        
        # Get probabilities from decision tree
        return self.decision_tree.predict_proba(X_combined)
    
    def get_fuzzy_memberships(self, X: np.ndarray) -> np.ndarray:
        """
        Get fuzzy memberships for new samples
        
        Args:
            X: Feature matrix
        
        Returns:
            Fuzzy memberships
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted first!")
        
        # Predict cluster labels
        cluster_labels = self.kmeans.predict(X)
        
        # Calculate distances to centroids
        distances = cdist(X, self.centroids, metric='euclidean')
        
        # Compute memberships
        memberships = np.zeros((X.shape[0], self.n_clusters))
        for k in range(self.n_clusters):
            memberships[:, k] = np.exp(-distances[:, k] / 
                                      (self.cluster_dispersions[k] + 1e-10))
        
        # Normalize
        row_sums = memberships.sum(axis=1, keepdims=True)
        memberships = memberships / (row_sums + 1e-10)
        
        return memberships


# ============================================================================
# TESTING
# ============================================================================

def test_fuzzy_svm():
    """Test Fuzzy SVM with synthetic data"""
    
    print("\n" + "=" * 80)
    print("TESTING FUZZY SVM (ALGORITHM 1a)")
    print("=" * 80)
    
    # Generate synthetic data
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report
    
    np.random.seed(42)
    n_samples = 1000
    n_features = 32
    n_classes = 3
    
    X = np.random.randn(n_samples, n_features)
    y = np.random.randint(0, n_classes, n_samples)
    
    print(f"\nTest Data:")
    print(f"  Samples: {n_samples:,}")
    print(f"  Features: {n_features}")
    print(f"  Classes: {n_classes}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # Initialize and train
    config = Config()
    logger = Logger(experiment_name='test_fuzzy_svm')
    
    fsvm = FuzzySVM(config=config, logger=logger)
    fsvm.fit(X_train, y_train)
    
    # Test predictions
    print("\n" + "=" * 80)
    print("TESTING PREDICTIONS")
    print("=" * 80)
    
    y_pred = fsvm.predict(X_test)
    y_proba = fsvm.predict_proba(X_test)
    
    test_acc = accuracy_score(y_test, y_pred)
    print(f"\nTest Accuracy: {test_acc:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, 
                               target_names=[f"Class_{i}" for i in range(n_classes)]))
    
    # Test fuzzy memberships
    print("\n" + "=" * 80)
    print("FUZZY MEMBERSHIPS")
    print("=" * 80)
    
    memberships = fsvm.get_fuzzy_memberships(X_test[:5])
    print("\nFuzzy memberships for first 5 test samples:")
    print(memberships)
    
    print("\n" + "=" * 80)
    print("TEST COMPLETED SUCCESSFULLY!")
    print("=" * 80)


if __name__ == '__main__':
    """Run tests"""
    test_fuzzy_svm()