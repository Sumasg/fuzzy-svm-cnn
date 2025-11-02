"""
Fuzzy CNN with Temporal Logic - Algorithm 2
Implements CNN with temporal feature learning for intrusion detection
"""

import numpy as np
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, models
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
except ImportError:
    print("TensorFlow not installed. Please install with: pip install tensorflow")
    tf = None
    keras = None
    layers = None
    models = None
    EarlyStopping = None
    ReduceLROnPlateau = None
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

from config import Config
from utils import Logger, Timer


class FuzzyCNN:
    """
    Algorithm 2: Fuzzy Temporal Logic incorporated CNN (FS-CNN)
    
    Phase 2 of the dual-layered intrusion detection system
    
    Process:
        1. Generate temporal feature sequences
        2. Apply convolutional operations
        3. Feature mapping and pooling
        4. ReLU activation + SoftMax classification
        5. Classify into attack families
    """
    
    def __init__(self, n_features: int, n_classes: int, 
                 config: Config = None, logger: Logger = None):
        """
        Initialize Fuzzy CNN
        
        Args:
            n_features: Number of input features (should be 32 for CICIDS)
            n_classes: Number of output classes
            config: Configuration object
            logger: Logger for tracking
        """
        if config is None:
            config = Config()
        
        self.config = config
        self.logger = logger
        self.n_features = n_features
        self.n_classes = n_classes
        
        # CNN parameters
        self.sequence_length = config.cnn.SEQUENCE_LENGTH
        self.sequence_stride = config.cnn.SEQUENCE_STRIDE
        self.conv_filters = config.cnn.CONV_FILTERS
        self.conv_kernel_size = config.cnn.CONV_KERNEL_SIZE
        self.pool_size = config.cnn.POOL_SIZE
        self.dropout_conv = config.cnn.DROPOUT_CONV
        self.dropout_dense = config.cnn.DROPOUT_DENSE
        self.dense_units = config.cnn.DENSE_UNITS
        
        # Training parameters
        self.epochs = config.cnn.EPOCHS
        self.batch_size = config.cnn.BATCH_SIZE
        self.learning_rate = config.cnn.LEARNING_RATE
        
        # Model
        self.model = None
        self.history = None
        self.is_fitted = False
        
        self._log("Fuzzy CNN initialized", level='INFO')
        self._log(f"Parameters: n_features={n_features}, n_classes={n_classes}, "
                 f"sequence_length={self.sequence_length}")
    
    def _log(self, message: str, level: str = 'INFO'):
        """Log message if logger is available"""
        if self.logger:
            self.logger.log(message, level=level)
        else:
            print(f"[{level}] {message}")
    
    # ========================================================================
    # STEP 1: TEMPORAL SEQUENCE GENERATION
    # ========================================================================
    
    def create_temporal_sequences(self, X: np.ndarray, 
                                  y: np.ndarray = None) -> tuple:
        """
        Generate temporal feature sequences using sliding window
        
        Converts flat feature vectors into sequences for temporal modeling
        
        Args:
            X: Feature matrix (n_samples, n_features)
            y: Labels (optional)
        
        Returns:
            X_sequences: Temporal sequences (n_sequences, sequence_length, n_features)
            y_sequences: Labels for sequences (if y provided)
        """
        self._log("\nStep 1: Creating temporal feature sequences...")
        
        n_samples = X.shape[0]
        sequences = []
        labels = [] if y is not None else None
        
        # Sliding window approach
        for i in range(0, n_samples - self.sequence_length + 1, self.sequence_stride):
            end_idx = i + self.sequence_length
            
            if end_idx <= n_samples:
                # Extract sequence
                seq = X[i:end_idx]
                sequences.append(seq)
                
                # For labels, use the most common label in the sequence
                if y is not None:
                    label_window = y[i:end_idx]
                    # Use majority voting
                    unique, counts = np.unique(label_window, return_counts=True)
                    majority_label = unique[np.argmax(counts)]
                    labels.append(majority_label)
        
        X_sequences = np.array(sequences)
        
        self._log(f"  Original samples: {n_samples:,}")
        self._log(f"  Sequences created: {len(sequences):,}")
        self._log(f"  Sequence shape: {X_sequences.shape}")
        
        if y is not None:
            y_sequences = np.array(labels)
            return X_sequences, y_sequences
        
        return X_sequences
    
    # ========================================================================
    # STEP 2: BUILD CNN ARCHITECTURE
    # ========================================================================
    
    def build_model(self) -> models.Model:
        """
        Build CNN architecture with temporal logic
        
        Architecture:
            - Multiple Conv1D layers for feature extraction
            - MaxPooling for dimensionality reduction
            - Dropout for regularization
            - Dense layers for classification
            - Softmax output
        
        Returns:
            Compiled Keras model
        """
        self._log("\nStep 2: Building CNN architecture...")
        
        model = models.Sequential(name='Fuzzy_CNN')
        
        # Input layer
        model.add(layers.Input(shape=(self.sequence_length, self.n_features),
                              name='input_sequences'))
        
        # Convolutional blocks
        for i, filters in enumerate(self.conv_filters):
            # Conv1D layer
            model.add(layers.Conv1D(
                filters=filters,
                kernel_size=self.conv_kernel_size,
                activation='relu',
                padding='same',
                name=f'conv1d_{i+1}'
            ))
            
            # Pooling (only if sequence length allows)
            if self.sequence_length // (self.pool_size ** (i+1)) >= 1:
                model.add(layers.MaxPooling1D(
                    pool_size=self.pool_size,
                    name=f'maxpool_{i+1}'
                ))
            
            # Dropout
            model.add(layers.Dropout(self.dropout_conv, name=f'dropout_conv_{i+1}'))
        
        # Global pooling
        model.add(layers.GlobalAveragePooling1D(name='global_avg_pool'))
        
        # Dense layers
        for i, units in enumerate(self.dense_units):
            model.add(layers.Dense(
                units=units,
                activation='relu',
                name=f'dense_{i+1}'
            ))
            model.add(layers.Dropout(self.dropout_dense, name=f'dropout_dense_{i+1}'))
        
        # Output layer with Softmax
        model.add(layers.Dense(
            units=self.n_classes,
            activation='softmax',
            name='output'
        ))
        
        # Compile model
        optimizer = keras.optimizers.Adam(learning_rate=self.learning_rate)
        
        model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self._log(f"  Model architecture created")
        self._log(f"  Conv layers: {len(self.conv_filters)}")
        self._log(f"  Dense layers: {len(self.dense_units)}")
        self._log(f"  Total parameters: {model.count_params():,}")
        
        return model
    
    # ========================================================================
    # STEP 3: TRAINING
    # ========================================================================
    
    def fit(self, X: np.ndarray, y: np.ndarray,
           X_val: np.ndarray = None, y_val: np.ndarray = None) -> 'FuzzyCNN':
        """
        Train CNN model with temporal sequences
        
        Args:
            X: Training features (n_samples, n_features)
            y: Training labels (n_samples,)
            X_val: Validation features (optional)
            y_val: Validation labels (optional)
        
        Returns:
            self (fitted model)
        """
        with Timer("CNN Training", self.logger):
            
            self._log("\n" + "=" * 80)
            self._log("ALGORITHM 2: FUZZY CNN WITH TEMPORAL LOGIC", level='INFO')
            self._log("=" * 80)
            self._log(f"Input: {X.shape[0]:,} samples, {X.shape[1]} features")
            
            # Step 1: Create temporal sequences
            X_seq, y_seq = self.create_temporal_sequences(X, y)
            
            # Prepare validation data if provided
            validation_data = None
            if X_val is not None and y_val is not None:
                X_val_seq, y_val_seq = self.create_temporal_sequences(X_val, y_val)
                validation_data = (X_val_seq, y_val_seq)
                self._log(f"  Validation sequences: {X_val_seq.shape[0]:,}")
            
            # Step 2: Build model
            self.model = self.build_model()
            
            # Print model summary
            self._log("\nModel Summary:")
            model_summary = []
            self.model.summary(print_fn=lambda x: model_summary.append(x))
            for line in model_summary[:15]:  # Print first 15 lines
                self._log(f"  {line}")
            if len(model_summary) > 15:
                self._log(f"  ... ({len(model_summary)-15} more lines)")
            
            # Step 3: Setup callbacks
            self._log("\nStep 3: Setting up training callbacks...")
            
            callbacks = [
                EarlyStopping(
                    monitor='val_loss' if validation_data else 'loss',
                    patience=self.config.cnn.EARLY_STOPPING_PATIENCE,
                    restore_best_weights=True,
                    verbose=0
                ),
                ReduceLROnPlateau(
                    monitor='val_loss' if validation_data else 'loss',
                    factor=self.config.cnn.REDUCE_LR_FACTOR,
                    patience=self.config.cnn.REDUCE_LR_PATIENCE,
                    min_lr=self.config.cnn.MIN_LR,
                    verbose=0
                )
            ]
            
            self._log(f"  Early stopping patience: {self.config.cnn.EARLY_STOPPING_PATIENCE}")
            self._log(f"  Learning rate reduction enabled")
            
            # Step 4: Train
            self._log("\nStep 4: Training CNN...")
            self._log(f"  Epochs: {self.epochs}")
            self._log(f"  Batch size: {self.batch_size}")
            self._log(f"  Learning rate: {self.learning_rate}")
            
            self.history = self.model.fit(
                X_seq, y_seq,
                validation_data=validation_data,
                epochs=self.epochs,
                batch_size=self.batch_size,
                callbacks=callbacks,
                verbose=1
            )
            
            # Mark as fitted
            self.is_fitted = True
            
            # Training results
            final_epoch = len(self.history.history['loss'])
            final_train_acc = self.history.history['accuracy'][-1]
            
            self._log("\n" + "=" * 80)
            self._log(f"Training completed!", level='SUCCESS')
            self._log(f"  Epochs completed: {final_epoch}")
            self._log(f"  Final training accuracy: {final_train_acc:.4f}")
            
            if validation_data:
                final_val_acc = self.history.history['val_accuracy'][-1]
                self._log(f"  Final validation accuracy: {final_val_acc:.4f}")
            
            self._log("=" * 80)
        
        return self
    
    # ========================================================================
    # STEP 4: PREDICTION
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
        
        # Create sequences
        X_seq = self.create_temporal_sequences(X)
        
        # Predict
        predictions = self.model.predict(X_seq, verbose=0)
        
        # Return class labels (argmax)
        return np.argmax(predictions, axis=1)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities
        
        Args:
            X: Feature matrix (n_samples, n_features)
        
        Returns:
            Class probabilities (n_samples, n_classes)
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction!")
        
        # Create sequences
        X_seq = self.create_temporal_sequences(X)
        
        # Get probabilities
        return self.model.predict(X_seq, verbose=0)
    
    def get_training_history(self) -> dict:
        """
        Get training history
        
        Returns:
            Dictionary with training metrics
        """
        if self.history is None:
            raise ValueError("Model must be trained first!")
        
        return self.history.history
    
    def save_model(self, filepath: str):
        """Save trained model"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving!")
        
        self.model.save(filepath)
        self._log(f"Model saved to: {filepath}", level='SUCCESS')
    
    def load_model(self, filepath: str):
        """Load trained model"""
        self.model = keras.models.load_model(filepath)
        self.is_fitted = True
        self._log(f"Model loaded from: {filepath}", level='SUCCESS')


# ============================================================================
# TESTING
# ============================================================================

def test_fuzzy_cnn():
    """Test Fuzzy CNN with synthetic data"""
    
    print("\n" + "=" * 80)
    print("TESTING FUZZY CNN (ALGORITHM 2)")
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
    logger = Logger(experiment_name='test_fuzzy_cnn')
    
    cnn = FuzzyCNN(n_features=n_features, n_classes=n_classes,
                   config=config, logger=logger)
    
    # Train (reduced epochs for testing)
    config.cnn.EPOCHS = 10
    cnn.fit(X_train, y_train, X_test, y_test)
    
    # Test predictions
    print("\n" + "=" * 80)
    print("TESTING PREDICTIONS")
    print("=" * 80)
    
    y_pred = cnn.predict(X_test)
    y_proba = cnn.predict_proba(X_test)
    
    # Adjust test labels to match sequence predictions
    n_pred = len(y_pred)
    y_test_adjusted = y_test[:n_pred]
    
    test_acc = accuracy_score(y_test_adjusted, y_pred)
    print(f"\nTest Accuracy: {test_acc:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test_adjusted, y_pred,
                               target_names=[f"Class_{i}" for i in range(n_classes)],
                               zero_division=0))
    
    # Training history
    print("\n" + "=" * 80)
    print("TRAINING HISTORY")
    print("=" * 80)
    
    history = cnn.get_training_history()
    print(f"\nFinal metrics:")
    print(f"  Training accuracy: {history['accuracy'][-1]:.4f}")
    print(f"  Validation accuracy: {history['val_accuracy'][-1]:.4f}")
    print(f"  Training loss: {history['loss'][-1]:.4f}")
    print(f"  Validation loss: {history['val_loss'][-1]:.4f}")
    
    print("\n" + "=" * 80)
    print("TEST COMPLETED SUCCESSFULLY!")
    print("=" * 80)


if __name__ == '__main__':
    """Run tests"""
    test_fuzzy_cnn()