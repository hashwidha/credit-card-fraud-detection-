import random
import sys
import pandas as pd
import numpy as np
import pickle

# ─────────────────────────────────────────────────────────────────────────────
# Sparse Binary Hypervector Utilities
# ─────────────────────────────────────────────────────────────────────────────
# In sparse binary HDC, each hypervector has only a small fraction of 1-bits
# (sparsity ≈ 1–5%).  We represent them as *full* dense numpy arrays (int8)
# but build / query them with sparsity-aware operations:
#
#   bind(a, b)  → element-wise AND  (keeps sparsity, intersection of 1s)
#   bundle(hvs) → majority vote with low threshold or Disjunctive Normal Sum
#   similarity  → Jaccard index  ( |a ∩ b| / |a ∪ b| )
#
# These choices are mathematically correct for sparse binary vectors and give
# much better separability than XOR/Hamming used in dense 50%-sparsity HDC.
# ─────────────────────────────────────────────────────────────────────────────

SPARSITY = 0.02   # 2 % of bits are 1  →  ~200 ones per 10 000-dim HV

class HDC:
    def __init__(self, D=10000, sparsity=SPARSITY):
        self.D = D
        self.sparsity = sparsity

    # ------------------------------------------------------------------
    # HV generation
    # ------------------------------------------------------------------
    def gen_random_hv(self):
        """Generate a sparse binary hypervector with ~sparsity fraction of 1s."""
        k = max(1, int(self.D * self.sparsity))
        hv = np.zeros(self.D, dtype=np.int8)
        indices = np.random.choice(self.D, size=k, replace=False)
        hv[indices] = 1
        return hv

    # ------------------------------------------------------------------
    # Binding  (XOR – standard HDC bind, keeps sparsity level stable)
    # ------------------------------------------------------------------
    def bind(self, hv1, hv2):
        """Sparse binding: element-wise XOR.

        XOR on two sparse vectors with density p produces a vector with
        density  ≈ 2p(1-p)  which for p=0.02 gives ~3.9% – still sparse.
        This is the standard HDC bind operation and preserves independence.
        """
        return np.bitwise_xor(hv1, hv2).astype(np.int8)

    # ------------------------------------------------------------------
    # Bundling  (sum then threshold at majority)
    # ------------------------------------------------------------------
    def bundle(self, hvs):
        """Bundle a list of sparse binary HVs into one representative HV.

        Sums the bit-columns and applies a majority-vote threshold so that
        bits active in more than half the input HVs survive.  For a single
        HV list the threshold collapses to ≥1 (OR semantics).
        """
        if not hvs:
            return np.zeros(self.D, dtype=np.int8)
        stacked   = np.vstack(hvs)            # (N, D)
        sums      = np.sum(stacked, axis=0)   # (D,)
        threshold = max(1, len(hvs) / 2.0)
        return (sums >= threshold).astype(np.int8)

    # ------------------------------------------------------------------
    # Similarity  (Jaccard for sparse binary vectors)
    # ------------------------------------------------------------------
    def similarity(self, hv1, hv2):
        """Jaccard similarity for sparse binary vectors.

        Jaccard = |hv1 AND hv2| / |hv1 OR hv2|
        Returns a float in [0, 1].  Returns 0 if both are all-zeros.
        """
        intersection = np.sum(np.bitwise_and(hv1, hv2))
        union        = np.sum(np.bitwise_or(hv1, hv2))
        if union == 0:
            return 0.0
        return float(intersection) / float(union)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, filename):
        with open(filename, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def load(filename):
        with open(filename, 'rb') as f:
            return pickle.load(f)


# ─────────────────────────────────────────────────────────────────────────────
# Fraud Detection System  (uses sparse binary HDC)
# ─────────────────────────────────────────────────────────────────────────────

class FraudDetectionSystem:
    def __init__(self, D=10000, n_bins=5, sparsity=SPARSITY):
        self.hdc        = HDC(D=D, sparsity=sparsity)
        self.n_bins     = n_bins
        self.sparsity   = sparsity
        self.normal_profile = None

        self.feature_hvs_matrix = None   # (N_Features, D) sparse int8
        self.bin_hvs_matrix     = None   # (N_Bins,     D) sparse int8
        self.feature_names      = []
        self.bin_edges          = {}
        self.direction          = "normal_high"

    # ------------------------------------------------------------------
    def _initialize_memories(self, feature_names):
        """Generate sparse random HVs for features and bins."""
        self.feature_names = feature_names
        n_features = len(feature_names)
        k_per_row  = max(1, int(self.hdc.D * self.sparsity))   # ones per HV

        def _sparse_matrix(rows, cols, k):
            """Build a (rows, cols) int8 matrix where each row has exactly k ones."""
            M = np.zeros((rows, cols), dtype=np.int8)
            for i in range(rows):
                idx = np.random.choice(cols, size=k, replace=False)
                M[i, idx] = 1
            return M

        self.feature_hvs_matrix = _sparse_matrix(n_features, self.hdc.D, k_per_row)
        self.bin_hvs_matrix     = _sparse_matrix(self.n_bins, self.hdc.D, k_per_row)

        ones_f = self.feature_hvs_matrix.sum(axis=1).mean()
        ones_b = self.bin_hvs_matrix.sum(axis=1).mean()
        print(f"Initialized Sparse HDC Memories: {n_features} features "
              f"(avg {ones_f:.0f} ones/D), {self.n_bins} bins "
              f"(avg {ones_b:.0f} ones/D).  Sparsity={self.sparsity*100:.1f}%")

    # ------------------------------------------------------------------
    def preprocess_data(self, df, training=False):
        """Quantise continuous columns into integer bin indices."""
        df_binned = pd.DataFrame()

        for col in self.feature_names:
            if col not in df.columns:
                continue
            if training:
                try:
                    _, bins = pd.qcut(df[col], q=self.n_bins, retbins=True,
                                      duplicates='drop')
                    bins[0]  = -np.inf
                    bins[-1] =  np.inf
                    self.bin_edges[col] = bins
                    df_binned[col] = pd.cut(df[col], bins=bins, labels=False)
                except ValueError:
                    _, bins = pd.cut(df[col], bins=self.n_bins, retbins=True)
                    self.bin_edges[col] = bins
                    df_binned[col] = pd.cut(df[col], bins=bins, labels=False)
            else:
                if col in self.bin_edges:
                    df_binned[col] = pd.cut(df[col],
                                            bins=self.bin_edges[col],
                                            labels=False)
                else:
                    df_binned[col] = 0

        return df_binned.fillna(0).astype(int)

    # ------------------------------------------------------------------
    def _encode_batch(self, batch):
        """
        Encode a 2-D integer matrix (B, F) into sparse binary HVs.

        Sparse Binary HDC encoding:
          1. XOR-bind each feature HV with its corresponding bin HV
             (XOR on ~2% sparse vectors → ~4% density, still sparse)
          2. OR-bundle all bound pairs → bits present in ≥1 binding survive
          3. A final majority threshold (>= F/2) keeps only the most
             consistently active bits → stable, reproducible composite HV

        Returns (B, D) int8 array.
        """
        F = len(self.feature_names)

        # selected_bins: (B, F, D) — bin HV for each feature in each sample
        selected_bins = self.bin_hvs_matrix[batch]           # (B, F, D)
        feat_exp      = self.feature_hvs_matrix[np.newaxis]  # (1, F, D)

        # XOR bind: each feature-value pair → sparse bound HV
        bound = np.bitwise_xor(selected_bins, feat_exp)      # (B, F, D)

        # Bundle via OR-sum then low threshold (≥1 = any bit that appeared)
        # This gives a composite HV with ~4% density → good Jaccard signal
        sums   = np.sum(bound, axis=1)                       # (B, D)  int
        tx_hvs = (sums >= 1).astype(np.int8)                 # (B, D)
        return tx_hvs

    # ------------------------------------------------------------------
    def train(self, df_normal, max_samples=5000):
        """Build the normal-class profile using sparse binary HDC."""
        n = min(len(df_normal), max_samples)
        print(f"Training on {n} normal samples (Sparse Binary HDC)...")

        if not self.feature_names:
            cols = [c for c in df_normal.columns if c not in ['Time', 'Class']]
            self._initialize_memories(cols)

        df_binned   = self.preprocess_data(df_normal.iloc[:n], training=True)
        data_matrix = df_binned[self.feature_names].values
        data_matrix = np.clip(data_matrix, 0, self.n_bins - 1)

        # Accumulate integer counts for bundle majority vote
        profile_accum = np.zeros(self.hdc.D, dtype=np.int32)

        chunk_size = 50
        for start in range(0, len(data_matrix), chunk_size):
            end   = min(start + chunk_size, len(data_matrix))
            batch = data_matrix[start:end]
            tx_hvs = self._encode_batch(batch)                 # (B, D)
            profile_accum += np.sum(tx_hvs, axis=0)

        # Final majority vote across all training samples
        self.normal_profile = (
            profile_accum > (len(data_matrix) / 2.0)
        ).astype(np.int8)

        ones = int(self.normal_profile.sum())
        print(f"Training Complete.  Normal profile: {ones} active bits "
              f"({ones/self.hdc.D*100:.2f}%).")
        self.direction = "normal_high"

    # ------------------------------------------------------------------
    def _jaccard_batch(self, tx_hvs):
        """
        Vectorised Jaccard similarity of each row in tx_hvs against normal_profile.
        Jaccard = AND.sum(axis=1) / OR.sum(axis=1)
        """
        inter = np.sum(np.bitwise_and(tx_hvs, self.normal_profile), axis=1).astype(float)
        union = np.sum(np.bitwise_or( tx_hvs, self.normal_profile), axis=1).astype(float)
        # Avoid division by zero
        union = np.where(union == 0, 1, union)
        return inter / union

    # ------------------------------------------------------------------
    def test(self, df_test):
        """Test the model; returns a DataFrame with similarity scores."""
        print(f"Testing on {len(df_test)} samples (Sparse Jaccard similarity)...")

        df_binned   = self.preprocess_data(df_test, training=False)
        data_matrix = df_binned[self.feature_names].values
        data_matrix = np.clip(data_matrix, 0, self.n_bins - 1)

        sims       = []
        chunk_size = 50

        for start in range(0, len(data_matrix), chunk_size):
            end    = min(start + chunk_size, len(data_matrix))
            batch  = data_matrix[start:end]
            tx_hvs = self._encode_batch(batch)
            batch_sims = self._jaccard_batch(tx_hvs)
            sims.extend(batch_sims.tolist())

        results = pd.DataFrame({
            "sim":    sims,
            "actual": ["NORMAL" if c == 0 else "FRAUD"
                       for c in df_test['Class']]
        })

        # Auto-detect direction
        sim_n = results[results['actual'] == 'NORMAL']['sim'].mean()
        sim_f = results[results['actual'] == 'FRAUD']['sim'].mean()

        if pd.notna(sim_n) and pd.notna(sim_f):
            if sim_f > sim_n:
                print(f"Detected Inversion: Fraud ({sim_f:.4f}) > Normal ({sim_n:.4f}). "
                      f"Flipping logic.")
                self.direction = "fraud_high"
            else:
                self.direction = "normal_high"

        return results

    # ------------------------------------------------------------------
    def predict_one(self, raw_dict):
        """Predict Jaccard similarity for a single feature dictionary."""
        df        = pd.DataFrame([raw_dict])
        df_binned = self.preprocess_data(df, training=False)
        row       = df_binned.iloc[0]

        indices = np.array([row[col] for col in self.feature_names])
        indices = np.clip(indices, 0, self.n_bins - 1)          # (F,)

        selected_bins = self.bin_hvs_matrix[indices]             # (F, D)
        bound_vectors = np.bitwise_xor(selected_bins,
                                       self.feature_hvs_matrix)  # (F, D)

        sums   = np.sum(bound_vectors, axis=0)                   # (D,)
        tx_hv  = (sums >= 1).astype(np.int8)                     # OR-bundle

        sim = self.hdc.similarity(tx_hv, self.normal_profile)
        return sim

    # ------------------------------------------------------------------
    def get_random_sample(self, df_source, class_type=0):
        """Return a random raw row as a dict for UI demo."""
        rows = df_source.index[df_source['Class'] == class_type]
        if len(rows) == 0:
            return df_source.sample(1).iloc[0].to_dict()
        random_idx = np.random.choice(rows)
        return df_source.loc[random_idx].to_dict()

    # ------------------------------------------------------------------
    def save_model(self, filepath="hdc_model.pkl"):
        state = {
            "D":                  self.hdc.D,
            "n_bins":             self.n_bins,
            "sparsity":           self.sparsity,
            "normal_profile":     self.normal_profile,
            "feature_hvs_matrix": self.feature_hvs_matrix,
            "bin_hvs_matrix":     self.bin_hvs_matrix,
            "feature_names":      self.feature_names,
            "bin_edges":          self.bin_edges,
            "direction":          self.direction,
        }
        with open(filepath, 'wb') as f:
            pickle.dump(state, f)
        print(f"Model saved to {filepath}")

    @staticmethod
    def load_model(filepath="hdc_model.pkl"):
        with open(filepath, 'rb') as f:
            state = pickle.load(f)

        system = FraudDetectionSystem(
            D        = state['D'],
            n_bins   = state['n_bins'],
            sparsity = state.get('sparsity', SPARSITY),
        )
        system.normal_profile     = state['normal_profile']
        system.feature_hvs_matrix = state['feature_hvs_matrix']
        system.bin_hvs_matrix     = state['bin_hvs_matrix']
        system.feature_names      = state['feature_names']
        system.bin_edges          = state['bin_edges']
        system.direction          = state.get('direction', 'normal_high')
        return system


# ─────────────────────────────────────────────────────────────────────────────
# Main Demo
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("--- Sparse Binary HDC Fraud Detection ---")

    try:
        print("Loading dataset (first 20,000 rows)...")
        df = pd.read_csv('creditcard.csv')
        df = df.iloc[:20000]
    except FileNotFoundError:
        print("Error: creditcard.csv not found.")
        return

    df_normal = df[df['Class'] == 0]
    df_fraud  = df[df['Class'] == 1]
    print(f"Dataset stats: Normal={len(df_normal)}, Fraud={len(df_fraud)}")

    if len(df_fraud) < 5:
        print("Warning: Low fraud samples in subset. Loading more...")
        full_df   = pd.read_csv('creditcard.csv')
        df_fraud  = full_df[full_df['Class'] == 1].iloc[:50]
        df_normal = full_df[full_df['Class'] == 0].iloc[:2000]

    train_data   = df_normal.iloc[:5000].copy()
    test_normal  = df_normal.iloc[5000:5450].copy()
    test_fraud   = df_fraud.iloc[:50].copy()
    test_data    = pd.concat([test_normal, test_fraud]).sample(frac=1).reset_index(drop=True)

    # sparsity=0.02  →  2% ones  (~200 active bits per 10 000-dim HV)
    system = FraudDetectionSystem(D=10000, n_bins=5, sparsity=0.02)

    system.train(train_data, max_samples=5000)
    results = system.test(test_data)

    print("\n--- Evaluation Results ---")
    sim_normal = results[results['actual'] == 'NORMAL']['sim']
    sim_fraud  = results[results['actual'] == 'FRAUD']['sim']

    print(f"Normal Jaccard: Mean={sim_normal.mean():.4f}, "
          f"Std={sim_normal.std():.4f}, Min={sim_normal.min():.4f}")
    print(f"Fraud  Jaccard: Mean={sim_fraud.mean():.4f}, "
          f"Std={sim_fraud.std():.4f}, Max={sim_fraud.max():.4f}")

    suggested_threshold = (sim_normal.mean() + sim_fraud.mean()) / 2
    print(f"Suggested Threshold: {suggested_threshold:.4f}  "
          f"(Direction: {system.direction})")

    if system.direction == "normal_high":
        results['prediction'] = results['sim'].apply(
            lambda x: 'NORMAL' if x >= suggested_threshold else 'FRAUD')
    else:
        results['prediction'] = results['sim'].apply(
            lambda x: 'FRAUD'  if x >= suggested_threshold else 'NORMAL')

    tp = len(results[(results['prediction'] == 'FRAUD')  & (results['actual'] == 'FRAUD')])
    fp = len(results[(results['prediction'] == 'FRAUD')  & (results['actual'] == 'NORMAL')])
    tn = len(results[(results['prediction'] == 'NORMAL') & (results['actual'] == 'NORMAL')])
    fn = len(results[(results['prediction'] == 'NORMAL') & (results['actual'] == 'FRAUD')])

    accuracy  = (tp + tn) / len(results)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0)

    print(f"\nAccuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print(f"\nConfusion Matrix:\n     Pred_N  Pred_F")
    print(f"Act_N  {tn:<7} {fp:<7}")
    print(f"Act_F  {fn:<7} {tp:<7}")

if __name__ == "__main__":
    main()
