"""
Reusable PyTorch sequence models and sklearn-compatible wrapper for L2/L3 inference.

Defined in a standalone importable module (never __main__) so joblib.load()
inside Streamlit resolves SequenceClassifier and SequenceModelWrapper cleanly.
"""

from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


class SequenceClassifier(nn.Module):
    """Single-layer GRU/LSTM/BiGRU/BiLSTM classifier over per-frame feature sequences."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        rnn_type: str = "GRU",
        bidirectional: bool = False,
    ):
        super().__init__()
        cls = nn.GRU if rnn_type == "GRU" else nn.LSTM
        self.rnn = cls(
            in_dim,
            hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=bidirectional,
        )
        out_dim = hidden_dim * (2 if bidirectional else 1)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(out_dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        return self.head(out).squeeze(-1)


class SequenceModelWrapper:
    """
    Sklearn-style wrapper around SequenceClassifier with imputer, scaler, and
    CPU-portable state_dict for seamless joblib serialization and Streamlit inference.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        rnn_type: str = "GRU",
        bidirectional: bool = False,
        epochs: int = 45,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        seed: int = 42,
    ):
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.rnn_type = rnn_type
        self.bidirectional = bidirectional
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.seed = seed

        self.imputer: Optional[SimpleImputer] = None
        self.scaler: Optional[StandardScaler] = None
        self.state_dict: Optional[Dict[str, torch.Tensor]] = None

    def _set_seeds(self) -> None:
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    def fit_sequences(
        self,
        X: np.ndarray,
        y: np.ndarray,
        session_ids: np.ndarray,
    ) -> "SequenceModelWrapper":
        """Fit imputer, scaler, and SequenceClassifier per session sequence."""
        self._set_seeds()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32)
        sids = np.asarray(session_ids)

        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(self.imputer.fit_transform(X_arr))

        tr_seqs = []
        for sid in pd.unique(sids):
            mask = sids == sid
            x_seq = torch.tensor(X_scaled[mask], dtype=torch.float32, device=device).unsqueeze(0)
            y_seq = torch.tensor(y_arr[mask], dtype=torch.float32, device=device).unsqueeze(0)
            tr_seqs.append((x_seq, y_seq))

        pos_cnt = max(1, int(y_arr.sum()))
        neg_cnt = max(1, int(len(y_arr) - pos_cnt))
        pos_weight = torch.tensor([neg_cnt / pos_cnt], dtype=torch.float32, device=device)

        model = SequenceClassifier(
            self.in_dim,
            hidden_dim=self.hidden_dim,
            rnn_type=self.rnn_type,
            bidirectional=self.bidirectional,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        model.train()
        for _ in range(self.epochs):
            for x_seq, y_seq in tr_seqs:
                opt.zero_grad()
                logits = model(x_seq)
                loss = loss_fn(logits, y_seq)
                loss.backward()
                opt.step()

        self.state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        return self

    def predict_proba(
        self,
        X: np.ndarray,
        session_ids: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Predict class probabilities [P(0), P(1)] on CPU for single or multi-session inputs."""
        if X is None or len(X) == 0:
            return np.zeros((0, 2), dtype=np.float32)
        if self.imputer is None or self.scaler is None or self.state_dict is None:
            raise RuntimeError("SequenceModelWrapper must be fitted before calling predict_proba.")

        X_scaled = self.scaler.transform(self.imputer.transform(np.asarray(X, dtype=np.float32)))

        model = SequenceClassifier(
            self.in_dim,
            hidden_dim=self.hidden_dim,
            rnn_type=self.rnn_type,
            bidirectional=self.bidirectional,
        )
        model.load_state_dict(self.state_dict)
        model.eval()

        with torch.no_grad():
            if session_ids is None:
                x_seq = torch.tensor(X_scaled, dtype=torch.float32).unsqueeze(0)
                probs = torch.sigmoid(model(x_seq)).reshape(-1).cpu().numpy()
            else:
                sids = np.asarray(session_ids)
                probs = np.zeros(len(X_scaled), dtype=np.float32)
                for sid in pd.unique(sids):
                    mask = sids == sid
                    x_seq = torch.tensor(X_scaled[mask], dtype=torch.float32).unsqueeze(0)
                    probs[mask] = torch.sigmoid(model(x_seq)).reshape(-1).cpu().numpy()

        return np.column_stack([1.0 - probs, probs]).astype(np.float32)
