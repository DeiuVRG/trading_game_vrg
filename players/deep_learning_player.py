"""
Jucător bazat pe Deep Learning (LSTM).

Folosește rețele neurale LSTM cu attention pentru:
1. Predicția direcției prețului
2. Determinarea ponderilor indicatorilor (attention weights)

Suportă accelerare GPU când este disponibil.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime

from core.player_base import PlayerBase, TradingDecision
from config.settings import INITIAL_CAPITAL


class LSTMAttentionModel:
    """
    Model LSTM cu mecanism de attention.
    Implementare care funcționează atât cu PyTorch cât și fără.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2
    ):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout

        self.device = 'cpu'
        self.model = None
        self.attention_weights: Optional[np.ndarray] = None

        self._init_model()

    def _init_model(self):
        """Inițializează modelul."""
        try:
            import torch
            import torch.nn as nn

            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

            class LSTMWithAttention(nn.Module):
                def __init__(self, input_size, hidden_size, num_layers, dropout):
                    super().__init__()
                    self.lstm = nn.LSTM(
                        input_size=input_size,
                        hidden_size=hidden_size,
                        num_layers=num_layers,
                        batch_first=True,
                        dropout=dropout if num_layers > 1 else 0
                    )
                    self.attention = nn.Linear(hidden_size, 1)
                    self.fc = nn.Linear(hidden_size, 1)
                    self.sigmoid = nn.Sigmoid()

                def forward(self, x):
                    lstm_out, _ = self.lstm(x)
                    # Attention
                    attn_weights = torch.softmax(self.attention(lstm_out), dim=1)
                    context = torch.sum(attn_weights * lstm_out, dim=1)
                    output = self.fc(context)
                    return output, attn_weights

            self.model = LSTMWithAttention(
                self.input_size,
                self.hidden_size,
                self.num_layers,
                self.dropout
            ).to(self.device)

        except ImportError:
            # Fallback fără PyTorch
            self.model = None

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 100,
        learning_rate: float = 0.001,
        batch_size: int = 32
    ):
        """
        Antrenează modelul.

        Args:
            X: Features (samples, sequence_length, features)
            y: Labels (samples,)
            epochs: Număr de epoci
            learning_rate: Rata de învățare
            batch_size: Dimensiunea batch-ului
        """
        if self.model is None:
            return

        try:
            import torch
            import torch.nn as nn
            from torch.utils.data import TensorDataset, DataLoader

            # Convertește la tensori
            X_tensor = torch.FloatTensor(X).to(self.device)
            y_tensor = torch.FloatTensor(y).unsqueeze(1).to(self.device)

            dataset = TensorDataset(X_tensor, y_tensor)
            dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

            # Optimizer și loss
            optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
            criterion = nn.MSELoss()

            # Training loop
            self.model.train()
            for epoch in range(epochs):
                total_loss = 0
                for batch_X, batch_y in dataloader:
                    optimizer.zero_grad()
                    output, _ = self.model(batch_X)
                    loss = criterion(output, batch_y)
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()

            # Salvează attention weights
            self.model.eval()
            with torch.no_grad():
                _, attn = self.model(X_tensor)
                self.attention_weights = attn.cpu().numpy().mean(axis=(0, 1))

        except Exception as e:
            print(f"Training error: {e}")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Face predicții."""
        if self.model is None:
            return np.zeros(len(X))

        try:
            import torch

            self.model.eval()
            with torch.no_grad():
                X_tensor = torch.FloatTensor(X).to(self.device)
                output, _ = self.model(X_tensor)
                return output.cpu().numpy().flatten()

        except Exception:
            return np.zeros(len(X))

    def get_attention_weights(self) -> np.ndarray:
        """Returnează attention weights ca ponderi pentru indicatori."""
        if self.attention_weights is not None:
            return self.attention_weights
        return np.ones(self.input_size) / self.input_size


class DeepLearningPlayer(PlayerBase):
    """
    Jucător care folosește Deep Learning (LSTM cu Attention) pentru:
    1. Predicția direcției prețului
    2. Extragerea ponderilor indicatorilor din attention weights

    Suportă GPU când este disponibil (PyTorch CUDA).
    """

    def __init__(
        self,
        player_id: str,
        capital_initial: float = INITIAL_CAPITAL,
        hidden_size: int = 64,
        num_layers: int = 2,
        sequence_length: int = 20,
        epochs: int = 100,
        buy_threshold: float = 0.3,
        sell_threshold: float = -0.3
    ):
        super().__init__(player_id, capital_initial)

        # Parametri model
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.sequence_length = sequence_length
        self.epochs = epochs

        # Praguri
        self.buy_threshold = buy_threshold
        self.sell_threshold = sell_threshold

        # Model
        self.model: Optional[LSTMAttentionModel] = None

        # Device info
        self._device = self._detect_device()

        # Setează descrierea
        self.seteaza_metoda(
            f"LSTM cu Attention (hidden={hidden_size}, layers={num_layers}) "
            f"pe {self._device.upper()} pentru predicție time-series"
        )

    def _detect_device(self) -> str:
        """Detectează dispozitivul disponibil."""
        try:
            import torch
            return 'cuda' if torch.cuda.is_available() else 'cpu'
        except ImportError:
            return 'cpu (no PyTorch)'

    def selecteaza_indicatori(self) -> List[str]:
        """Selectează indicatorii pentru LSTM."""
        return [
            'SMA',
            'EMA',
            'RSI',
            'MACD',
            'ATR',
            'VOLUME_SMA'
        ]

    def calculeaza_ponderi_initiale(self, date_indicatori: Any) -> Dict[str, float]:
        """
        Calculează ponderile folosind attention weights din LSTM.

        Args:
            date_indicatori: DataFrame cu indicatorii

        Returns:
            Dict {indicator: pondere}
        """
        # Pregătește datele pentru LSTM
        X, y = self._prepare_lstm_data(date_indicatori)

        if X is None or len(X) < 100:
            return self._ponderi_egale()

        # Inițializează și antrenează modelul
        self.model = LSTMAttentionModel(
            input_size=X.shape[2],
            hidden_size=self.hidden_size,
            num_layers=self.num_layers
        )

        self.model.train(X, y, epochs=self.epochs)

        # Extrage attention weights
        attention = self.model.get_attention_weights()

        # Mapare la indicatori
        ponderi = self._map_attention_to_indicators(attention)

        return ponderi

    def _prepare_lstm_data(
        self,
        data: Any
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Pregătește datele în format LSTM (sequences).

        Returns:
            (X, y) unde X are shape (samples, sequence_length, features)
        """
        if not isinstance(data, pd.DataFrame):
            return None, None

        # Selectează coloane numerice
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        feature_cols = [c for c in numeric_cols
                       if c.lower() not in ['open', 'high', 'low', 'adj close']]

        if len(feature_cols) == 0 or 'close' not in data.columns:
            return None, None

        # Pregătește features
        features = data[feature_cols].values

        # Normalizare
        mean = np.nanmean(features, axis=0)
        std = np.nanstd(features, axis=0)
        std[std == 0] = 1
        features = (features - mean) / std
        features = np.nan_to_num(features, nan=0)

        # Target: return viitor
        returns = data['close'].pct_change().shift(-1).values

        # Creează sequences
        X, y = [], []
        for i in range(self.sequence_length, len(features) - 1):
            X.append(features[i - self.sequence_length:i])
            y.append(returns[i])

        X = np.array(X)
        y = np.array(y)

        # Elimină NaN
        valid_mask = ~np.isnan(y)
        X = X[valid_mask]
        y = y[valid_mask]

        return X, y

    def _map_attention_to_indicators(
        self,
        attention: np.ndarray
    ) -> Dict[str, float]:
        """Mapează attention weights la indicatori."""
        # Presupunem că attention are aceeași lungime ca numărul de features
        # și le mapăm proporțional la indicatori

        n_ind = len(self.indicatori)

        if len(attention) >= n_ind:
            # Împarte attention în bucăți pentru fiecare indicator
            chunk_size = len(attention) // n_ind
            weights = []
            for i in range(n_ind):
                start = i * chunk_size
                end = start + chunk_size if i < n_ind - 1 else len(attention)
                weights.append(np.mean(attention[start:end]))
        else:
            # Folosește direct attention
            weights = list(attention)
            while len(weights) < n_ind:
                weights.append(weights[-1] if weights else 1.0 / n_ind)

        # Normalizare
        weights = np.array(weights[:n_ind])
        weights = np.abs(weights)  # Asigură valori pozitive
        total = np.sum(weights)

        if total > 0:
            weights = weights / total
        else:
            weights = np.ones(n_ind) / n_ind

        return {self.indicatori[i]: float(weights[i]) for i in range(n_ind)}

    def _ponderi_egale(self) -> Dict[str, float]:
        """Returnează ponderi egale."""
        n = len(self.indicatori)
        return {ind: 1.0 / n for ind in self.indicatori}

    def decide_tranzactii_luna(
        self,
        luna: int,
        date_curente: Any,
        preturi_curente: Dict[str, float]
    ) -> List[TradingDecision]:
        """Decide tranzacțiile folosind predicția LSTM."""
        decizii = []
        watchlist = list(preturi_curente.keys())[:12]

        for symbol in watchlist:
            semnal = self._calculeaza_semnal(symbol, date_curente)

            if semnal > self.buy_threshold:
                pret = preturi_curente.get(symbol, 0)
                if pret > 0 and self.portfolio.cash > pret * 5:
                    cantitate = self._calc_cantitate(semnal, pret)
                    decizii.append(TradingDecision(
                        actiune='BUY',
                        symbol=symbol,
                        cantitate=cantitate,
                        scor_semnal=semnal,
                        motivatie=f"LSTM prediction: {semnal:.3f}"
                    ))

            elif semnal < self.sell_threshold:
                if symbol in self.portfolio.pozitii:
                    poz = self.portfolio.pozitii[symbol]
                    if poz.cantitate > 0:
                        cantitate = max(1, int(poz.cantitate * abs(semnal)))
                        decizii.append(TradingDecision(
                            actiune='SELL',
                            symbol=symbol,
                            cantitate=cantitate,
                            scor_semnal=semnal,
                            motivatie=f"LSTM prediction: {semnal:.3f}"
                        ))

        if not decizii:
            decizii = self._tranzactie_default(preturi_curente)

        return decizii[:6]

    def _calculeaza_semnal(self, symbol: str, date_curente: Any) -> float:
        """Calculează semnalul folosind modelul LSTM sau fallback."""
        if self.model is None:
            return self._semnal_pe_ponderi(symbol, date_curente)

        try:
            # Pregătește input pentru predicție
            X, _ = self._prepare_lstm_data(date_curente)
            if X is not None and len(X) > 0:
                pred = self.model.predict(X[-1:])
                return float(np.clip(pred[0] * 50, -1, 1))
        except Exception:
            pass

        return self._semnal_pe_ponderi(symbol, date_curente)

    def _semnal_pe_ponderi(self, symbol: str, date_curente: Any) -> float:
        """Calculează semnal bazat pe ponderi simple."""
        semnal = 0.0
        for indicator, pondere in self.ponderi.items():
            val = self._get_indicator_value(indicator, date_curente)
            semnal += pondere * val
        return np.clip(semnal, -1, 1)

    def _get_indicator_value(self, indicator: str, data: Any) -> float:
        """Obține și normalizează valoarea unui indicator."""
        if not isinstance(data, pd.DataFrame):
            return 0.0

        cols = [c for c in data.columns if indicator.upper() in c.upper()]
        if cols and len(data) > 0:
            val = data[cols[0]].iloc[-1]
            if not pd.isna(val):
                if indicator == 'RSI':
                    return (val - 50) / 50
                else:
                    return np.clip(val / 100, -1, 1) if abs(val) > 1 else val
        return 0.0

    def _calc_cantitate(self, semnal: float, pret: float) -> int:
        """Calculează cantitatea."""
        procent = min(abs(semnal), 0.6) * 0.12
        return max(1, int(self.portfolio.cash * procent / pret))

    def _tranzactie_default(
        self,
        preturi: Dict[str, float]
    ) -> List[TradingDecision]:
        """Generează tranzacție default."""
        for sym, pret in sorted(preturi.items(), key=lambda x: x[1]):
            if pret > 0 and self.portfolio.cash > pret * 2:
                return [TradingDecision(
                    actiune='BUY',
                    symbol=sym,
                    cantitate=1,
                    scor_semnal=0,
                    motivatie="Default trade"
                )]
        return []

    def recalculeaza_ponderi(self, date_disponibile: Any) -> Dict[str, float]:
        """Recalibrează cu re-training."""
        return self.calculeaza_ponderi_initiale(date_disponibile)
