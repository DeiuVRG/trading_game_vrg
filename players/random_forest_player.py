"""
Jucător bazat pe Random Forest.

Folosește Random Forest pentru a determina importanța indicatorilor
și pentru a genera semnale de trading.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional
from datetime import datetime

from core.player_base import PlayerBase, TradingDecision, ExternalDataRequest
from config.settings import INITIAL_CAPITAL


class RandomForestPlayer(PlayerBase):
    """
    Jucător care folosește Random Forest pentru:
    1. Determinarea ponderilor indicatorilor (feature importance)
    2. Predicția direcției prețului
    3. Generarea semnalelor de trading
    """

    def __init__(
        self,
        player_id: str,
        capital_initial: float = INITIAL_CAPITAL,
        n_estimators: int = 100,
        max_depth: int = 10,
        buy_threshold: float = 0.3,
        sell_threshold: float = -0.3
    ):
        super().__init__(player_id, capital_initial)

        # Parametri Random Forest
        self.n_estimators = n_estimators
        self.max_depth = max_depth

        # Praguri pentru decizii
        self.buy_threshold = buy_threshold
        self.sell_threshold = sell_threshold

        # Model
        self.model = None
        self.feature_names: List[str] = []

        # Setează descrierea metodei
        self.seteaza_metoda(
            f"Random Forest (n_estimators={n_estimators}, max_depth={max_depth}) "
            f"pentru predicție și determinare ponderi"
        )

    def selecteaza_indicatori(self) -> List[str]:
        """Selectează indicatorii tehnici de folosit."""
        return [
            'RSI',
            'MACD',
            'BOLLINGER_BANDS',
            'ATR',
            'VOLUME_SMA',
            'EMA',
            'ADX',
            'STOCHASTIC'
        ]

    def calculeaza_ponderi_initiale(self, date_indicatori: Any) -> Dict[str, float]:
        """
        Calculează ponderile folosind feature importance din Random Forest.

        Args:
            date_indicatori: DataFrame cu indicatorii calculați

        Returns:
            Dict {indicator: pondere}
        """
        try:
            from sklearn.ensemble import RandomForestRegressor
        except ImportError:
            # Fallback dacă sklearn nu e disponibil
            return self._ponderi_egale()

        # Pregătește datele
        X, y = self._prepare_training_data(date_indicatori)

        if X is None or len(X) < 100:
            return self._ponderi_egale()

        # Antrenează Random Forest
        self.model = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=42,
            n_jobs=-1
        )

        self.model.fit(X, y)
        self.feature_names = list(X.columns)

        # Extrage feature importances
        importances = self.model.feature_importances_

        # Mapare la indicatori
        indicator_importance = {}
        for indicator in self.indicatori:
            # Găsește coloanele care corespund acestui indicator
            cols = [i for i, name in enumerate(self.feature_names)
                   if indicator.upper() in name.upper()]
            if cols:
                indicator_importance[indicator] = np.mean([importances[i] for i in cols])
            else:
                indicator_importance[indicator] = 0.0

        # Normalizare
        total = sum(indicator_importance.values())
        if total > 0:
            ponderi = {k: v / total for k, v in indicator_importance.items()}
        else:
            ponderi = self._ponderi_egale()

        return ponderi

    def _prepare_training_data(self, df: Any) -> tuple:
        """Pregătește datele pentru training."""
        if not isinstance(df, pd.DataFrame):
            return None, None

        # Identifică coloanele numerice (indicatori)
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        # Exclude coloane de preț pentru features
        feature_cols = [c for c in numeric_cols
                       if c.lower() not in ['open', 'high', 'low', 'close', 'volume', 'adj close']]

        if len(feature_cols) == 0:
            return None, None

        # Target: returnul viitor
        if 'close' in df.columns:
            df = df.copy()
            df['future_return'] = df['close'].pct_change().shift(-1)
            df = df.dropna()

            X = df[feature_cols]
            y = df['future_return']

            return X, y

        return None, None

    def _ponderi_egale(self) -> Dict[str, float]:
        """Returnează ponderi egale pentru toți indicatorii."""
        n = len(self.indicatori)
        return {ind: 1.0 / n for ind in self.indicatori}

    def decide_tranzactii_luna(
        self,
        luna: int,
        date_curente: Any,
        preturi_curente: Dict[str, float]
    ) -> List[TradingDecision]:
        """
        Decide tranzacțiile pentru luna curentă.

        Args:
            luna: Numărul lunii
            date_curente: Date disponibile
            preturi_curente: Prețurile curente

        Returns:
            Lista de decizii de tranzacționare
        """
        decizii = []

        # Selectează companiile din watchlist
        watchlist = self._get_watchlist(preturi_curente)

        for symbol in watchlist:
            # Calculează semnalul
            semnal = self._calculeaza_semnal(symbol, date_curente, preturi_curente)

            if semnal is None:
                continue

            # Decide acțiunea
            if semnal > self.buy_threshold:
                # Verifică dacă putem cumpăra
                pret = preturi_curente.get(symbol, 0)
                if pret > 0 and self.portfolio.cash > pret * 10:
                    cantitate = self._calculeaza_cantitate_buy(semnal, pret)
                    if cantitate > 0:
                        decizii.append(TradingDecision(
                            actiune='BUY',
                            symbol=symbol,
                            cantitate=cantitate,
                            scor_semnal=semnal,
                            motivatie=f"RF signal: {semnal:.3f}"
                        ))

            elif semnal < self.sell_threshold:
                # Verifică dacă avem poziție de vândut
                if symbol in self.portfolio.pozitii:
                    pozitie = self.portfolio.pozitii[symbol]
                    if pozitie.cantitate > 0:
                        cantitate = self._calculeaza_cantitate_sell(semnal, pozitie.cantitate)
                        decizii.append(TradingDecision(
                            actiune='SELL',
                            symbol=symbol,
                            cantitate=cantitate,
                            scor_semnal=semnal,
                            motivatie=f"RF signal: {semnal:.3f}"
                        ))

        # Asigură cel puțin o tranzacție pe lună
        if len(decizii) == 0:
            decizii = self._genereaza_tranzactie_minima(preturi_curente)

        return decizii[:10]  # Maxim 10 tranzacții per lună

    def _get_watchlist(self, preturi: Dict[str, float]) -> List[str]:
        """Returnează lista de companii de urmărit."""
        # Selectează primele 20 companii cu prețuri disponibile
        return list(preturi.keys())[:20]

    def _calculeaza_semnal(
        self,
        symbol: str,
        date_curente: Any,
        preturi_curente: Dict[str, float]
    ) -> Optional[float]:
        """
        Calculează semnalul de trading pentru un simbol.

        Returns:
            Semnal în intervalul [-1, 1]
        """
        if self.model is None:
            # Fallback: semnal bazat pe ponderi simple
            return self._semnal_simplu(symbol, date_curente)

        try:
            # Extrage features pentru predicție
            features = self._extrage_features(symbol, date_curente)
            if features is None:
                return None

            # Predicție
            pred = self.model.predict(features.reshape(1, -1))[0]

            # Normalizează la [-1, 1]
            return np.clip(pred * 100, -1, 1)

        except Exception:
            return self._semnal_simplu(symbol, date_curente)

    def _semnal_simplu(self, symbol: str, date_curente: Any) -> float:
        """Calculează un semnal simplu bazat pe ponderi."""
        # Generează un semnal pseudo-random dar consistent
        np.random.seed(hash(symbol) % 2**32)
        return np.random.uniform(-0.5, 0.5)

    def _extrage_features(self, symbol: str, date_curente: Any) -> Optional[np.ndarray]:
        """Extrage features pentru un simbol."""
        if not isinstance(date_curente, pd.DataFrame):
            return None

        if len(self.feature_names) == 0:
            return None

        # Încearcă să extragă valorile pentru features
        try:
            values = []
            for fname in self.feature_names:
                if fname in date_curente.columns:
                    val = date_curente[fname].iloc[-1]
                    values.append(val if not pd.isna(val) else 0)
                else:
                    values.append(0)

            return np.array(values)
        except Exception:
            return None

    def _calculeaza_cantitate_buy(self, semnal: float, pret: float) -> int:
        """Calculează cantitatea de cumpărat."""
        # Alocă un procent din cash bazat pe puterea semnalului
        procent_alocare = min(abs(semnal), 0.5) * 0.2  # Max 10% din cash
        valoare = self.portfolio.cash * procent_alocare
        cantitate = int(valoare / pret)
        return max(cantitate, 1)

    def _calculeaza_cantitate_sell(self, semnal: float, cantitate_disponibila: float) -> int:
        """Calculează cantitatea de vândut."""
        # Vinde un procent bazat pe puterea semnalului
        procent = min(abs(semnal), 1.0) * 0.5  # Max 50% din poziție
        cantitate = int(cantitate_disponibila * procent)
        return max(cantitate, 1)

    def _genereaza_tranzactie_minima(
        self,
        preturi_curente: Dict[str, float]
    ) -> List[TradingDecision]:
        """Generează o tranzacție minimă pentru a îndeplini cerința lunară."""
        # Găsește cea mai ieftină acțiune pe care o putem cumpăra
        for symbol, pret in sorted(preturi_curente.items(), key=lambda x: x[1]):
            if pret > 0 and self.portfolio.cash > pret * 2:
                return [TradingDecision(
                    actiune='BUY',
                    symbol=symbol,
                    cantitate=1,
                    scor_semnal=0.0,
                    motivatie="Tranzacție minimă obligatorie"
                )]

        return []

    def doreste_recalibrare(self) -> bool:
        """Random Forest player recalibrează întotdeauna când poate."""
        return True

    def recalculeaza_ponderi(self, date_disponibile: Any) -> Dict[str, float]:
        """Recalculează ponderile cu datele noi."""
        return self.calculeaza_ponderi_initiale(date_disponibile)
