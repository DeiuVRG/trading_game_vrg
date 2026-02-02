"""
Încărcare și pregătire date pentru jocul de trading.

Suportă:
- Descărcare date de la Yahoo Finance
- Încărcare din fișiere locale
- Segmentare în train/validation/test
- Pregătire date pentru indicatori
"""

import numpy as np
import pandas as pd
from datetime import datetime, date
from typing import Dict, List, Optional, Tuple, Any
import logging

from config.settings import DATA_SEGMENTS

logger = logging.getLogger(__name__)


class DataLoader:
    """
    Încarcă și pregătește datele pentru jocul de trading.
    """

    def __init__(self):
        self.cache: Dict[str, pd.DataFrame] = {}
        self.sp500_symbols: List[str] = []

    def load_from_yfinance(
        self,
        symbols: List[str],
        start_date: date,
        end_date: date
    ) -> Dict[str, pd.DataFrame]:
        """
        Descarcă date de la Yahoo Finance.

        Args:
            symbols: Lista de simboluri
            start_date: Data de start
            end_date: Data de final

        Returns:
            Dict {symbol: DataFrame}
        """
        try:
            import yfinance as yf
        except ImportError:
            logger.warning("yfinance nu este instalat. Folosiți: pip install yfinance")
            return self._generate_mock_data(symbols, start_date, end_date)

        data = {}

        for symbol in symbols:
            try:
                ticker = yf.Ticker(symbol)
                df = ticker.history(
                    start=start_date.strftime('%Y-%m-%d'),
                    end=end_date.strftime('%Y-%m-%d')
                )

                if len(df) > 0:
                    # Standardizează numele coloanelor
                    df.columns = [c.lower() for c in df.columns]
                    data[symbol] = df
                    logger.info(f"Încărcat {symbol}: {len(df)} înregistrări")

            except Exception as e:
                logger.warning(f"Nu s-a putut încărca {symbol}: {e}")

        return data

    def _generate_mock_data(
        self,
        symbols: List[str],
        start_date: date,
        end_date: date
    ) -> Dict[str, pd.DataFrame]:
        """Generează date mock pentru testare."""
        data = {}
        date_range = pd.date_range(start=start_date, end=end_date, freq='B')

        for symbol in symbols:
            np.random.seed(hash(symbol) % 2**32)

            # Generează preț inițial
            initial_price = np.random.uniform(50, 500)

            # Generează returns și construiește prețul
            returns = np.random.normal(0.0005, 0.02, len(date_range))
            prices = initial_price * np.cumprod(1 + returns)

            # Construiește OHLCV
            df = pd.DataFrame({
                'open': prices * np.random.uniform(0.99, 1.01, len(prices)),
                'high': prices * np.random.uniform(1.01, 1.03, len(prices)),
                'low': prices * np.random.uniform(0.97, 0.99, len(prices)),
                'close': prices,
                'volume': np.random.uniform(1e6, 10e6, len(prices))
            }, index=date_range)

            data[symbol] = df

        return data

    def load_sp500_components(self) -> List[str]:
        """
        Încarcă lista componentelor S&P 500.

        Returns:
            Lista de simboluri
        """
        # Lista simplificată - în producție ar fi încărcată de la o sursă reală
        self.sp500_symbols = [
            'AAPL', 'MSFT', 'AMZN', 'GOOGL', 'META', 'NVDA', 'TSLA', 'BRK-B',
            'UNH', 'JNJ', 'JPM', 'V', 'PG', 'XOM', 'HD', 'CVX', 'MA', 'BAC',
            'ABBV', 'PFE', 'COST', 'MRK', 'LLY', 'AVGO', 'KO', 'PEP', 'TMO',
            'WMT', 'CSCO', 'MCD', 'ABT', 'DIS', 'ACN', 'DHR', 'VZ', 'ADBE',
            'NKE', 'INTC', 'CRM', 'TXN', 'WFC', 'PM', 'NEE', 'UPS', 'RTX',
            'BMY', 'ORCL', 'LIN', 'QCOM', 'HON'
        ]

        return self.sp500_symbols

    def segment_data(
        self,
        data: Dict[str, pd.DataFrame]
    ) -> Tuple[Dict, Dict, Dict]:
        """
        Segmentează datele în training/validation/test.

        Args:
            data: Dict cu toate datele

        Returns:
            Tuple (training_data, validation_data, test_data)
        """
        training = {}
        validation = {}
        test = {}

        for symbol, df in data.items():
            # Filtrează pe perioade
            training[symbol] = df[
                (df.index >= pd.Timestamp(DATA_SEGMENTS.TRAINING_START)) &
                (df.index <= pd.Timestamp(DATA_SEGMENTS.TRAINING_END))
            ].copy()

            validation[symbol] = df[
                (df.index >= pd.Timestamp(DATA_SEGMENTS.VALIDATION_START)) &
                (df.index <= pd.Timestamp(DATA_SEGMENTS.VALIDATION_END))
            ].copy()

            test[symbol] = df[
                (df.index >= pd.Timestamp(DATA_SEGMENTS.TEST_START)) &
                (df.index <= pd.Timestamp(DATA_SEGMENTS.TEST_END))
            ].copy()

        return training, validation, test

    def prepare_combined_dataframe(
        self,
        data: Dict[str, pd.DataFrame],
        include_symbol: bool = True
    ) -> pd.DataFrame:
        """
        Combină datele într-un singur DataFrame.

        Args:
            data: Dict {symbol: DataFrame}
            include_symbol: Dacă să includă coloana 'symbol'

        Returns:
            DataFrame combinat
        """
        frames = []

        for symbol, df in data.items():
            df_copy = df.copy()
            if include_symbol:
                df_copy['symbol'] = symbol
            df_copy['date'] = df_copy.index
            frames.append(df_copy)

        if frames:
            combined = pd.concat(frames, ignore_index=True)
            return combined

        return pd.DataFrame()

    def get_market_returns(
        self,
        data: Dict[str, pd.DataFrame],
        benchmark_symbol: str = 'SPY'
    ) -> np.ndarray:
        """
        Calculează returnurile pieței (benchmark).

        Args:
            data: Datele
            benchmark_symbol: Simbolul benchmark-ului

        Returns:
            Array cu returnurile zilnice
        """
        if benchmark_symbol in data:
            df = data[benchmark_symbol]
            returns = df['close'].pct_change().dropna().values
            return returns

        # Calculează un benchmark mediu
        all_returns = []
        for symbol, df in data.items():
            if 'close' in df.columns and len(df) > 1:
                ret = df['close'].pct_change().dropna().values
                all_returns.append(ret)

        if all_returns:
            # Aliniază lungimile și calculează media
            min_len = min(len(r) for r in all_returns)
            aligned = [r[:min_len] for r in all_returns]
            return np.mean(aligned, axis=0)

        return np.array([])


class DataPreprocessor:
    """
    Preprocesează datele pentru utilizare în strategii.
    """

    @staticmethod
    def clean_data(df: pd.DataFrame) -> pd.DataFrame:
        """
        Curăță datele de valori lipsă și anomalii.

        Args:
            df: DataFrame de curățat

        Returns:
            DataFrame curățat
        """
        df = df.copy()

        # Înlocuiește inf cu NaN
        df.replace([np.inf, -np.inf], np.nan, inplace=True)

        # Forward fill pentru NaN
        df.fillna(method='ffill', inplace=True)

        # Backward fill pentru valorile rămase
        df.fillna(method='bfill', inplace=True)

        # Elimină rânduri cu NaN rămas
        df.dropna(inplace=True)

        return df

    @staticmethod
    def add_returns(df: pd.DataFrame, column: str = 'close') -> pd.DataFrame:
        """Adaugă coloana de returns."""
        df = df.copy()
        df['returns'] = df[column].pct_change()
        df['log_returns'] = np.log(df[column] / df[column].shift(1))
        return df

    @staticmethod
    def add_volatility(
        df: pd.DataFrame,
        window: int = 20,
        column: str = 'returns'
    ) -> pd.DataFrame:
        """Adaugă volatilitatea rolling."""
        df = df.copy()
        if column in df.columns:
            df['volatility'] = df[column].rolling(window=window).std() * np.sqrt(252)
        return df

    @staticmethod
    def normalize_features(
        df: pd.DataFrame,
        columns: List[str]
    ) -> Tuple[pd.DataFrame, Dict]:
        """
        Normalizează features (z-score).

        Returns:
            Tuple (df_normalized, stats_dict)
        """
        df = df.copy()
        stats = {}

        for col in columns:
            if col in df.columns:
                mean = df[col].mean()
                std = df[col].std()
                if std > 0:
                    df[col] = (df[col] - mean) / std
                stats[col] = {'mean': mean, 'std': std}

        return df, stats


def load_game_data(
    symbols: Optional[List[str]] = None,
    use_mock: bool = False
) -> Tuple[Dict, Dict, Dict, Dict]:
    """
    Funcție helper pentru încărcarea datelor jocului.

    Args:
        symbols: Lista de simboluri (sau None pentru S&P 500)
        use_mock: Dacă să folosească date mock

    Returns:
        Tuple (training, validation, test, market_data)
    """
    loader = DataLoader()

    # Obține simbolurile
    if symbols is None:
        symbols = loader.load_sp500_components()[:20]  # Primele 20 pentru demo

    # Încarcă datele
    if use_mock:
        all_data = loader._generate_mock_data(
            symbols,
            DATA_SEGMENTS.TRAINING_START,
            DATA_SEGMENTS.TEST_END
        )
    else:
        all_data = loader.load_from_yfinance(
            symbols,
            DATA_SEGMENTS.TRAINING_START,
            DATA_SEGMENTS.TEST_END
        )

    # Segmentează
    training, validation, test = loader.segment_data(all_data)

    # Date de piață suplimentare
    market_data = {
        'symbols': symbols,
        'sp500_returns': loader.get_market_returns(all_data)
    }

    return training, validation, test, market_data
