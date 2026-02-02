"""
Clasa abstractă de bază pentru jucători.
Definește interfața pe care toți jucătorii trebuie să o implementeze.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
import numpy as np

from config.settings import (
    INITIAL_CAPITAL,
    TRADING_RULES,
    GAME_PARAMETERS
)
from core.portfolio import Portfolio


@dataclass
class TradingDecision:
    """Reprezintă o decizie de tranzacționare."""
    actiune: str  # 'BUY' sau 'SELL'
    symbol: str
    cantitate: float
    scor_semnal: float = 0.0  # Scorul semnalului care a dus la decizie
    motivatie: str = ""  # Explicație opțională


@dataclass
class ExternalDataRequest:
    """Cerere pentru date externe."""
    tip_sursa: str
    descriere: str
    frecventa: str  # 'zilnic', 'saptamanal', 'lunar', 'la_cerere'
    exemplu_date: Optional[Dict] = None


@dataclass
class PlayerState:
    """Starea curentă a unui jucător."""
    id: str
    activ: bool
    eliminat: bool
    motiv_eliminare: Optional[str]
    luna_curenta: int
    numar_recalibrari: int
    scor_curent: float


class PlayerBase(ABC):
    """
    Clasă abstractă de bază pentru toți jucătorii.

    Fiecare jucător trebuie să implementeze:
    - selecteaza_indicatori(): Lista de indicatori tehnici doriți
    - calculeaza_ponderi_initiale(): Calculul ponderilor pe training set
    - decide_tranzactii_luna(): Deciziile de tranzacționare pentru o lună

    Opțional:
    - descrie_metoda(): Descrierea metodei folosite
    - solicita_surse_externe(): Lista de surse externe dorite
    - doreste_recalibrare(): Dacă dorește să recalibreze
    - recalculeaza_ponderi(): Recalcularea ponderilor
    """

    def __init__(self, player_id: str, capital_initial: float = INITIAL_CAPITAL):
        self.id = player_id
        self.capital_initial = capital_initial

        # Portofoliu
        self.portfolio = Portfolio(player_id, capital_initial)

        # Indicatori și ponderi
        self.indicatori: List[str] = []
        self.ponderi: Dict[str, float] = {}
        self.ponderi_vechi: Dict[str, float] = {}

        # Date externe
        self.surse_externe: Dict[str, Any] = {}
        self.date_externe: Dict[str, Any] = {}

        # Stare joc
        self.activ = True
        self.eliminat = False
        self.motiv_eliminare: Optional[str] = None
        self.luna_curenta = 0
        self.numar_recalibrari = 0

        # Istoric
        self.istoric_ponderi: List[Dict[str, float]] = []
        self.istoric_decizii: List[List[TradingDecision]] = []
        self.istoric_scoruri: List[float] = []

        # Metoda (opțional)
        self._metoda_descriere: Optional[str] = None

    # =========================================================================
    # METODE ABSTRACTE (OBLIGATORII)
    # =========================================================================

    @abstractmethod
    def selecteaza_indicatori(self) -> List[str]:
        """
        Selectează indicatorii tehnici doriți.

        Returns:
            Lista de indicatori (ex: ['RSI', 'MACD', 'Bollinger_Bands'])

        Reguli:
            - Minim 3, maxim 20 indicatori
        """
        pass

    @abstractmethod
    def calculeaza_ponderi_initiale(self, date_indicatori: Any) -> Dict[str, float]:
        """
        Calculează ponderile inițiale pe training set.

        Args:
            date_indicatori: DataFrame cu indicatorii calculați

        Returns:
            Dict {indicator: pondere} unde suma ponderilor = 1.0

        Reguli:
            - Suma ponderilor trebuie să fie 1.0
            - Fiecare pondere ∈ [0, 1]
        """
        pass

    @abstractmethod
    def decide_tranzactii_luna(
        self,
        luna: int,
        date_curente: Any,
        preturi_curente: Dict[str, float]
    ) -> List[TradingDecision]:
        """
        Decide tranzacțiile pentru luna curentă.

        Args:
            luna: Numărul lunii curente (1-24)
            date_curente: Date disponibile până la luna curentă
            preturi_curente: Prețurile curente {symbol: pret}

        Returns:
            Lista de TradingDecision pentru această lună

        Reguli:
            - Minim 1 tranzacție/lună
            - Maxim 50 tranzacții/lună
        """
        pass

    # =========================================================================
    # METODE OPȚIONALE (CU IMPLEMENTARE DEFAULT)
    # =========================================================================

    def descrie_metoda(self) -> Optional[str]:
        """
        Descrierea metodei/metodelor folosite (OPȚIONAL).

        Returns:
            String cu descrierea sau None
        """
        return self._metoda_descriere

    def seteaza_metoda(self, descriere: str):
        """Setează descrierea metodei."""
        self._metoda_descriere = descriere

    def solicita_surse_externe(self) -> List[ExternalDataRequest]:
        """
        Solicită surse de date externe (OPȚIONAL).

        Returns:
            Lista de ExternalDataRequest sau listă goală
        """
        return []

    def doreste_date_externe(self) -> bool:
        """Verifică dacă jucătorul dorește date externe."""
        return len(self.solicita_surse_externe()) > 0

    def doreste_sa_declare_metoda(self) -> bool:
        """Verifică dacă jucătorul dorește să declare metoda."""
        return self._metoda_descriere is not None

    def doreste_recalibrare(self) -> bool:
        """
        Verifică dacă jucătorul dorește să recalibreze ponderile.

        Default: True (recalibrează dacă e permis)
        Override pentru comportament diferit.
        """
        return True

    def recalculeaza_ponderi(self, date_disponibile: Any) -> Dict[str, float]:
        """
        Recalculează ponderile bazat pe date noi.

        Default: returnează ponderile existente (fără schimbare)
        Override pentru recalibrare reală.

        Args:
            date_disponibile: Datele disponibile până la momentul curent

        Returns:
            Noile ponderi
        """
        return self.ponderi.copy()

    # =========================================================================
    # METODE HELPER
    # =========================================================================

    def initializeaza(self, date_indicatori: Any):
        """
        Inițializează jucătorul: selectează indicatori și calculează ponderi.

        Args:
            date_indicatori: Date pentru training
        """
        # Selectează indicatorii
        self.indicatori = self.selecteaza_indicatori()
        self._valideaza_indicatori()

        # Calculează ponderile
        self.ponderi = self.calculeaza_ponderi_initiale(date_indicatori)
        self._valideaza_ponderi()

        # Salvează în istoric
        self.istoric_ponderi.append(self.ponderi.copy())

    def _valideaza_indicatori(self):
        """Validează numărul de indicatori."""
        n = len(self.indicatori)
        if n < TRADING_RULES.MIN_INDICATORS:
            raise ValueError(
                f"Prea puțini indicatori: {n} < {TRADING_RULES.MIN_INDICATORS}"
            )
        if n > TRADING_RULES.MAX_INDICATORS:
            raise ValueError(
                f"Prea mulți indicatori: {n} > {TRADING_RULES.MAX_INDICATORS}"
            )

    def _valideaza_ponderi(self):
        """Validează ponderile."""
        # Verifică suma = 1
        suma = sum(self.ponderi.values())
        if not np.isclose(suma, 1.0, atol=0.01):
            raise ValueError(f"Suma ponderilor trebuie să fie 1.0, este {suma}")

        # Verifică fiecare pondere ∈ [0, 1]
        for indicator, pondere in self.ponderi.items():
            if pondere < 0 or pondere > 1:
                raise ValueError(
                    f"Ponderea pentru {indicator} ({pondere}) trebuie să fie în [0, 1]"
                )

    def poate_recalibra(self, luna: int) -> bool:
        """Verifică dacă e punct de recalibrare."""
        return luna % GAME_PARAMETERS.RECALIBRATION_FREQUENCY == 0

    def executa_recalibrare(self, date_disponibile: Any) -> bool:
        """
        Execută recalibrarea dacă e posibil și dorită.

        Returns:
            True dacă recalibrarea a avut loc, False altfel
        """
        if self.numar_recalibrari >= GAME_PARAMETERS.MAX_RECALIBRATIONS:
            return False

        if not self.doreste_recalibrare():
            return False

        # Salvează ponderile vechi
        self.ponderi_vechi = self.ponderi.copy()

        # Calculează noile ponderi
        ponderi_noi = self.recalculeaza_ponderi(date_disponibile)

        # Validează schimbarea (max 30% per indicator)
        if self._valideaza_schimbare_ponderi(ponderi_noi):
            self.ponderi = ponderi_noi
            self.numar_recalibrari += 1
            self.istoric_ponderi.append(self.ponderi.copy())
            return True

        return False

    def _valideaza_schimbare_ponderi(self, ponderi_noi: Dict[str, float]) -> bool:
        """Verifică dacă schimbarea nu e prea drastică."""
        for indicator in ponderi_noi.keys():
            pondere_veche = self.ponderi.get(indicator, 0)
            pondere_noua = ponderi_noi.get(indicator, 0)
            shift = abs(pondere_noua - pondere_veche)

            if shift > GAME_PARAMETERS.MAX_WEIGHT_SHIFT:
                return False

        return True

    def inregistreaza_date_externe(self, sursa_id: str, date: Any):
        """Înregistrează date externe primite."""
        self.date_externe[sursa_id] = date

    def elimina(self, motiv: str):
        """Marchează jucătorul ca eliminat."""
        self.activ = False
        self.eliminat = True
        self.motiv_eliminare = motiv

    def actualizeaza_scor(self, scor: float):
        """Actualizează scorul curent."""
        self.istoric_scoruri.append(scor)

    def get_scor_curent(self) -> float:
        """Returnează scorul curent."""
        return self.istoric_scoruri[-1] if self.istoric_scoruri else 0.0

    def get_state(self) -> PlayerState:
        """Returnează starea curentă a jucătorului."""
        return PlayerState(
            id=self.id,
            activ=self.activ,
            eliminat=self.eliminat,
            motiv_eliminare=self.motiv_eliminare,
            luna_curenta=self.luna_curenta,
            numar_recalibrari=self.numar_recalibrari,
            scor_curent=self.get_scor_curent()
        )

    # =========================================================================
    # METODE PENTRU CALCUL SEMNAL
    # =========================================================================

    def calculeaza_scor_agregat(
        self,
        valori_indicatori: Dict[str, float]
    ) -> float:
        """
        Calculează scorul agregat folosind ponderile.

        Args:
            valori_indicatori: {indicator: semnal} unde semnal ∈ [-1, 1]

        Returns:
            Scor agregat ∈ [-1, 1]
        """
        scor = 0.0
        for indicator, pondere in self.ponderi.items():
            if indicator in valori_indicatori:
                semnal = valori_indicatori[indicator]
                scor += pondere * semnal

        return np.clip(scor, -1.0, 1.0)

    def interpret_indicator(self, indicator: str, valoare: float) -> float:
        """
        Interpretează valoarea unui indicator ca semnal.

        Override pentru interpretări specifice.

        Args:
            indicator: Numele indicatorului
            valoare: Valoarea indicatorului

        Returns:
            Semnal ∈ [-1, 1] (negativ = bearish, pozitiv = bullish)
        """
        # Interpretări default pentru indicatori comuni
        if indicator == 'RSI':
            # RSI > 70 = overbought (sell), RSI < 30 = oversold (buy)
            if valoare > 70:
                return -1 * (valoare - 70) / 30
            elif valoare < 30:
                return 1 * (30 - valoare) / 30
            else:
                return 0

        elif indicator == 'MACD':
            # MACD > 0 = bullish, < 0 = bearish
            return np.clip(valoare / 5, -1, 1)  # Normalizare

        elif indicator.startswith('SMA') or indicator.startswith('EMA'):
            # Presupunem că valoarea e diferența față de preț
            return np.clip(valoare / 10, -1, 1)

        # Default: returnează valoarea normalizată
        return np.clip(valoare, -1, 1)

    # =========================================================================
    # STATISTICI ȘI METRICI
    # =========================================================================

    def get_returns(self) -> np.ndarray:
        """Returnează array-ul de returns din portofoliu."""
        return self.portfolio.get_returns()

    def get_equity_curve(self) -> np.ndarray:
        """Returnează curba de equity."""
        return self.portfolio.get_equity_curve()

    def get_trades(self) -> List[Any]:
        """Returnează lista de tranzacții."""
        return self.portfolio.istoric_tranzactii

    def get_returns_until(self, luna: int) -> np.ndarray:
        """Returnează returns până la luna specificată."""
        returns = self.get_returns()
        # Aproximativ: o lună = 21 zile de trading
        index = min(luna * 21, len(returns))
        return returns[:index]

    def get_equity_curve_until(self, luna: int) -> np.ndarray:
        """Returnează equity curve până la luna specificată."""
        equity = self.get_equity_curve()
        index = min(luna * 21, len(equity))
        return equity[:index]

    def get_trades_until(self, luna: int) -> List[Any]:
        """Returnează trades până la luna specificată."""
        trades = self.get_trades()
        # Filtrează după timestamp
        return [t for t in trades if self._get_luna_trade(t) <= luna]

    def _get_luna_trade(self, trade: Any) -> int:
        """Calculează luna unui trade (simplificat)."""
        # Implementare simplificată - în practică ar trebui calculat corect
        return (trade.timestamp.month +
                (trade.timestamp.year - 2020) * 12)

    def get_num_trades_in_month(self, luna: int) -> int:
        """Returnează numărul de tranzacții dintr-o lună."""
        return sum(1 for t in self.get_trades()
                  if self._get_luna_trade(t) == luna)

    def get_equity_at(self, luna: int) -> float:
        """Returnează equity la sfârșitul unei luni."""
        equity = self.get_equity_curve_until(luna)
        return equity[-1] if len(equity) > 0 else self.capital_initial

    def get_statistici(self) -> Dict:
        """Returnează statistici complete ale jucătorului."""
        return {
            'id': self.id,
            'activ': self.activ,
            'eliminat': self.eliminat,
            'metoda': self._metoda_descriere,
            'numar_indicatori': len(self.indicatori),
            'indicatori': self.indicatori,
            'ponderi': self.ponderi,
            'numar_recalibrari': self.numar_recalibrari,
            'portfolio': self.portfolio.get_statistici(),
            'scor_curent': self.get_scor_curent(),
            'surse_externe': list(self.surse_externe.keys())
        }

    def __repr__(self) -> str:
        status = "ACTIV" if self.activ else f"ELIMINAT ({self.motiv_eliminare})"
        return (
            f"Player({self.id}, {status}, "
            f"indicatori={len(self.indicatori)}, "
            f"scor={self.get_scor_curent():.3f})"
        )
