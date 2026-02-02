"""
Modul pentru gestiunea portofoliului.
Gestionează pozițiile, cash-ul, și istoricul portofoliului.
"""

from dataclasses import dataclass, field
from datetime import datetime, date
from typing import Dict, List, Optional
from copy import deepcopy
import numpy as np

from config.settings import INITIAL_CAPITAL, TRADING_RULES


@dataclass
class Position:
    """Reprezintă o poziție într-o acțiune."""
    symbol: str
    cantitate: float
    pret_mediu_achizitie: float
    data_deschidere: datetime
    valoare_initiala: float = 0.0

    def __post_init__(self):
        if self.valoare_initiala == 0.0:
            self.valoare_initiala = self.cantitate * self.pret_mediu_achizitie

    @property
    def valoare_curenta(self) -> float:
        """Calculează valoarea curentă (necesită preț curent extern)."""
        return self.cantitate * self.pret_mediu_achizitie

    def actualizeaza_pozitie(self, cantitate_noua: float, pret_nou: float):
        """
        Actualizează poziția cu o nouă tranzacție (cumpărare).
        Recalculează prețul mediu de achiziție.
        """
        valoare_existenta = self.cantitate * self.pret_mediu_achizitie
        valoare_noua = cantitate_noua * pret_nou
        cantitate_totala = self.cantitate + cantitate_noua

        if cantitate_totala > 0:
            self.pret_mediu_achizitie = (valoare_existenta + valoare_noua) / cantitate_totala

        self.cantitate = cantitate_totala

    def reduce_pozitie(self, cantitate_vanduta: float) -> float:
        """
        Reduce poziția prin vânzare.

        Returns:
            Cantitatea efectiv vândută (poate fi mai mică dacă nu există suficient)
        """
        cantitate_efectiva = min(cantitate_vanduta, self.cantitate)
        self.cantitate -= cantitate_efectiva
        return cantitate_efectiva


@dataclass
class PortfolioSnapshot:
    """Snapshot al portofoliului la un moment dat."""
    timestamp: datetime
    cash: float
    pozitii: Dict[str, Position]
    valoare_totala: float
    preturi_curente: Dict[str, float]


@dataclass
class TradeRecord:
    """Înregistrare a unei tranzacții."""
    timestamp: datetime
    symbol: str
    actiune: str  # 'BUY' sau 'SELL'
    cantitate: float
    pret: float
    valoare: float
    costuri: float
    profit_loss: float = 0.0  # Profit/Loss realizat (pentru SELL)


class Portfolio:
    """
    Gestionează portofoliul unui jucător.

    Attributes:
        jucator_id: ID-ul jucătorului proprietar
        cash: Cash disponibil
        pozitii: Dict de poziții {symbol: Position}
        istoric_tranzactii: Lista tuturor tranzacțiilor
        istoric_valoare: Istoricul valorii portofoliului
    """

    def __init__(
        self,
        jucator_id: str,
        capital_initial: float = INITIAL_CAPITAL
    ):
        self.jucator_id = jucator_id
        self.capital_initial = capital_initial
        self.cash = capital_initial
        self.pozitii: Dict[str, Position] = {}
        self.istoric_tranzactii: List[TradeRecord] = []
        self.istoric_valoare: List[PortfolioSnapshot] = []
        self._preturi_curente: Dict[str, float] = {}

    def actualizeaza_preturi(self, preturi: Dict[str, float]):
        """Actualizează prețurile curente pentru toate simbolurile."""
        self._preturi_curente.update(preturi)

    def get_pret_curent(self, symbol: str) -> Optional[float]:
        """Returnează prețul curent pentru un simbol."""
        return self._preturi_curente.get(symbol)

    @property
    def numar_pozitii(self) -> int:
        """Returnează numărul de poziții deschise."""
        return len([p for p in self.pozitii.values() if p.cantitate > 0])

    @property
    def poate_deschide_pozitie_noua(self) -> bool:
        """Verifică dacă poate deschide o poziție nouă."""
        return self.numar_pozitii < TRADING_RULES.MAX_POSITIONS

    def valoare_pozitii(self, preturi: Optional[Dict[str, float]] = None) -> float:
        """
        Calculează valoarea totală a pozițiilor.

        Args:
            preturi: Dict cu prețurile curente {symbol: pret}
                    Dacă None, folosește prețurile salvate intern

        Returns:
            Valoarea totală a pozițiilor
        """
        if preturi is None:
            preturi = self._preturi_curente

        valoare = 0.0
        for symbol, pozitie in self.pozitii.items():
            if pozitie.cantitate > 0:
                pret = preturi.get(symbol, pozitie.pret_mediu_achizitie)
                valoare += pozitie.cantitate * pret

        return valoare

    def valoare_totala(self, preturi: Optional[Dict[str, float]] = None) -> float:
        """
        Calculează valoarea totală a portofoliului (cash + poziții).
        """
        return self.cash + self.valoare_pozitii(preturi)

    def equity(self, preturi: Optional[Dict[str, float]] = None) -> float:
        """Alias pentru valoare_totala."""
        return self.valoare_totala(preturi)

    def profit_loss_total(self, preturi: Optional[Dict[str, float]] = None) -> float:
        """Calculează profit/loss total față de capitalul inițial."""
        return self.valoare_totala(preturi) - self.capital_initial

    def profit_loss_percent(self, preturi: Optional[Dict[str, float]] = None) -> float:
        """Calculează profit/loss procentual."""
        return (self.valoare_totala(preturi) / self.capital_initial - 1) * 100

    def poate_cumpara(
        self,
        symbol: str,
        cantitate: float,
        pret: float,
        costuri: float
    ) -> bool:
        """
        Verifică dacă portofoliul poate suporta o cumpărare.
        """
        valoare_necesara = cantitate * pret + costuri

        # Verifică cash suficient
        if self.cash < valoare_necesara:
            return False

        # Verifică limita de poziții (dacă e poziție nouă)
        if symbol not in self.pozitii or self.pozitii[symbol].cantitate == 0:
            if not self.poate_deschide_pozitie_noua:
                return False

        return True

    def poate_vinde(self, symbol: str, cantitate: float) -> bool:
        """
        Verifică dacă poate vinde cantitatea specificată.
        """
        if symbol not in self.pozitii:
            return False
        return self.pozitii[symbol].cantitate >= cantitate

    def executa_cumparare(
        self,
        symbol: str,
        cantitate: float,
        pret: float,
        costuri: float,
        timestamp: datetime
    ) -> TradeRecord:
        """
        Execută o cumpărare în portofoliu.

        Args:
            symbol: Simbolul acțiunii
            cantitate: Număr de acțiuni
            pret: Preț per acțiune
            costuri: Costuri de tranzacționare
            timestamp: Momentul tranzacției

        Returns:
            TradeRecord cu detaliile tranzacției
        """
        valoare = cantitate * pret
        valoare_totala = valoare + costuri

        # Actualizează cash
        self.cash -= valoare_totala

        # Actualizează sau creează poziția
        if symbol in self.pozitii and self.pozitii[symbol].cantitate > 0:
            self.pozitii[symbol].actualizeaza_pozitie(cantitate, pret)
        else:
            self.pozitii[symbol] = Position(
                symbol=symbol,
                cantitate=cantitate,
                pret_mediu_achizitie=pret,
                data_deschidere=timestamp
            )

        # Înregistrează tranzacția
        trade = TradeRecord(
            timestamp=timestamp,
            symbol=symbol,
            actiune='BUY',
            cantitate=cantitate,
            pret=pret,
            valoare=valoare,
            costuri=costuri
        )
        self.istoric_tranzactii.append(trade)

        return trade

    def executa_vanzare(
        self,
        symbol: str,
        cantitate: float,
        pret: float,
        costuri: float,
        timestamp: datetime
    ) -> TradeRecord:
        """
        Execută o vânzare din portofoliu.

        Args:
            symbol: Simbolul acțiunii
            cantitate: Număr de acțiuni de vândut
            pret: Preț per acțiune
            costuri: Costuri de tranzacționare
            timestamp: Momentul tranzacției

        Returns:
            TradeRecord cu detaliile tranzacției
        """
        if symbol not in self.pozitii:
            raise ValueError(f"Nu există poziție pentru {symbol}")

        pozitie = self.pozitii[symbol]
        cantitate_efectiva = pozitie.reduce_pozitie(cantitate)

        valoare = cantitate_efectiva * pret
        valoare_neta = valoare - costuri

        # Calculează profit/loss
        cost_achizitie = cantitate_efectiva * pozitie.pret_mediu_achizitie
        profit_loss = valoare_neta - cost_achizitie

        # Actualizează cash
        self.cash += valoare_neta

        # Înregistrează tranzacția
        trade = TradeRecord(
            timestamp=timestamp,
            symbol=symbol,
            actiune='SELL',
            cantitate=cantitate_efectiva,
            pret=pret,
            valoare=valoare,
            costuri=costuri,
            profit_loss=profit_loss
        )
        self.istoric_tranzactii.append(trade)

        # Șterge poziția dacă e închisă complet
        if pozitie.cantitate == 0:
            del self.pozitii[symbol]

        return trade

    def salveaza_snapshot(
        self,
        timestamp: datetime,
        preturi: Dict[str, float]
    ):
        """Salvează un snapshot al portofoliului."""
        self._preturi_curente.update(preturi)

        snapshot = PortfolioSnapshot(
            timestamp=timestamp,
            cash=self.cash,
            pozitii=deepcopy(self.pozitii),
            valoare_totala=self.valoare_totala(preturi),
            preturi_curente=preturi.copy()
        )
        self.istoric_valoare.append(snapshot)

    def get_equity_curve(self) -> np.ndarray:
        """
        Returnează curba de equity din istoric.

        Returns:
            Array numpy cu valorile portofoliului în timp
        """
        if not self.istoric_valoare:
            return np.array([self.capital_initial])

        return np.array([s.valoare_totala for s in self.istoric_valoare])

    def get_returns(self) -> np.ndarray:
        """
        Calculează returnurile din curba de equity.

        Returns:
            Array numpy cu returnurile procentuale
        """
        equity = self.get_equity_curve()
        if len(equity) < 2:
            return np.array([])

        returns = np.diff(equity) / equity[:-1]
        return returns

    def get_trades_profitabile(self) -> List[TradeRecord]:
        """Returnează lista tranzacțiilor profitabile (SELL cu profit > 0)."""
        return [t for t in self.istoric_tranzactii
                if t.actiune == 'SELL' and t.profit_loss > 0]

    def get_trades_neprofitabile(self) -> List[TradeRecord]:
        """Returnează lista tranzacțiilor neprofitabile (SELL cu profit <= 0)."""
        return [t for t in self.istoric_tranzactii
                if t.actiune == 'SELL' and t.profit_loss <= 0]

    def get_numar_tranzactii_luna(self, luna: int, an: int) -> int:
        """Returnează numărul de tranzacții dintr-o lună specifică."""
        return sum(
            1 for t in self.istoric_tranzactii
            if t.timestamp.month == luna and t.timestamp.year == an
        )

    def get_statistici(self, preturi: Optional[Dict[str, float]] = None) -> Dict:
        """
        Returnează statistici detaliate ale portofoliului.
        """
        equity_curve = self.get_equity_curve()
        returns = self.get_returns()

        trades_sell = [t for t in self.istoric_tranzactii if t.actiune == 'SELL']
        trades_profitabile = self.get_trades_profitabile()

        return {
            'capital_initial': self.capital_initial,
            'valoare_curenta': self.valoare_totala(preturi),
            'cash': self.cash,
            'valoare_pozitii': self.valoare_pozitii(preturi),
            'profit_loss_total': self.profit_loss_total(preturi),
            'profit_loss_percent': self.profit_loss_percent(preturi),
            'numar_pozitii': self.numar_pozitii,
            'numar_tranzactii': len(self.istoric_tranzactii),
            'numar_cumparari': sum(1 for t in self.istoric_tranzactii if t.actiune == 'BUY'),
            'numar_vanzari': len(trades_sell),
            'win_rate': len(trades_profitabile) / len(trades_sell) if trades_sell else 0,
            'max_equity': float(np.max(equity_curve)) if len(equity_curve) > 0 else self.capital_initial,
            'min_equity': float(np.min(equity_curve)) if len(equity_curve) > 0 else self.capital_initial,
        }

    def to_dict(self) -> Dict:
        """Serializează portofoliul în dicționar."""
        return {
            'jucator_id': self.jucator_id,
            'capital_initial': self.capital_initial,
            'cash': self.cash,
            'pozitii': {
                symbol: {
                    'cantitate': p.cantitate,
                    'pret_mediu': p.pret_mediu_achizitie,
                    'data_deschidere': p.data_deschidere.isoformat()
                }
                for symbol, p in self.pozitii.items()
            },
            'numar_tranzactii': len(self.istoric_tranzactii)
        }

    def __repr__(self) -> str:
        return (
            f"Portfolio(jucator={self.jucator_id}, "
            f"cash=${self.cash:,.2f}, "
            f"pozitii={self.numar_pozitii}, "
            f"valoare=${self.valoare_totala():,.2f})"
        )
