"""
Modul pentru procesarea tranzacțiilor.
Gestionează validarea, execuția și înregistrarea tranzacțiilor.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Any
from enum import Enum
import hashlib
import uuid

from config.settings import TRADING_RULES


class OrderStatus(Enum):
    """Statusul unui ordin."""
    PENDING = "PENDING"
    VALIDATED = "VALIDATED"
    EXECUTED = "EXECUTED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    REJECTED = "REJECTED"
    CANCELLED = "CANCELLED"


class OrderType(Enum):
    """Tipul ordinului."""
    MARKET = "MARKET"
    LIMIT = "LIMIT"


class ActionType(Enum):
    """Tipul acțiunii."""
    BUY = "BUY"
    SELL = "SELL"


@dataclass
class Order:
    """Reprezintă un ordin de tranzacționare."""
    jucator_id: str
    actiune: ActionType
    symbol: str
    cantitate: float
    timestamp: datetime
    order_type: OrderType = OrderType.MARKET
    limit_price: Optional[float] = None
    order_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])

    def to_dict(self) -> Dict:
        return {
            'order_id': self.order_id,
            'jucator_id': self.jucator_id,
            'actiune': self.actiune.value,
            'symbol': self.symbol,
            'cantitate': self.cantitate,
            'timestamp': self.timestamp.isoformat(),
            'order_type': self.order_type.value,
            'limit_price': self.limit_price
        }


@dataclass
class ValidationResult:
    """Rezultatul validării unui ordin."""
    valid: bool
    motiv: Optional[str] = None
    detalii: Optional[Dict] = None


@dataclass
class ExecutionResult:
    """Rezultatul execuției unui ordin."""
    order_id: str
    status: OrderStatus
    cantitate_executata: float
    pret_executie: float
    costuri_totale: float
    valoare_totala: float
    timestamp_executie: datetime
    nou_cash: float
    noua_pozitie: float
    motiv_respingere: Optional[str] = None
    partial_fill: bool = False
    rest_ordine: float = 0.0

    def to_dict(self) -> Dict:
        return {
            'order_id': self.order_id,
            'status': self.status.value,
            'cantitate_executata': self.cantitate_executata,
            'pret_executie': self.pret_executie,
            'costuri_totale': self.costuri_totale,
            'valoare_totala': self.valoare_totala,
            'timestamp_executie': self.timestamp_executie.isoformat(),
            'nou_cash': self.nou_cash,
            'noua_pozitie': self.noua_pozitie,
            'motiv_respingere': self.motiv_respingere,
            'partial_fill': self.partial_fill,
            'rest_ordine': self.rest_ordine
        }


@dataclass
class TransactionLog:
    """Log complet al unei tranzacții pentru audit."""
    log_id: str
    order: Order
    validation: ValidationResult
    execution: Optional[ExecutionResult]
    timestamp_log: datetime
    hash_verificare: str = ""

    def __post_init__(self):
        if not self.hash_verificare:
            self.hash_verificare = self._calculeaza_hash()

    def _calculeaza_hash(self) -> str:
        """Calculează hash pentru verificare integritate."""
        data = f"{self.log_id}{self.order.order_id}{self.timestamp_log}"
        return hashlib.sha256(data.encode()).hexdigest()[:16]

    def to_dict(self) -> Dict:
        return {
            'log_id': self.log_id,
            'order': self.order.to_dict(),
            'validation': {
                'valid': self.validation.valid,
                'motiv': self.validation.motiv
            },
            'execution': self.execution.to_dict() if self.execution else None,
            'timestamp_log': self.timestamp_log.isoformat(),
            'hash_verificare': self.hash_verificare
        }


class OrderValidator:
    """
    Validează ordinele înainte de execuție.

    Verifică:
    - Capital suficient (pentru BUY)
    - Poziție existentă (pentru SELL)
    - Limite de tranzacționare
    - Reguli de joc
    """

    def __init__(self, trading_rules: Any = TRADING_RULES):
        self.rules = trading_rules

    def valideaza(
        self,
        order: Order,
        portfolio: Any,
        pret_curent: float,
        costuri_estimate: float,
        trades_luna_curenta: int
    ) -> ValidationResult:
        """
        Validează un ordin.

        Args:
            order: Ordinul de validat
            portfolio: Portofoliul jucătorului
            pret_curent: Prețul curent al acțiunii
            costuri_estimate: Costurile estimate ale tranzacției
            trades_luna_curenta: Numărul de tranzacții din luna curentă

        Returns:
            ValidationResult cu rezultatul validării
        """
        # 1. Verifică overtrading
        if trades_luna_curenta >= self.rules.MAX_TRADES_PER_MONTH:
            return ValidationResult(
                valid=False,
                motiv=f"Limită depășită: maximum {self.rules.MAX_TRADES_PER_MONTH} tranzacții/lună"
            )

        # 2. Verifică cantitate pozitivă
        if order.cantitate <= 0:
            return ValidationResult(
                valid=False,
                motiv="Cantitatea trebuie să fie pozitivă"
            )

        # 3. Verificări specifice pentru BUY
        if order.actiune == ActionType.BUY:
            return self._valideaza_buy(order, portfolio, pret_curent, costuri_estimate)

        # 4. Verificări specifice pentru SELL
        elif order.actiune == ActionType.SELL:
            return self._valideaza_sell(order, portfolio)

        return ValidationResult(valid=False, motiv="Tip de acțiune necunoscut")

    def _valideaza_buy(
        self,
        order: Order,
        portfolio: Any,
        pret_curent: float,
        costuri_estimate: float
    ) -> ValidationResult:
        """Validează un ordin de cumpărare."""

        # Verifică capital suficient
        valoare_necesara = order.cantitate * pret_curent + costuri_estimate

        if portfolio.cash < valoare_necesara:
            return ValidationResult(
                valid=False,
                motiv=f"Capital insuficient: necesar ${valoare_necesara:,.2f}, disponibil ${portfolio.cash:,.2f}",
                detalii={
                    'necesar': valoare_necesara,
                    'disponibil': portfolio.cash
                }
            )

        # Verifică limita de poziții
        is_pozitie_noua = (
            order.symbol not in portfolio.pozitii or
            portfolio.pozitii[order.symbol].cantitate == 0
        )

        if is_pozitie_noua and not portfolio.poate_deschide_pozitie_noua:
            return ValidationResult(
                valid=False,
                motiv=f"Limită poziții: maximum {self.rules.MAX_POSITIONS} poziții simultane"
            )

        return ValidationResult(valid=True)

    def _valideaza_sell(
        self,
        order: Order,
        portfolio: Any
    ) -> ValidationResult:
        """Validează un ordin de vânzare."""

        # Verifică dacă există poziția
        if order.symbol not in portfolio.pozitii:
            return ValidationResult(
                valid=False,
                motiv=f"Nu există poziție pentru {order.symbol}"
            )

        pozitie = portfolio.pozitii[order.symbol]

        # Verifică cantitate suficientă
        if pozitie.cantitate < order.cantitate:
            return ValidationResult(
                valid=False,
                motiv=f"Cantitate insuficientă: disponibil {pozitie.cantitate}, solicitat {order.cantitate}",
                detalii={
                    'disponibil': pozitie.cantitate,
                    'solicitat': order.cantitate
                }
            )

        return ValidationResult(valid=True)


class TransactionProcessor:
    """
    Procesează tranzacțiile de la validare la execuție.
    Menține un istoric complet pentru audit.
    """

    def __init__(self):
        self.validator = OrderValidator()
        self.istoric: List[TransactionLog] = []
        self._log_counter = 0

    def _genereaza_log_id(self) -> str:
        """Generează un ID unic pentru log."""
        self._log_counter += 1
        return f"TXN-{self._log_counter:06d}"

    def proceseaza_ordin(
        self,
        order: Order,
        portfolio: Any,
        pret_curent: float,
        volum_mediu_zilnic: float,
        cost_calculator: Any,
        trades_luna_curenta: int
    ) -> ExecutionResult:
        """
        Procesează un ordin complet: validare + execuție.

        Args:
            order: Ordinul de procesat
            portfolio: Portofoliul jucătorului
            pret_curent: Prețul curent al acțiunii
            volum_mediu_zilnic: Volumul mediu zilnic
            cost_calculator: Calculator pentru costuri
            trades_luna_curenta: Tranzacții în luna curentă

        Returns:
            ExecutionResult cu rezultatul
        """
        timestamp_now = datetime.now()

        # 1. Calculează costurile estimate
        valoare_estimata = order.cantitate * pret_curent
        executie_info = cost_calculator.calculeaza_executie_completa(
            actiune=order.actiune.value,
            cantitate=order.cantitate,
            pret_curent=pret_curent,
            volum_mediu_zilnic=volum_mediu_zilnic
        )
        costuri_estimate = executie_info['costuri_totale']

        # 2. Validează ordinul
        validare = self.validator.valideaza(
            order=order,
            portfolio=portfolio,
            pret_curent=pret_curent,
            costuri_estimate=costuri_estimate,
            trades_luna_curenta=trades_luna_curenta
        )

        # 3. Dacă nu e valid, respinge
        if not validare.valid:
            execution = ExecutionResult(
                order_id=order.order_id,
                status=OrderStatus.REJECTED,
                cantitate_executata=0,
                pret_executie=0,
                costuri_totale=0,
                valoare_totala=0,
                timestamp_executie=timestamp_now,
                nou_cash=portfolio.cash,
                noua_pozitie=portfolio.pozitii.get(order.symbol, type('', (), {'cantitate': 0})).cantitate,
                motiv_respingere=validare.motiv
            )

            self._inregistreaza_log(order, validare, execution, timestamp_now)
            return execution

        # 4. Execută ordinul
        execution = self._executa_ordin(
            order=order,
            portfolio=portfolio,
            executie_info=executie_info,
            timestamp=timestamp_now
        )

        # 5. Înregistrează în log
        self._inregistreaza_log(order, validare, execution, timestamp_now)

        return execution

    def _executa_ordin(
        self,
        order: Order,
        portfolio: Any,
        executie_info: Dict,
        timestamp: datetime
    ) -> ExecutionResult:
        """Execută efectiv ordinul în portofoliu."""

        pret_executie = executie_info['pret_executie']
        cantitate = executie_info['cantitate_executata']
        costuri = executie_info['costuri_totale']
        valoare = executie_info['valoare_bruta']

        if order.actiune == ActionType.BUY:
            portfolio.executa_cumparare(
                symbol=order.symbol,
                cantitate=cantitate,
                pret=pret_executie,
                costuri=costuri,
                timestamp=timestamp
            )
        else:
            portfolio.executa_vanzare(
                symbol=order.symbol,
                cantitate=cantitate,
                pret=pret_executie,
                costuri=costuri,
                timestamp=timestamp
            )

        # Determină status
        status = OrderStatus.EXECUTED
        if executie_info['partial_fill']:
            status = OrderStatus.PARTIALLY_FILLED

        # Obține noua poziție
        noua_pozitie = 0
        if order.symbol in portfolio.pozitii:
            noua_pozitie = portfolio.pozitii[order.symbol].cantitate

        return ExecutionResult(
            order_id=order.order_id,
            status=status,
            cantitate_executata=cantitate,
            pret_executie=pret_executie,
            costuri_totale=costuri,
            valoare_totala=valoare,
            timestamp_executie=timestamp,
            nou_cash=portfolio.cash,
            noua_pozitie=noua_pozitie,
            partial_fill=executie_info['partial_fill'],
            rest_ordine=executie_info['rest_ordine']
        )

    def _inregistreaza_log(
        self,
        order: Order,
        validare: ValidationResult,
        execution: ExecutionResult,
        timestamp: datetime
    ):
        """Înregistrează tranzacția în istoric pentru audit."""
        log = TransactionLog(
            log_id=self._genereaza_log_id(),
            order=order,
            validation=validare,
            execution=execution,
            timestamp_log=timestamp
        )
        self.istoric.append(log)

    def get_istoric_jucator(self, jucator_id: str) -> List[TransactionLog]:
        """Returnează istoricul tranzacțiilor unui jucător."""
        return [log for log in self.istoric if log.order.jucator_id == jucator_id]

    def get_statistici_globale(self) -> Dict:
        """Returnează statistici globale ale tranzacțiilor."""
        total = len(self.istoric)
        executate = sum(1 for log in self.istoric
                       if log.execution and log.execution.status == OrderStatus.EXECUTED)
        respinse = sum(1 for log in self.istoric
                      if log.execution and log.execution.status == OrderStatus.REJECTED)

        return {
            'total_ordine': total,
            'executate': executate,
            'respinse': respinse,
            'rata_succes': executate / total if total > 0 else 0
        }

    def export_istoric(self) -> List[Dict]:
        """Exportă istoricul complet pentru audit."""
        return [log.to_dict() for log in self.istoric]
