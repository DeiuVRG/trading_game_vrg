"""
Crupier - Sistemul Central al Jocului de Trading.

Responsabilități:
1. Furnizare date și indicatori tehnici
2. Execuție și validare tranzacții
3. Gestiune portofolii
4. Monitorizare și eliminare jucători
5. Validare recalibrări
6. Audit și transparență
7. Gestiune date externe
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
import hashlib
import numpy as np
import logging

from config.settings import (
    ELIMINATION_RULES,
    TRADING_RULES,
    GAME_PARAMETERS,
    EXTERNAL_DATA_LIMITS,
    ALLOWED_EXTERNAL_SOURCE_TYPES
)
from core.costs import CostCalculator
from core.transaction import (
    TransactionProcessor,
    Order,
    ActionType,
    ExecutionResult
)
from core.player_base import PlayerBase, TradingDecision


logger = logging.getLogger(__name__)


@dataclass
class ExternalSourceApproval:
    """Înregistrare aprobare sursă externă."""
    jucator_id: str
    sursa_id: str
    tip_sursa: str
    descriere: str
    status: str  # 'APPROVED', 'REJECTED'
    timestamp: datetime
    motiv: Optional[str] = None


@dataclass
class ExternalDataRecord:
    """Înregistrare date externe primite."""
    jucator_id: str
    sursa_id: str
    timestamp_procurare: datetime
    hash_verificare: str
    dimensiune_bytes: int


@dataclass
class EliminationRecord:
    """Înregistrare eliminare jucător."""
    jucator_id: str
    luna: int
    motiv: str
    scor_final: float
    timestamp: datetime


class Crupier:
    """
    Sistemul central care coordonează întregul joc de trading.

    Acționează ca dealer/arbitru: furnizează date, execută tranzacții,
    monitorizează performanța și aplică regulile jocului.
    """

    def __init__(self):
        # Calculatoare și procesoare
        self.cost_calculator = CostCalculator()
        self.transaction_processor = TransactionProcessor()

        # Jucători înregistrați
        self.jucatori: Dict[str, PlayerBase] = {}
        self.jucatori_activi: List[str] = []
        self.jucatori_eliminati: List[str] = []

        # Date de piață
        self.preturi_curente: Dict[str, float] = {}
        self.volume_medii: Dict[str, float] = {}
        self.date_indicatori: Dict[str, Any] = {}

        # Registru date externe
        self.surse_externe_aprobate: List[ExternalSourceApproval] = []
        self.date_externe_inregistrate: List[ExternalDataRecord] = []
        self.surse_per_jucator: Dict[str, int] = {}
        self.dimensiune_date_per_jucator: Dict[str, int] = {}

        # Registru metode declarate
        self.metode_declarate: Dict[str, str] = {}

        # Istoric eliminări
        self.istoric_eliminari: List[EliminationRecord] = []

        # Clasament
        self.clasament_curent: List[Tuple[str, float]] = []

        # Stare joc
        self.luna_curenta = 0
        self.joc_activ = False

        # Trades pe lună per jucător
        self._trades_luna_curenta: Dict[str, int] = {}

    # =========================================================================
    # ÎNREGISTRARE ȘI PREGĂTIRE
    # =========================================================================

    def inregistreaza_jucator(self, jucator: PlayerBase):
        """
        Înregistrează un jucător în joc.

        Args:
            jucator: Instanța jucătorului
        """
        if jucator.id in self.jucatori:
            raise ValueError(f"Jucătorul {jucator.id} este deja înregistrat")

        self.jucatori[jucator.id] = jucator
        self.jucatori_activi.append(jucator.id)
        self.surse_per_jucator[jucator.id] = 0
        self.dimensiune_date_per_jucator[jucator.id] = 0
        self._trades_luna_curenta[jucator.id] = 0

        logger.info(f"Jucător înregistrat: {jucator.id}")

    def inregistreaza_metoda(self, jucator: PlayerBase, metoda: str):
        """
        Înregistrează metoda declarată de un jucător (opțional).

        Args:
            jucator: Jucătorul
            metoda: Descrierea metodei
        """
        self.metode_declarate[jucator.id] = metoda
        logger.info(f"Metodă înregistrată pentru {jucator.id}: {metoda[:50]}...")

    def furnizeaza_indicatori(
        self,
        jucator: PlayerBase,
        indicatori_doriti: List[str],
        date_training: Any
    ) -> Any:
        """
        Furnizează indicatorii tehnici calculați pentru un jucător.

        Args:
            jucator: Jucătorul solicitant
            indicatori_doriti: Lista de indicatori doriți
            date_training: Datele de training

        Returns:
            DataFrame cu indicatorii calculați
        """
        # Validează numărul de indicatori
        if len(indicatori_doriti) < TRADING_RULES.MIN_INDICATORS:
            raise ValueError(
                f"Minim {TRADING_RULES.MIN_INDICATORS} indicatori necesari"
            )
        if len(indicatori_doriti) > TRADING_RULES.MAX_INDICATORS:
            raise ValueError(
                f"Maxim {TRADING_RULES.MAX_INDICATORS} indicatori permiși"
            )

        # Salvează în registru
        self.date_indicatori[jucator.id] = {
            'indicatori': indicatori_doriti,
            'timestamp': datetime.now()
        }

        logger.info(
            f"Indicatori furnizați pentru {jucator.id}: {len(indicatori_doriti)} indicatori"
        )

        # În implementarea reală, aici se calculează indicatorii
        # Pentru moment, returnăm date_training ca placeholder
        return date_training

    # =========================================================================
    # GESTIUNE DATE EXTERNE
    # =========================================================================

    def aproba_sursa_externa(self, cerere: Dict) -> Dict:
        """
        Aprobă sau respinge o cerere pentru sursă externă.

        Args:
            cerere: {
                'jucator_id': str,
                'tip_sursa': str,
                'descriere': str,
                'frecventa': str,
                'exemplu_date': dict (optional)
            }

        Returns:
            {'status': 'APPROVED'|'REJECTED', 'sursa_id': str, 'motiv': str}
        """
        jucator_id = cerere['jucator_id']
        tip_sursa = cerere['tip_sursa']

        # Verifică limita de surse
        if self.surse_per_jucator.get(jucator_id, 0) >= EXTERNAL_DATA_LIMITS.MAX_SOURCES_PER_PLAYER:
            return {
                'status': 'REJECTED',
                'motiv': f'Limită depășită: max {EXTERNAL_DATA_LIMITS.MAX_SOURCES_PER_PLAYER} surse'
            }

        # Verifică tipul de sursă
        if tip_sursa not in ALLOWED_EXTERNAL_SOURCE_TYPES:
            return {
                'status': 'REJECTED',
                'motiv': f'Tip sursă invalid: {tip_sursa}'
            }

        # Generează ID sursă
        sursa_id = f"{jucator_id}_{tip_sursa}_{len(self.surse_externe_aprobate)}"

        # Înregistrează aprobarea
        approval = ExternalSourceApproval(
            jucator_id=jucator_id,
            sursa_id=sursa_id,
            tip_sursa=tip_sursa,
            descriere=cerere['descriere'],
            status='APPROVED',
            timestamp=datetime.now()
        )
        self.surse_externe_aprobate.append(approval)
        self.surse_per_jucator[jucator_id] = self.surse_per_jucator.get(jucator_id, 0) + 1

        logger.info(f"Sursă externă aprobată: {sursa_id} pentru {jucator_id}")

        return {
            'status': 'APPROVED',
            'sursa_id': sursa_id
        }

    def inregistreaza_date_externe(self, pachet: Dict) -> Dict:
        """
        Înregistrează date externe procurate de un jucător.

        Args:
            pachet: {
                'jucator_id': str,
                'sursa_id': str,
                'timestamp_procurare': datetime,
                'date': any,
                'hash_verificare': str
            }

        Returns:
            {'status': 'RECORDED'|'REJECTED', 'motiv': str}
        """
        jucator_id = pachet['jucator_id']

        # Estimează dimensiunea datelor
        import sys
        dimensiune = sys.getsizeof(str(pachet['date']))

        # Verifică limita de dimensiune
        dimensiune_totala = self.dimensiune_date_per_jucator.get(jucator_id, 0) + dimensiune
        max_bytes = int(EXTERNAL_DATA_LIMITS.MAX_DATA_SIZE_GB * 1024 * 1024 * 1024)

        if dimensiune_totala > max_bytes:
            return {
                'status': 'REJECTED',
                'motiv': f'Limită dimensiune depășită: max {EXTERNAL_DATA_LIMITS.MAX_DATA_SIZE_GB}GB'
            }

        # Înregistrează
        record = ExternalDataRecord(
            jucator_id=jucator_id,
            sursa_id=pachet['sursa_id'],
            timestamp_procurare=pachet['timestamp_procurare'],
            hash_verificare=pachet['hash_verificare'],
            dimensiune_bytes=dimensiune
        )
        self.date_externe_inregistrate.append(record)
        self.dimensiune_date_per_jucator[jucator_id] = dimensiune_totala

        # Trimite datele către jucător
        if jucator_id in self.jucatori:
            self.jucatori[jucator_id].inregistreaza_date_externe(
                pachet['sursa_id'],
                pachet['date']
            )

        logger.info(f"Date externe înregistrate: {pachet['sursa_id']} ({dimensiune} bytes)")

        return {'status': 'RECORDED'}

    # =========================================================================
    # EXECUȚIE TRANZACȚII
    # =========================================================================

    def actualizeaza_preturi(self, preturi: Dict[str, float], volume: Dict[str, float]):
        """Actualizează prețurile și volumele curente."""
        self.preturi_curente.update(preturi)
        self.volume_medii.update(volume)

        # Actualizează portofoliile jucătorilor
        for jucator_id in self.jucatori_activi:
            self.jucatori[jucator_id].portfolio.actualizeaza_preturi(preturi)

    def executa_tranzactie(
        self,
        jucator: PlayerBase,
        decizie: TradingDecision
    ) -> ExecutionResult:
        """
        Execută o tranzacție pentru un jucător.

        Args:
            jucator: Jucătorul care face tranzacția
            decizie: Decizia de tranzacționare

        Returns:
            ExecutionResult cu rezultatul execuției
        """
        if jucator.id not in self.jucatori_activi:
            raise ValueError(f"Jucătorul {jucator.id} nu este activ")

        # Verifică limita lunară
        trades_luna = self._trades_luna_curenta.get(jucator.id, 0)
        if trades_luna >= TRADING_RULES.MAX_TRADES_PER_MONTH:
            logger.warning(f"Jucător {jucator.id} a atins limita de tranzacții")
            # Returnează un rezultat de respingere fără a folosi transaction_processor

        # Creează ordinul
        actiune = ActionType.BUY if decizie.actiune == 'BUY' else ActionType.SELL
        order = Order(
            jucator_id=jucator.id,
            actiune=actiune,
            symbol=decizie.symbol,
            cantitate=decizie.cantitate,
            timestamp=datetime.now()
        )

        # Obține prețul și volumul
        pret_curent = self.preturi_curente.get(decizie.symbol, 0)
        volum_mediu = self.volume_medii.get(decizie.symbol, 1000000)

        if pret_curent == 0:
            raise ValueError(f"Preț nedisponibil pentru {decizie.symbol}")

        # Procesează ordinul
        rezultat = self.transaction_processor.proceseaza_ordin(
            order=order,
            portfolio=jucator.portfolio,
            pret_curent=pret_curent,
            volum_mediu_zilnic=volum_mediu,
            cost_calculator=self.cost_calculator,
            trades_luna_curenta=trades_luna
        )

        # Actualizează contorul de tranzacții
        if rezultat.status.value in ['EXECUTED', 'PARTIALLY_FILLED']:
            self._trades_luna_curenta[jucator.id] = trades_luna + 1

        logger.debug(
            f"Tranzacție {rezultat.status.value}: {jucator.id} "
            f"{decizie.actiune} {decizie.cantitate} {decizie.symbol}"
        )

        return rezultat

    # =========================================================================
    # VERIFICĂRI ȘI ELIMINĂRI
    # =========================================================================

    def verifica_incalcari(self, jucator: PlayerBase, luna: int) -> Optional[str]:
        """
        Verifică dacă jucătorul a încălcat regulile.

        Args:
            jucator: Jucătorul de verificat
            luna: Luna curentă

        Returns:
            Motivul încălcării sau None dacă e OK
        """
        # 1. Nu a făcut tranzacții obligatorii
        trades_luna = self._trades_luna_curenta.get(jucator.id, 0)
        if trades_luna < TRADING_RULES.MIN_TRADES_PER_MONTH:
            return f"Nu a efectuat tranzacția lunară obligatorie (0/{TRADING_RULES.MIN_TRADES_PER_MONTH})"

        # 2. Overtrading
        if trades_luna > TRADING_RULES.MAX_TRADES_PER_MONTH:
            return f"Overtrading: {trades_luna} > {TRADING_RULES.MAX_TRADES_PER_MONTH} tranzacții/lună"

        # 3. Drawdown catastrofal
        equity = jucator.portfolio.valoare_totala(self.preturi_curente)
        if equity < ELIMINATION_RULES.MIN_EQUITY_THRESHOLD:
            return f"Drawdown > 50%: equity ${equity:,.2f} < ${ELIMINATION_RULES.MIN_EQUITY_THRESHOLD:,.2f}"

        return None

    def evalueaza_eliminare(
        self,
        scoruri: Dict[str, float],
        luna: int
    ) -> Optional[str]:
        """
        Evaluează dacă un jucător trebuie eliminat bazat pe performanță.

        Args:
            scoruri: {jucator_id: scor} pentru toți jucătorii activi
            luna: Luna curentă

        Returns:
            ID-ul jucătorului de eliminat sau None
        """
        if len(scoruri) <= ELIMINATION_RULES.MIN_PLAYERS_FOR_ELIMINATION:
            return None

        # Sortează după scor
        sorted_scoruri = sorted(scoruri.items(), key=lambda x: x[1], reverse=True)
        self.clasament_curent = sorted_scoruri

        ultim_id, ultim_scor = sorted_scoruri[-1]
        penultim_id, penultim_scor = sorted_scoruri[-2]

        # Calculează distanța relativă
        if penultim_scor == 0:
            return None

        distanta = (penultim_scor - ultim_scor) / penultim_scor

        if distanta >= ELIMINATION_RULES.ELIMINATION_THRESHOLD:
            return ultim_id

        return None

    def elimina_jucator(self, jucator_id: str, motiv: str, scor: float = 0.0):
        """
        Elimină un jucător din joc.

        Args:
            jucator_id: ID-ul jucătorului
            motiv: Motivul eliminării
            scor: Scorul final
        """
        if jucator_id not in self.jucatori_activi:
            return

        # Marchează jucătorul
        self.jucatori[jucator_id].elimina(motiv)

        # Mută în lista de eliminați
        self.jucatori_activi.remove(jucator_id)
        self.jucatori_eliminati.append(jucator_id)

        # Înregistrează
        record = EliminationRecord(
            jucator_id=jucator_id,
            luna=self.luna_curenta,
            motiv=motiv,
            scor_final=scor,
            timestamp=datetime.now()
        )
        self.istoric_eliminari.append(record)

        logger.info(f"Jucător eliminat: {jucator_id} - {motiv}")

    # =========================================================================
    # RECALIBRARE
    # =========================================================================

    def valideaza_recalibrare(
        self,
        ponderi_vechi: Dict[str, float],
        ponderi_noi: Dict[str, float]
    ) -> bool:
        """
        Validează dacă recalibrarea respectă regulile.

        Args:
            ponderi_vechi: Ponderile actuale
            ponderi_noi: Noile ponderi propuse

        Returns:
            True dacă e validă, False altfel
        """
        for indicator in set(ponderi_vechi.keys()) | set(ponderi_noi.keys()):
            pondere_veche = ponderi_vechi.get(indicator, 0)
            pondere_noua = ponderi_noi.get(indicator, 0)
            shift = abs(pondere_noua - pondere_veche)

            if shift > GAME_PARAMETERS.MAX_WEIGHT_SHIFT:
                logger.warning(
                    f"Recalibrare respinsă: shift {shift:.2%} > {GAME_PARAMETERS.MAX_WEIGHT_SHIFT:.2%} "
                    f"pentru {indicator}"
                )
                return False

        # Verifică suma = 1
        suma = sum(ponderi_noi.values())
        if not np.isclose(suma, 1.0, atol=0.01):
            logger.warning(f"Recalibrare respinsă: suma ponderilor = {suma}")
            return False

        return True

    # =========================================================================
    # GESTIUNE LUNĂ / JOC
    # =========================================================================

    def incepe_luna_noua(self, luna: int):
        """Începe o lună nouă de competiție."""
        self.luna_curenta = luna

        # Resetează contoarele de tranzacții
        for jucator_id in self.jucatori_activi:
            self._trades_luna_curenta[jucator_id] = 0
            self.jucatori[jucator_id].luna_curenta = luna

        logger.info(f"=== Luna {luna} începută ===")

    def incheie_luna(self, scoruri: Dict[str, float]):
        """
        Încheie luna curentă: verificări, eliminări, snapshot-uri.

        Args:
            scoruri: Scorurile calculate pentru fiecare jucător
        """
        # Salvează scorurile
        for jucator_id, scor in scoruri.items():
            if jucator_id in self.jucatori:
                self.jucatori[jucator_id].actualizeaza_scor(scor)

        # Verifică încălcări
        for jucator_id in self.jucatori_activi.copy():
            jucator = self.jucatori[jucator_id]
            incalcare = self.verifica_incalcari(jucator, self.luna_curenta)
            if incalcare:
                self.elimina_jucator(
                    jucator_id,
                    incalcare,
                    scoruri.get(jucator_id, 0)
                )

        # Verifică eliminare bazată pe performanță
        scoruri_activi = {
            jid: scoruri[jid]
            for jid in self.jucatori_activi
            if jid in scoruri
        }

        eliminat = self.evalueaza_eliminare(scoruri_activi, self.luna_curenta)
        if eliminat:
            self.elimina_jucator(
                eliminat,
                f"Sub prag {ELIMINATION_RULES.ELIMINATION_THRESHOLD:.0%} față de penultim",
                scoruri.get(eliminat, 0)
            )

        # Salvează snapshot-uri pentru toți jucătorii activi
        for jucator_id in self.jucatori_activi:
            self.jucatori[jucator_id].portfolio.salveaza_snapshot(
                datetime.now(),
                self.preturi_curente
            )

        logger.info(f"=== Luna {self.luna_curenta} încheiată: {len(self.jucatori_activi)} activi ===")

    def este_punct_recalibrare(self) -> bool:
        """Verifică dacă e punct de recalibrare."""
        return self.luna_curenta % GAME_PARAMETERS.RECALIBRATION_FREQUENCY == 0

    # =========================================================================
    # RAPORTARE ȘI AUDIT
    # =========================================================================

    def get_clasament(self) -> List[Tuple[str, float]]:
        """Returnează clasamentul curent."""
        return self.clasament_curent

    def get_statistici_globale(self) -> Dict:
        """Returnează statistici globale ale jocului."""
        return {
            'luna_curenta': self.luna_curenta,
            'jucatori_activi': len(self.jucatori_activi),
            'jucatori_eliminati': len(self.jucatori_eliminati),
            'total_jucatori': len(self.jucatori),
            'tranzactii_procesate': self.transaction_processor.get_statistici_globale(),
            'surse_externe_aprobate': len(self.surse_externe_aprobate),
            'date_externe_inregistrate': len(self.date_externe_inregistrate)
        }

    def get_audit_complet(self) -> Dict:
        """Returnează date complete pentru audit."""
        return {
            'statistici': self.get_statistici_globale(),
            'clasament': self.clasament_curent,
            'eliminari': [
                {
                    'jucator': e.jucator_id,
                    'luna': e.luna,
                    'motiv': e.motiv,
                    'scor': e.scor_final
                }
                for e in self.istoric_eliminari
            ],
            'tranzactii': self.transaction_processor.export_istoric(),
            'metode_declarate': self.metode_declarate,
            'surse_externe': [
                {
                    'jucator': s.jucator_id,
                    'sursa': s.sursa_id,
                    'tip': s.tip_sursa,
                    'status': s.status
                }
                for s in self.surse_externe_aprobate
            ]
        }

    def get_supravietuitori(self) -> List[PlayerBase]:
        """Returnează lista jucătorilor supraviețuitori."""
        return [self.jucatori[jid] for jid in self.jucatori_activi]
