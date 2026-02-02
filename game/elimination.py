"""
Reguli și logică pentru eliminarea jucătorilor.

Include:
- Eliminare bazată pe performanță (scor)
- Eliminare pentru încălcări de reguli
- Condiții speciale de eliminare
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any

from config.settings import ELIMINATION_RULES, TRADING_RULES


@dataclass
class EliminationResult:
    """Rezultatul evaluării pentru eliminare."""
    should_eliminate: bool
    player_id: Optional[str]
    reason: Optional[str]
    details: Optional[Dict] = None


class EliminationChecker:
    """
    Verifică și aplică regulile de eliminare.
    """

    def __init__(self, rules: Any = ELIMINATION_RULES):
        self.rules = rules

    def verifica_incalcari(
        self,
        player: Any,
        luna: int,
        trades_luna: int
    ) -> Optional[str]:
        """
        Verifică dacă jucătorul a încălcat regulile.

        Args:
            player: Jucătorul de verificat
            luna: Luna curentă
            trades_luna: Numărul de tranzacții în luna curentă

        Returns:
            Motivul încălcării sau None
        """
        # 1. Nu a făcut tranzacții obligatorii
        if trades_luna < TRADING_RULES.MIN_TRADES_PER_MONTH:
            return (
                f"Nu a efectuat tranzacția lunară obligatorie "
                f"({trades_luna}/{TRADING_RULES.MIN_TRADES_PER_MONTH})"
            )

        # 2. Overtrading
        if trades_luna > TRADING_RULES.MAX_TRADES_PER_MONTH:
            return (
                f"Overtrading: {trades_luna} > "
                f"{TRADING_RULES.MAX_TRADES_PER_MONTH} tranzacții/lună"
            )

        # 3. Drawdown catastrofal
        equity = player.portfolio.valoare_totala()
        if equity < self.rules.MIN_EQUITY_THRESHOLD:
            drawdown = (player.capital_initial - equity) / player.capital_initial
            return (
                f"Drawdown catastrofal: {drawdown:.1%} "
                f"(equity ${equity:,.0f} < ${self.rules.MIN_EQUITY_THRESHOLD:,.0f})"
            )

        return None

    def evalueaza_eliminare_performanta(
        self,
        scoruri: Dict[str, float]
    ) -> EliminationResult:
        """
        Evaluează dacă un jucător trebuie eliminat bazat pe performanță.

        Regula: Ultimul este eliminat dacă e cu >20% sub penultimul.

        Args:
            scoruri: {jucator_id: scor} pentru jucătorii activi

        Returns:
            EliminationResult cu decizia
        """
        if len(scoruri) <= self.rules.MIN_PLAYERS_FOR_ELIMINATION:
            return EliminationResult(
                should_eliminate=False,
                player_id=None,
                reason=None,
                details={'message': 'Prea puțini jucători pentru eliminare'}
            )

        # Sortează după scor
        sorted_scoruri = sorted(scoruri.items(), key=lambda x: x[1], reverse=True)

        ultim_id, ultim_scor = sorted_scoruri[-1]
        penultim_id, penultim_scor = sorted_scoruri[-2]

        # Calculează distanța relativă
        if penultim_scor == 0:
            return EliminationResult(
                should_eliminate=False,
                player_id=None,
                reason=None
            )

        distanta = (penultim_scor - ultim_scor) / penultim_scor

        if distanta >= self.rules.ELIMINATION_THRESHOLD:
            return EliminationResult(
                should_eliminate=True,
                player_id=ultim_id,
                reason=f"Sub prag {self.rules.ELIMINATION_THRESHOLD:.0%} față de penultim",
                details={
                    'scor_ultim': ultim_scor,
                    'scor_penultim': penultim_scor,
                    'distanta': distanta
                }
            )

        return EliminationResult(
            should_eliminate=False,
            player_id=None,
            reason=None,
            details={
                'distanta_actuala': distanta,
                'prag': self.rules.ELIMINATION_THRESHOLD
            }
        )


class EliminationManager:
    """
    Manager pentru procesul complet de eliminare.
    """

    def __init__(self):
        self.checker = EliminationChecker()
        self.istoric: List[Dict] = []

    def proceseaza_eliminari(
        self,
        players: Dict[str, Any],
        players_activi: List[str],
        scoruri: Dict[str, float],
        luna: int,
        trades_per_player: Dict[str, int]
    ) -> List[Tuple[str, str]]:
        """
        Procesează toate eliminările pentru o lună.

        Args:
            players: Dict cu toți jucătorii
            players_activi: Lista ID-urilor jucătorilor activi
            scoruri: Scorurile curente
            luna: Luna curentă
            trades_per_player: Numărul de tranzacții per jucător

        Returns:
            Lista de (player_id, motiv) pentru eliminări
        """
        eliminari = []

        # 1. Verifică încălcări pentru fiecare jucător
        for player_id in players_activi.copy():
            player = players[player_id]
            trades = trades_per_player.get(player_id, 0)

            motiv = self.checker.verifica_incalcari(player, luna, trades)
            if motiv:
                eliminari.append((player_id, motiv))
                self._inregistreaza(player_id, luna, motiv, scoruri.get(player_id, 0))

        # 2. Verifică eliminare bazată pe performanță
        # (doar pentru jucătorii care nu au fost deja eliminați)
        scoruri_ramase = {
            pid: scor for pid, scor in scoruri.items()
            if pid not in [e[0] for e in eliminari]
        }

        if len(scoruri_ramase) > self.checker.rules.MIN_PLAYERS_FOR_ELIMINATION:
            rezultat = self.checker.evalueaza_eliminare_performanta(scoruri_ramase)
            if rezultat.should_eliminate:
                eliminari.append((rezultat.player_id, rezultat.reason))
                self._inregistreaza(
                    rezultat.player_id,
                    luna,
                    rezultat.reason,
                    scoruri.get(rezultat.player_id, 0)
                )

        return eliminari

    def _inregistreaza(
        self,
        player_id: str,
        luna: int,
        motiv: str,
        scor: float
    ):
        """Înregistrează o eliminare în istoric."""
        self.istoric.append({
            'player_id': player_id,
            'luna': luna,
            'motiv': motiv,
            'scor': scor,
            'timestamp': datetime.now()
        })

    def get_statistici(self) -> Dict:
        """Returnează statistici despre eliminări."""
        if not self.istoric:
            return {
                'total_eliminari': 0,
                'pe_luna': {},
                'motive': {}
            }

        # Grupează pe lună
        pe_luna = {}
        for e in self.istoric:
            luna = e['luna']
            pe_luna[luna] = pe_luna.get(luna, 0) + 1

        # Grupează pe motiv
        motive = {}
        for e in self.istoric:
            motiv_scurt = e['motiv'].split(':')[0] if ':' in e['motiv'] else e['motiv'][:30]
            motive[motiv_scurt] = motive.get(motiv_scurt, 0) + 1

        return {
            'total_eliminari': len(self.istoric),
            'pe_luna': pe_luna,
            'motive': motive,
            'prima_eliminare': self.istoric[0] if self.istoric else None,
            'ultima_eliminare': self.istoric[-1] if self.istoric else None
        }
