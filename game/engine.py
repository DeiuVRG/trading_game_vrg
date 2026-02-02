"""
Motor principal al jocului de trading competitiv.

Coordonează întreaga competiție:
1. Faza de pregătire (Training Set)
2. Faza de competiție (Validation Set)
3. Faza de evaluare finală (Test Set)
4. Raportare și analiză
"""

import logging
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple
import numpy as np

from config.settings import (
    GAME_PARAMETERS,
    DATA_SEGMENTS,
    MIN_PLAYERS,
    MAX_PLAYERS
)
from core.crupier import Crupier
from core.player_base import PlayerBase
from metrics.composite_score import CompositeScoreCalculator, PlayerRanker

logger = logging.getLogger(__name__)


class GameState:
    """Starea curentă a jocului."""
    SETUP = "SETUP"
    PREPARATION = "PREPARATION"
    COMPETITION = "COMPETITION"
    EVALUATION = "EVALUATION"
    FINISHED = "FINISHED"


class GameEngine:
    """
    Motorul principal al jocului de trading competitiv.

    Responsabilități:
    - Gestionează fazele jocului
    - Coordonează Crupierul și jucătorii
    - Aplică regulile competiției
    - Generează rapoarte
    """

    def __init__(self, verbose: bool = True):
        self.crupier = Crupier()
        self.scorer = CompositeScoreCalculator()
        self.ranker = PlayerRanker()

        self.state = GameState.SETUP
        self.luna_curenta = 0
        self.verbose = verbose

        # Date
        self.training_data: Optional[Any] = None
        self.validation_data: Optional[Any] = None
        self.test_data: Optional[Any] = None
        self.market_data: Dict[str, Any] = {}

        # Rezultate
        self.rezultate_finale: List[Dict] = []
        self.castigator: Optional[PlayerBase] = None

        # Istoric
        self.istoric_lunare: List[Dict] = []

    def _log(self, message: str, level: str = "info"):
        """Log și print dacă verbose."""
        if level == "info":
            logger.info(message)
        elif level == "warning":
            logger.warning(message)
        elif level == "error":
            logger.error(message)

        if self.verbose:
            print(message)

    # =========================================================================
    # ÎNREGISTRARE ȘI CONFIGURARE
    # =========================================================================

    def inregistreaza_jucator(self, player: PlayerBase):
        """
        Înregistrează un jucător în joc.

        Args:
            player: Instanța jucătorului
        """
        if len(self.crupier.jucatori) >= MAX_PLAYERS:
            raise ValueError(f"Număr maxim de jucători atins: {MAX_PLAYERS}")

        self.crupier.inregistreaza_jucator(player)
        self._log(f"Jucător înregistrat: {player.id}")

    def seteaza_date(
        self,
        training: Any,
        validation: Any,
        test: Any,
        market_data: Optional[Dict] = None
    ):
        """
        Setează datele pentru joc.

        Args:
            training: Date pentru training (2015-2019)
            validation: Date pentru competiție (2020-2021)
            test: Date pentru evaluare finală (2022-2023)
            market_data: Date suplimentare de piață (prețuri, volume, etc.)
        """
        self.training_data = training
        self.validation_data = validation
        self.test_data = test
        self.market_data = market_data or {}

        self._log("Date configurate pentru joc")

    # =========================================================================
    # FAZA DE PREGĂTIRE
    # =========================================================================

    def faza_pregatire(self):
        """
        Execută faza de pregătire.

        - Jucătorii selectează indicatori
        - Calculează ponderile inițiale pe training set
        - Înregistrează metodele
        """
        self._log("\n" + "=" * 80)
        self._log("FAZA 1: PREGĂTIRE (Training Set)")
        self._log("=" * 80)

        if len(self.crupier.jucatori) < MIN_PLAYERS:
            raise ValueError(f"Minim {MIN_PLAYERS} jucători necesari")

        self.state = GameState.PREPARATION

        for jucator_id, jucator in self.crupier.jucatori.items():
            self._log(f"\nPregătire jucător: {jucator_id}")

            try:
                # 1. Selectează indicatorii
                indicatori = jucator.selecteaza_indicatori()
                jucator.indicatori = indicatori
                self._log(f"  Indicatori selectați: {len(indicatori)}")

                # 2. Furnizează datele de training
                date_training = self.crupier.furnizeaza_indicatori(
                    jucator,
                    indicatori,
                    self.training_data
                )

                # 3. Calculează ponderile
                ponderi = jucator.calculeaza_ponderi_initiale(date_training)
                jucator.ponderi = ponderi
                jucator.istoric_ponderi.append(ponderi.copy())

                # 4. Înregistrează metoda (dacă declarată)
                if jucator.doreste_sa_declare_metoda():
                    metoda = jucator.descrie_metoda()
                    self.crupier.inregistreaza_metoda(jucator, metoda)
                    self._log(f"  Metodă: {metoda[:50]}...")

                self._log(f"  ✓ Pregătit cu succes")

            except Exception as e:
                self._log(f"  ✗ Eroare: {e}", "error")
                jucator.elimina(f"Eroare în pregătire: {e}")

        # Afișează rezumat
        activi = len(self.crupier.jucatori_activi)
        self._log(f"\nPregătire completă: {activi} jucători activi")

    # =========================================================================
    # FAZA DE COMPETIȚIE
    # =========================================================================

    def faza_competitie(self) -> List[PlayerBase]:
        """
        Execută faza de competiție (24 luni pe Validation Set).

        Returns:
            Lista jucătorilor supraviețuitori
        """
        self._log("\n" + "=" * 80)
        self._log("FAZA 2: COMPETIȚIE (Validation Set - 24 luni)")
        self._log("=" * 80)

        self.state = GameState.COMPETITION
        luni_totale = GAME_PARAMETERS.VALIDATION_MONTHS

        for luna in range(1, luni_totale + 1):
            self._executa_luna(luna)

            # Verifică dacă mai sunt jucători
            if len(self.crupier.jucatori_activi) <= 1:
                self._log(f"\nCompetișie încheiată prematur în luna {luna}")
                break

        # Rezumat final
        supravietuitori = self.crupier.get_supravietuitori()
        self._log(f"\n{'=' * 80}")
        self._log(f"SUPRAVIEȚUITORI: {[j.id for j in supravietuitori]}")
        self._log("=" * 80)

        return supravietuitori

    def _executa_luna(self, luna: int):
        """Execută o lună de competiție."""
        self._log(f"\n--- Luna {luna}/{GAME_PARAMETERS.VALIDATION_MONTHS} ---")
        self.luna_curenta = luna
        self.crupier.incepe_luna_noua(luna)

        # 1. Recalibrare (dacă e punct de recalibrare)
        if self.crupier.este_punct_recalibrare():
            self._executa_recalibrare(luna)

        # 2. Actualizează prețurile pentru luna curentă
        preturi, volume = self._get_preturi_luna(luna)
        self.crupier.actualizeaza_preturi(preturi, volume)

        # 3. Fiecare jucător ia decizii
        for jucator_id in self.crupier.jucatori_activi.copy():
            jucator = self.crupier.jucatori[jucator_id]
            self._executa_decizii_jucator(jucator, luna, preturi)

        # 4. Calculează scoruri
        scoruri = self._calculeaza_scoruri_luna(luna)

        # 5. Încheie luna (verificări, eliminări)
        self.crupier.incheie_luna(scoruri)

        # 6. Afișează clasament
        self._afiseaza_clasament(luna)

        # 7. Salvează în istoric
        self.istoric_lunare.append({
            'luna': luna,
            'scoruri': scoruri.copy(),
            'jucatori_activi': len(self.crupier.jucatori_activi),
            'eliminati_luna': [e.jucator_id for e in self.crupier.istoric_eliminari
                              if e.luna == luna]
        })

    def _executa_recalibrare(self, luna: int):
        """Execută recalibrarea trimestrială."""
        self._log(f"  [Recalibrare trimestrială]")

        for jucator_id in self.crupier.jucatori_activi:
            jucator = self.crupier.jucatori[jucator_id]

            if jucator.doreste_recalibrare():
                # Date disponibile până acum
                date_disponibile = self._get_date_pana_la(luna)

                # Calculează noile ponderi
                ponderi_vechi = jucator.ponderi.copy()
                ponderi_noi = jucator.recalculeaza_ponderi(date_disponibile)

                # Validează și aplică
                if self.crupier.valideaza_recalibrare(ponderi_vechi, ponderi_noi):
                    jucator.ponderi = ponderi_noi
                    jucator.numar_recalibrari += 1
                    jucator.istoric_ponderi.append(ponderi_noi.copy())
                    self._log(f"    {jucator_id}: recalibrat ✓")
                else:
                    self._log(f"    {jucator_id}: recalibrare respinsă (shift prea mare)")

    def _executa_decizii_jucator(
        self,
        jucator: PlayerBase,
        luna: int,
        preturi: Dict[str, float]
    ):
        """Execută deciziile unui jucător pentru o lună."""
        try:
            # Obține date curente
            date_luna = self._get_date_pana_la(luna)

            # Jucătorul decide tranzacțiile
            decizii = jucator.decide_tranzactii_luna(luna, date_luna, preturi)

            # Execută fiecare decizie prin Crupier
            for decizie in decizii:
                rezultat = self.crupier.executa_tranzactie(jucator, decizie)

                if rezultat.status.value == 'EXECUTED':
                    jucator.istoric_decizii.append(decizii)

        except Exception as e:
            self._log(f"    Eroare {jucator.id}: {e}", "warning")

    def _calculeaza_scoruri_luna(self, luna: int) -> Dict[str, float]:
        """Calculează scorurile pentru toți jucătorii activi."""
        scoruri = {}

        for jucator_id in self.crupier.jucatori_activi:
            jucator = self.crupier.jucatori[jucator_id]

            scor = self.scorer.calculeaza_scor_lunar(
                jucator,
                luna,
                sp500_returns=self.market_data.get('sp500_returns')
            )
            scoruri[jucator_id] = scor

        return scoruri

    def _afiseaza_clasament(self, luna: int):
        """Afișează clasamentul curent."""
        clasament = self.crupier.get_clasament()

        if clasament:
            self._log("  Clasament:")
            for i, (jid, scor) in enumerate(clasament[:5], 1):
                jucator = self.crupier.jucatori[jid]
                equity = jucator.portfolio.valoare_totala()
                self._log(f"    {i}. {jid}: {scor:.3f} (${equity:,.0f})")

    # =========================================================================
    # FAZA DE EVALUARE FINALĂ
    # =========================================================================

    def faza_evaluare_finala(
        self,
        supravietuitori: List[PlayerBase]
    ) -> PlayerBase:
        """
        Execută evaluarea finală pe Test Set.

        Args:
            supravietuitori: Lista jucătorilor supraviețuitori

        Returns:
            Câștigătorul final
        """
        self._log("\n" + "=" * 80)
        self._log("FAZA 3: EVALUARE FINALĂ (Test Set)")
        self._log("=" * 80)

        self.state = GameState.EVALUATION
        rezultate = []

        for jucator in supravietuitori:
            self._log(f"\nEvaluare: {jucator.id}")

            # Simulează pe test set (ponderi fixe)
            rezultat = self._evalueaza_pe_test(jucator)
            rezultate.append(rezultat)

            self._log(f"  Scor test: {rezultat['scor_test']:.3f}")
            self._log(f"  Semnificativ statistic: {rezultat['is_significant']}")
            self._log(f"  Bate piața: {rezultat['beats_market']}")

        # Sortează și determină câștigătorul
        rezultate.sort(key=lambda x: x['scor_final'], reverse=True)
        self.rezultate_finale = rezultate
        self.castigator = rezultate[0]['jucator']

        self._log(f"\n{'=' * 80}")
        self._log(f"🏆 CÂȘTIGĂTOR: {self.castigator.id}")
        self._log(f"   Scor final: {rezultate[0]['scor_final']:.3f}")
        self._log("=" * 80)

        return self.castigator

    def _evalueaza_pe_test(self, jucator: PlayerBase) -> Dict:
        """Evaluează un jucător pe test set."""
        # Simulare simplificată - în implementarea reală ar rula strategia
        returns = jucator.get_returns()
        equity = jucator.get_equity_curve()
        trades = [t.__dict__ if hasattr(t, '__dict__') else {'profit': 0}
                  for t in jucator.get_trades()]

        scor_test = self.scorer.calculeaza_scor_compozit(returns, equity, trades)

        # Validare statistică simplificată
        is_significant = scor_test > 0.4
        beats_market = scor_test > 0.35
        pass_stress = scor_test > 0.3

        from metrics.composite_score import FinalScoreCalculator
        final_calc = FinalScoreCalculator()

        scor_final = final_calc.calculeaza_scor_final(
            scor_test, is_significant, beats_market, pass_stress
        )

        return {
            'jucator': jucator,
            'scor_test': scor_test,
            'is_significant': is_significant,
            'beats_market': beats_market,
            'pass_stress': pass_stress,
            'scor_final': scor_final
        }

    # =========================================================================
    # HELPER METHODS
    # =========================================================================

    def _get_preturi_luna(self, luna: int) -> Tuple[Dict[str, float], Dict[str, float]]:
        """Obține prețurile și volumele pentru o lună."""
        # În implementarea reală, ar extrage din validation_data
        # Pentru demo, generăm date simulate
        preturi = {}
        volume = {}

        # Generează prețuri pentru câteva simboluri
        symbols = ['AAPL', 'GOOGL', 'MSFT', 'AMZN', 'META', 'NVDA', 'TSLA']
        np.random.seed(luna)

        for symbol in symbols:
            base_price = np.random.uniform(50, 500)
            preturi[symbol] = base_price * (1 + np.random.uniform(-0.1, 0.1))
            volume[symbol] = np.random.uniform(1e6, 10e6)

        return preturi, volume

    def _get_date_pana_la(self, luna: int) -> Any:
        """Obține datele disponibile până la luna specificată."""
        # În implementarea reală, ar tăia validation_data
        return self.validation_data

    # =========================================================================
    # RUN COMPLET
    # =========================================================================

    def run(self) -> PlayerBase:
        """
        Rulează jocul complet de la început la sfârșit.

        Returns:
            Câștigătorul final
        """
        self._log("\n" + "=" * 80)
        self._log("PORNIRE JOC DE TRADING COMPETITIV")
        self._log("=" * 80)

        start_time = datetime.now()

        # Faza 1: Pregătire
        self.faza_pregatire()

        # Faza 2: Competiție
        supravietuitori = self.faza_competitie()

        # Faza 3: Evaluare finală
        castigator = self.faza_evaluare_finala(supravietuitori)

        # Finalizare
        self.state = GameState.FINISHED
        duration = datetime.now() - start_time

        self._log(f"\nJoc finalizat în {duration}")
        self._log(f"Câștigător: {castigator.id}")

        return castigator

    def get_rezultate(self) -> Dict:
        """Returnează rezultatele complete ale jocului."""
        return {
            'state': self.state,
            'castigator': self.castigator.id if self.castigator else None,
            'rezultate_finale': [
                {
                    'jucator': r['jucator'].id,
                    'scor_final': r['scor_final'],
                    'scor_test': r['scor_test']
                }
                for r in self.rezultate_finale
            ],
            'eliminari': [
                {
                    'jucator': e.jucator_id,
                    'luna': e.luna,
                    'motiv': e.motiv
                }
                for e in self.crupier.istoric_eliminari
            ],
            'istoric_lunare': self.istoric_lunare
        }
